import asyncio
import gzip
import json
import multiprocessing
import struct
from collections.abc import Iterator
from pathlib import Path
from typing import Literal
from weakref import ref

import grpc
import pytest
from grpc import aio
from httpx import ASGITransport, AsyncClient
from prometheus_client import values

from mlserver.batching.adaptive import AdaptiveBatcher
from mlserver.errors import InferenceOverloaded
from mlserver.grpc import dataplane_pb2 as pb
from mlserver.grpc.converters import (
    ModelInferRequestConverter,
    ModelInferResponseConverter,
)
from mlserver.grpc.dataplane_pb2_grpc import GRPCInferenceServiceStub
from mlserver.inference_capacity import bind_input
from mlserver.inference_lifetime import finish_inference
from mlserver.metrics.prometheus import PROMETHEUS_MULTIPROC_DIR
from mlserver.model import MLModel
from mlserver.parallel.messages import ModelResponseMessage
from mlserver.parallel.model import ParallelModel
from mlserver.parallel.registry import _get_environment_hash, _set_environment_hash
from mlserver.server import MLServer
from mlserver.settings import ModelSettings, Settings
from mlserver.types import InferenceRequest, InferenceResponse

from .fixtures import BLOCKED_PREDICTION_VALUE, ControlledSumModel
from .utils import wait_for_startup
from .utils import wait_for_event_or_task


@pytest.fixture
def isolated_worker_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[None]:
    start_method = multiprocessing.get_start_method(allow_none=True)
    # Server setup changes both of these for multiprocess metrics.
    monkeypatch.setenv(PROMETHEUS_MULTIPROC_DIR, str(tmp_path))
    monkeypatch.setattr(values, "ValueClass", values.ValueClass)
    try:
        yield
    finally:
        multiprocessing.set_start_method(start_method, force=True)


@pytest.mark.usefixtures("prometheus_registry")
@pytest.mark.parametrize("encoding", ["json", "gzip", "worker-json", "binary"])
async def test_rest_bounds_input_before_model_admission(
    settings, sum_model_settings, inference_request, encoding
):
    settings.parallel_workers = 0
    settings.rest_worker_json = encoding == "worker-json"
    settings.rest_binary_tensor = encoding == "binary"
    settings.inference_max_input_bytes = 1024
    settings.inference_input_budget_bytes = 1024
    server = MLServer(settings)
    model = await server._model_registry.load(sum_model_settings)
    path = f"/v2/models/{model.name}/infer"
    entered, release = asyncio.Event(), asyncio.Event()

    async def uploading():
        entered.set()
        await release.wait()
        yield b" " * 600
        yield b" " * 425

    try:
        async with AsyncClient(
            transport=ASGITransport(app=server._rest_server._app),
            base_url="http://test",
        ) as client:
            upload = asyncio.create_task(client.post(path, content=uploading()))
            try:
                await wait_for_event_or_task(entered, upload)
                results = await asyncio.gather(
                    *(client.post(path, content=b"{}") for _ in range(16))
                )
                assert {r.status_code for r in results} == {429}
                assert (await client.get("/v2/health/live")).status_code == 200
                release.set()
                assert (await asyncio.wait_for(upload, 5)).status_code == 413
            finally:
                release.set()
                await asyncio.gather(upload, return_exceptions=True)
            if encoding == "gzip":
                oversized = await client.post(
                    path,
                    content=gzip.compress(b" " * 4096),
                    headers={
                        "Content-Type": "application/json",
                        "Content-Encoding": "gzip",
                    },
                )
                assert oversized.status_code == 413
            payload = inference_request.model_dump(mode="json")
            if encoding == "binary":
                tensor = payload["inputs"][0]
                data = tensor.pop("data")
                tensor["parameters"] = {"binary_data_size": len(data) * 4}
                header = json.dumps(payload).encode()
                accepted = await client.post(
                    path,
                    content=header + struct.pack(f"<{len(data)}i", *data),
                    headers={
                        "Content-Type": "application/octet-stream",
                        "Inference-Header-Content-Length": str(len(header)),
                    },
                )
            else:
                accepted = await client.post(path, json=payload)
            assert accepted.status_code == 200, accepted.text
    finally:
        await server._model_registry.unload(model.name)


@pytest.mark.usefixtures("isolated_worker_state", "prometheus_registry")
@pytest.mark.parametrize("transport", ["queue", "zmq"])
@pytest.mark.parametrize("encoding", ["worker-json", "worker-binary"])
async def test_cancelled_worker_request_stays_charged(
    _mlserver_settings,
    sum_model_settings,
    inference_request,
    tmp_path,
    transport,
    encoding,
):
    settings = _mlserver_settings
    settings.parallel_workers = 1
    settings.parallel_inference_transport = transport
    settings.rest_worker_json = encoding == "worker-json"
    settings.rest_binary_tensor = settings.rest_worker_binary = (
        encoding == "worker-binary"
    )
    settings.inference_max_outstanding_per_pool = 1
    settings.inference_max_input_bytes = 1024
    settings.inference_input_budget_bytes = 2048
    model_settings = sum_model_settings
    model_settings.implementation = ControlledSumModel
    model_settings.max_batch_size = model_settings.max_batch_time = 0
    model_settings.parameters.extra = {"runtime_predict_barrier": str(tmp_path)}
    server = MLServer(settings)
    capacity = server._model_registry._admission.capacity
    assert capacity is not None
    other = model_settings.model_copy(deep=True)
    other.name = "independent-pool"
    other.parameters.inference_pool_gid = "independent-pool"
    startup = asyncio.create_task(server.start([model_settings, other]))
    try:
        await wait_for_startup(server, startup, wait_for_grpc=True)
        path = f"/v2/models/{model_settings.name}/infer"
        body = inference_request.model_dump(mode="json")
        blocked = inference_request.model_copy(deep=True)
        blocked.inputs[0].data.root[0] = BLOCKED_PREDICTION_VALUE
        async with AsyncClient(
            transport=ASGITransport(app=server._rest_server._app),
            base_url="http://test",
        ) as http, aio.insecure_channel(f"{settings.host}:{settings.grpc_port}") as ch:
            stub = GRPCInferenceServiceStub(ch)
            request = ModelInferRequestConverter.from_types(
                inference_request, model_settings.name
            )

            async def send_blocked():
                payload = blocked.model_dump(mode="json")
                if encoding == "worker-json":
                    return await http.post(path, json=payload)
                tensor = payload["inputs"][0]
                data = tensor.pop("data")
                tensor["parameters"] = {"binary_data_size": len(data) * 4}
                header = json.dumps(payload).encode()
                return await http.post(
                    path,
                    content=header + struct.pack(f"<{len(data)}i", *data),
                    headers={
                        "Content-Type": "application/octet-stream",
                        "Inference-Header-Content-Length": str(len(header)),
                    },
                )

            pending = asyncio.create_task(send_blocked())
            try:
                async with asyncio.timeout(5):
                    while not (tmp_path / "entered").exists():
                        if pending.done():
                            raise AssertionError(await pending)
                        await asyncio.sleep(0.01)
                pending.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await pending
                assert (await http.post(path, json=body)).status_code == 429
                with pytest.raises(aio.AioRpcError) as overloaded:
                    await stub.ModelInfer(request, timeout=5)
                assert overloaded.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
                async with asyncio.timeout(5):
                    while capacity.snapshot()[1]:
                        await asyncio.sleep(0.01)
                assert (await stub.ServerLive(pb.ServerLiveRequest(), timeout=5)).live
                assert (await http.get("/v2/health/ready")).status_code == 200
                independent = await http.post(
                    f"/v2/models/{other.name}/infer", json=body
                )
                assert independent.status_code == 200, independent.text
                assert independent.json()["model_name"] == other.name
                (tmp_path / "release").touch()
                async with asyncio.timeout(5):
                    while server._model_registry._admission.has_pending:
                        await asyncio.sleep(0.01)
                assert (await stub.ModelInfer(request, timeout=5)).outputs
            finally:
                (tmp_path / "release").touch()
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
    finally:
        (tmp_path / "release").touch()
        await server.stop()
        await asyncio.gather(startup, return_exceptions=True)


@pytest.mark.usefixtures("isolated_worker_state", "prometheus_registry")
@pytest.mark.parametrize("transport", ["queue", "zmq"])
@pytest.mark.parametrize("same_pool", [True, False], ids=["shared", "independent"])
@pytest.mark.parametrize("wrapped", [True, False], ids=["wrapped", "unwrapped"])
@pytest.mark.parametrize("bounded", [True, False], ids=["bounded", "unlimited"])
async def test_worker_pool_limit_survives_load_hook_substitution(
    _mlserver_settings: Settings,
    sum_model_settings: ModelSettings,
    inference_request: InferenceRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    transport: Literal["queue", "zmq"],
    same_pool: bool,
    wrapped: bool,
    bounded: bool,
) -> None:
    settings = _mlserver_settings
    settings.parallel_workers = 1
    settings.parallel_inference_transport = transport
    if bounded:
        settings.inference_max_outstanding_per_pool = 1
        settings.inference_max_input_bytes = 1024
        settings.inference_input_budget_bytes = 2048
    first = sum_model_settings
    first.implementation = ControlledSumModel
    first.max_batch_size = first.max_batch_time = 0
    assert first.parameters is not None
    first.parameters.extra = {"runtime_predict_barrier": str(tmp_path)}
    second = first.model_copy(deep=True)
    second.name = "peer-model"
    assert second.parameters is not None
    second.parameters.extra = {}
    if not same_pool:
        second.parameters.inference_pool_gid = "peer-pool"
    server = MLServer(settings)
    registry = server._model_registry
    admission = registry._admission
    capacity = admission.capacity
    prepared: dict[str, ParallelModel] = {}

    async def substitute(model: MLModel) -> MLModel:
        assert isinstance(model, ParallelModel)
        prepared[model.name] = model
        if not wrapped or (same_pool and model.name == second.name):
            return model

        wrapper = MLModel(model.settings)
        monkeypatch.setattr(wrapper, "load", model.load)
        monkeypatch.setattr(wrapper, "unload", model.unload)
        monkeypatch.setattr(wrapper, "predict", model.predict)
        _set_environment_hash(wrapper, _get_environment_hash(model))
        return wrapper

    monkeypatch.setattr(
        registry, "_on_model_load", [*registry._on_model_load, substitute]
    )
    startup = asyncio.create_task(server.start([first, second]))
    held = None
    try:
        await wait_for_startup(server, startup, wait_for_grpc=True)
        published = await registry.get_model(first.name)
        peer = await registry.get_model(second.name)
        assert (published is prepared[first.name]) is (not wrapped)
        assert (peer is prepared[second.name]) is (not wrapped or same_pool)
        dispatcher = prepared[first.name]._dispatcher
        assert (dispatcher is prepared[second.name]._dispatcher) is same_pool
        body = inference_request.model_dump(mode="json")
        held_input = inference_request.model_copy(deep=True)
        held_input.inputs[0].data.root[0] = BLOCKED_PREDICTION_VALUE
        first_path = f"/v2/models/{first.name}/infer"
        peer_path = f"/v2/models/{second.name}/infer"
        peer_request = ModelInferRequestConverter.from_types(
            inference_request, second.name
        )
        async with AsyncClient(
            transport=ASGITransport(app=server._rest_server._app),
            base_url="http://test",
        ) as http, aio.insecure_channel(f"{settings.host}:{settings.grpc_port}") as ch:
            stub = GRPCInferenceServiceStub(ch)
            held = asyncio.create_task(
                http.post(first_path, json=held_input.model_dump(mode="json"))
            )
            async with asyncio.timeout(5):
                while not (tmp_path / "entered").exists():
                    if held.done():
                        pytest.fail(
                            f"Worker prediction did not enter: {(await held).text}"
                        )
                    await asyncio.sleep(0.01)
            (message_id,) = dispatcher._executions
            if capacity is not None:
                assert capacity.snapshot() == (1024, 0, 1, 0)
            async with asyncio.timeout(5):
                rest = await http.post(peer_path, json=body)
            if bounded and same_pool:
                assert rest.status_code == 429, rest.text
                assert rest.json()["error"] == "Inference work capacity exhausted"
            else:
                assert rest.status_code == 200, rest.text
                assert rest.json()["model_name"] == second.name
                assert rest.json()["outputs"][0]["data"] == [6]

            held.cancel()
            with pytest.raises(asyncio.CancelledError):
                await held
            async with asyncio.timeout(5):
                await asyncio.gather(
                    *server._rest_server._inference_handlers, return_exceptions=True
                )
            assert message_id in dispatcher._executions
            if bounded and same_pool:
                with pytest.raises(aio.AioRpcError) as rejected:
                    await stub.ModelInfer(peer_request, timeout=5)
                assert rejected.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
                assert rejected.value.details() == "Inference work capacity exhausted"
            else:
                result = await stub.ModelInfer(peer_request, timeout=5)
                assert result.model_name == second.name
                assert ModelInferResponseConverter.to_types(result).outputs[
                    0
                ].data.root == [6]

            peer_admissions = 0 if same_pool else 2
            if capacity is not None:
                if same_pool:
                    # The client can observe the gRPC abort before the handler
                    # exits and releases the rejected call's input reservation.
                    async with asyncio.timeout(5):
                        while capacity.snapshot()[1]:
                            await asyncio.sleep(0.01)
                assert capacity.snapshot() == (
                    1024,
                    0,
                    1 + peer_admissions,
                    peer_admissions,
                )
            (tmp_path / "release").touch()
            await asyncio.wait_for(admission.wait_for_cleanup(), 5)
            assert message_id not in dispatcher._executions
            if capacity is not None:
                settled = (0, 0, 1 + peer_admissions, 1 + peer_admissions)
                assert capacity.snapshot() == settled
                dispatcher._resolve_response(ModelResponseMessage(id=message_id))
                assert capacity.snapshot() == settled

            replacement = await registry.load(first.model_copy(deep=True))
            assert replacement is not published
            assert prepared[first.name]._dispatcher is dispatcher
            async with asyncio.timeout(5):
                recovered = await http.post(first_path, json=body)
            assert recovered.status_code == 200, recovered.text
            assert recovered.json()["outputs"][0]["data"] == [6]
            await registry.unload(first.name)
            await registry.unload(second.name)
            assert not await registry.get_models()
            assert not admission.has_pending
            if capacity is not None:
                assert capacity.snapshot() == (
                    0,
                    0,
                    2 + peer_admissions,
                    2 + peer_admissions,
                )
    finally:
        (tmp_path / "release").touch()
        if held is not None:
            held.cancel()
            await asyncio.gather(held, return_exceptions=True)
        try:
            for model in await registry.get_models():
                await registry.unload_version(model.name, model.version)
        finally:
            try:
                await server.stop()
            finally:
                await asyncio.gather(startup, return_exceptions=True)


@pytest.mark.usefixtures("prometheus_registry")
async def test_local_execution_retains_work_slot(
    settings, sum_model_settings, inference_request, monkeypatch
):
    settings.parallel_workers = 0
    settings.metrics_endpoint = "/metrics"
    settings.inference_max_outstanding_per_pool = 1
    sum_model_settings.max_batch_size = sum_model_settings.max_batch_time = 0
    server = MLServer(settings)
    model = await server._model_registry.load(sum_model_settings)
    predict = model.predict
    entered, release = asyncio.Event(), asyncio.Event()

    async def native(payload):
        entered.set()
        await release.wait()
        return await predict(payload)

    async def blocked(payload):
        return await finish_inference(native(payload))

    monkeypatch.setattr(model, "predict", blocked)
    operation = asyncio.create_task(
        server._data_plane.infer(inference_request, model.name)
    )
    local_peer = sum_model_settings.model_copy(deep=True)
    local_peer.name = "local-peer"
    local_peer_loaded = False
    try:
        await server._model_registry.load(local_peer)
        local_peer_loaded = True
        await wait_for_event_or_task(entered, operation)
        operation.cancel()
        await asyncio.gather(operation, return_exceptions=True)
        assert server._metrics_server is not None
        async with AsyncClient(
            transport=ASGITransport(app=server._metrics_server._app),
            base_url="http://metrics",
        ) as client:
            metrics = (await client.get("/metrics")).text
            assert "mlserver_inference_outstanding 1.0" in metrics
            assert "mlserver_inference_settled_total 0.0" in metrics
            with pytest.raises(InferenceOverloaded):
                await server._data_plane.infer(inference_request, model.name)
            with pytest.raises(InferenceOverloaded):
                await server._data_plane.infer(inference_request, local_peer.name)
            release.set()
            await asyncio.wait_for(
                server._model_registry._admission.wait_for_cleanup(), 5
            )
            metrics = (await client.get("/metrics")).text
            assert "mlserver_inference_outstanding 0.0" in metrics
            assert "mlserver_inference_admitted_total 1.0" in metrics
            assert "mlserver_inference_settled_total 1.0" in metrics
        assert (await server._data_plane.infer(inference_request, model.name)).outputs
        assert (
            await server._data_plane.infer(inference_request, local_peer.name)
        ).outputs
    finally:
        release.set()
        operation.cancel()
        await asyncio.gather(operation, return_exceptions=True)
        try:
            await server._model_registry.unload(model.name)
        finally:
            if local_peer_loaded:
                await server._model_registry.unload(local_peer.name)


@pytest.mark.usefixtures("prometheus_registry")
@pytest.mark.parametrize("streaming", [False, True])
async def test_grpc_bounds_protobuf_input(
    _mlserver_settings, sum_model_settings, inference_request, streaming
):
    settings = _mlserver_settings
    settings.parallel_workers = 0
    settings.grpc_raw_input_buffers = True
    request = ModelInferRequestConverter.from_types(
        inference_request, sum_model_settings.name, use_raw=True
    )
    settings.inference_max_input_bytes = request.ByteSize()
    settings.inference_input_budget_bytes = request.ByteSize()
    server = MLServer(settings)
    capacity = server._model_registry._admission.capacity
    assert capacity is not None
    startup = asyncio.create_task(server.start([sum_model_settings]))
    try:
        await wait_for_startup(server, startup, wait_for_grpc=True)
        async with aio.insecure_channel(f"{settings.host}:{settings.grpc_port}") as ch:
            stub = GRPCInferenceServiceStub(ch)
            if streaming:

                async def frames():
                    yield request
                    yield request

                # Force the model to pull both frames to test the stream total.
                model = await server._model_registry.get_model(sum_model_settings.name)
                predict = model.predict

                async def predict_stream(payloads):
                    async for payload in payloads:
                        yield await predict(payload)

                model.predict_stream = predict_stream
                call = stub.ModelStreamInfer(frames(), timeout=5)
                with pytest.raises(aio.AioRpcError) as oversized:
                    async for _ in call:
                        pass
            else:
                large = pb.ModelInferRequest()
                large.CopyFrom(request)
                large.id = "over the configured input limit"
                with pytest.raises(aio.AioRpcError) as oversized:
                    await stub.ModelInfer(large, timeout=5)
            assert oversized.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
            async with asyncio.timeout(5):
                while capacity.snapshot()[1]:
                    await asyncio.sleep(0.01)

            # An invalid frame above the budget must be rejected before protobuf
            # parsing discovers the malformed bytes. A small invalid frame
            # reaches the decoder and yields the separate validation error.
            service = "/inference.GRPCInferenceService"
            for data, code in (
                (
                    b"\xff" * (request.ByteSize() + 1),
                    grpc.StatusCode.RESOURCE_EXHAUSTED,
                ),
                (b"\xff", grpc.StatusCode.INVALID_ARGUMENT),
            ):
                with pytest.raises(aio.AioRpcError) as invalid:
                    if streaming:

                        async def raw_frames():
                            yield data

                        async for _ in ch.stream_stream(f"{service}/ModelStreamInfer")(
                            raw_frames(), timeout=5
                        ):
                            pass
                    else:
                        await ch.unary_unary(f"{service}/ModelInfer")(data, timeout=5)
                assert invalid.value.code() == code
                async with asyncio.timeout(5):
                    while capacity.snapshot()[1]:
                        await asyncio.sleep(0.01)
            assert (await stub.ModelInfer(request, timeout=5)).outputs
    finally:
        await server.stop()
        await asyncio.gather(startup, return_exceptions=True)


@pytest.mark.usefixtures("prometheus_registry")
async def test_cancelled_batch_input_holds_capacity_until_dropped(
    settings, sum_model_settings, inference_request, monkeypatch
):
    settings.parallel_workers = 0
    settings.inference_max_outstanding_per_pool = 1
    settings.inference_max_input_bytes = 1024
    settings.inference_input_budget_bytes = 1024
    sum_model_settings.max_batch_size = 2
    sum_model_settings.max_batch_time = 5
    server = MLServer(settings)
    registry = server._model_registry
    model = await registry.load(sum_model_settings)
    batcher = AdaptiveBatcher.get_batcher(model)
    assert batcher is not None
    entered, release = asyncio.Event(), asyncio.Event()
    collecting_again, finish_collection = asyncio.Event(), asyncio.Event()
    payload_reference = None
    get_request = batcher._get_request

    async def hold_queue(timeout):
        nonlocal payload_reference
        if not entered.is_set():
            entered.set()
            await release.wait()
            item = await get_request(timeout)
            payload_reference = ref(item[1])
            return item
        if not collecting_again.is_set():
            collecting_again.set()
            await finish_collection.wait()
            raise TimeoutError
        return await get_request(timeout)

    monkeypatch.setattr(batcher, "_get_request", hold_queue)
    async with AsyncClient(
        transport=ASGITransport(app=server._rest_server._app), base_url="http://test"
    ) as client:
        path = f"/v2/models/{model.name}/infer"
        payload = inference_request.model_dump(mode="json")
        queued = asyncio.create_task(client.post(path, json=payload))
        try:
            await wait_for_event_or_task(entered, queued)
            queued.cancel()
            with pytest.raises(asyncio.CancelledError):
                await queued
            # The REST waiter is shielded from the handler. Observe the latter
            # finishing too, so only the queued payload can retain capacity.
            async with asyncio.timeout(5):
                await asyncio.gather(
                    *server._rest_server._inference_handlers, return_exceptions=True
                )
                with pytest.raises(InferenceOverloaded):
                    with registry._admission.accept(model, model.name):
                        pytest.fail(
                            "queued payload released capacity before collection"
                        )
                assert (await client.post(path, json=payload)).status_code == 429
            release.set()
            await asyncio.wait_for(collecting_again.wait(), 5)
            await asyncio.wait_for(registry._admission.wait_for_cleanup(), 5)
            assert payload_reference is not None
            assert payload_reference() is None
            monkeypatch.setattr(batcher, "_max_batch_time", 0.05)
            finish_collection.set()
            assert (await client.post(path, json=payload)).status_code == 200
        finally:
            release.set()
            finish_collection.set()
            queued.cancel()
            await asyncio.gather(queued, return_exceptions=True)
            await registry.unload(model.name)


@pytest.mark.usefixtures("prometheus_registry")
async def test_physical_batch_keeps_one_capacity_slot_per_logical_request(
    settings, sum_model_settings, inference_request, monkeypatch
):
    settings.parallel_workers = 0
    settings.inference_max_outstanding_per_pool = 2
    settings.inference_max_input_bytes = 1024
    settings.inference_input_budget_bytes = 3072
    sum_model_settings.max_batch_size = 2
    sum_model_settings.max_batch_time = 5
    server = MLServer(settings)
    registry = server._model_registry
    capacity = registry._admission.capacity
    assert capacity is not None
    first = inference_request.model_dump(mode="json")
    second = inference_request.model_dump(mode="json")
    second["inputs"][0]["data"] = [4, 5, 6]
    model = await registry.load(sum_model_settings)
    try:
        batcher = AdaptiveBatcher.get_batcher(model)
        assert batcher is not None
        predict = batcher._predict_fn
        entered, release = asyncio.Event(), asyncio.Event()
        batch_shapes = []

        async def hold_prediction(payload: InferenceRequest) -> InferenceResponse:
            batch_shapes.append(payload.inputs[0].shape)
            entered.set()
            await release.wait()
            return await predict(payload)

        monkeypatch.setattr(batcher, "_predict_fn", hold_prediction)
        path = f"/v2/models/{model.name}/infer"
        async with AsyncClient(
            transport=ASGITransport(app=server._rest_server._app),
            base_url="http://test",
        ) as client:
            requests = [
                asyncio.create_task(client.post(path, json=payload))
                for payload in (first, second)
            ]
            try:
                await wait_for_event_or_task(entered, requests[0])
                assert batch_shapes == [[2, 3]]
                assert capacity.snapshot() == (2048, 0, 2, 0)
                async with asyncio.timeout(5):
                    denied = await client.post(path, json=first)
                    assert denied.status_code == 429
                    assert denied.json()["error"] == "Inference work capacity exhausted"
                    assert capacity.snapshot() == (2048, 0, 2, 0)
                    release.set()
                    responses = await asyncio.gather(*requests)
                assert [response.status_code for response in responses] == [200, 200]
                assert [
                    response.json()["outputs"][0]["data"] for response in responses
                ] == [[6], [15]]
                assert batch_shapes == [[2, 3]]
                assert capacity.snapshot() == (0, 0, 2, 2)
            finally:
                release.set()
                for request in requests:
                    request.cancel()
                await asyncio.gather(*requests, return_exceptions=True)
    finally:
        await registry.unload(model.name)


@pytest.mark.usefixtures("prometheus_registry")
async def test_completed_input_reservation_cannot_be_reopened(
    settings, sum_model_settings, inference_request
):
    settings.parallel_workers = 0
    settings.inference_max_input_bytes = 1024
    settings.inference_input_budget_bytes = 1024
    server = MLServer(settings)
    model = await server._model_registry.load(sum_model_settings)
    released = asyncio.Event()

    async def later_inference():
        await released.wait()
        return await server._data_plane.infer(inference_request, model.name)

    with server._data_plane.reserve_input() as reservation, bind_input(reservation):
        # The task copies the context but starts prediction after the reservation
        # has closed. It must not return a second input credit on completion.
        child = asyncio.create_task(later_inference())
    try:
        released.set()
        assert (await asyncio.wait_for(child, 5)).outputs
        with server._data_plane.reserve_input():
            with pytest.raises(InferenceOverloaded):
                with server._data_plane.reserve_input():
                    pytest.fail("completed input reservation returned capacity twice")
    finally:
        released.set()
        child.cancel()
        await asyncio.gather(child, return_exceptions=True)
        await server._model_registry.unload(model.name)


@pytest.mark.usefixtures("prometheus_registry")
async def test_large_valid_payloads_stay_bounded_under_sustained_overload(
    settings, sum_model_settings, inference_request, monkeypatch
):
    settings.parallel_workers = 0
    settings.inference_max_outstanding_per_pool = 1
    settings.inference_max_input_bytes = 65536
    settings.inference_input_budget_bytes = 131072
    sum_model_settings.max_batch_size = sum_model_settings.max_batch_time = 0
    server = MLServer(settings)
    registry = server._model_registry
    model = await registry.load(sum_model_settings)
    original = model.predict
    entered, release, uploading, finish_upload = (asyncio.Event() for _ in range(4))
    request = inference_request.model_dump(mode="json")
    size = 20_000
    request["inputs"][0].update(shape=[1, size], data=[1] * size)
    body = json.dumps(request).encode()
    assert settings.inference_max_input_bytes / 2 < len(body) < 65536

    async def predict(payload):
        entered.set()
        await release.wait()
        return await original(payload)

    async def upload():
        yield body[:-1]
        uploading.set()
        await finish_upload.wait()
        yield body[-1:]

    monkeypatch.setattr(model, "predict", predict)
    capacity = registry._admission.capacity
    assert capacity is not None
    async with AsyncClient(
        transport=ASGITransport(app=server._rest_server._app), base_url="http://test"
    ) as client:
        path = f"/v2/models/{model.name}/infer"
        headers = {"Content-Type": "application/json"}
        active = asyncio.create_task(client.post(path, content=body, headers=headers))
        pending = None
        try:
            await wait_for_event_or_task(entered, active)
            pending = asyncio.create_task(
                client.post(path, content=upload(), headers=headers)
            )
            await wait_for_event_or_task(uploading, pending)
            async with asyncio.timeout(5):
                for _ in range(12):
                    denied = await asyncio.gather(
                        *(
                            client.post(path, content=body, headers=headers)
                            for _ in range(12)
                        )
                    )
                    assert all(response.status_code == 429 for response in denied)
                    assert capacity.snapshot() == (131072, 1, 1, 0)
                index = await client.post("/v2/repository/index", json={})
                assert index.status_code == 200
                finish_upload.set()
                assert (await pending).status_code == 429  # Work limit after ingest.
                assert capacity.snapshot() == (65536, 0, 1, 0)
                release.set()
                result = await active
                assert result.json()["outputs"][0]["data"] == [size]
                assert capacity.snapshot() == (0, 0, 1, 1)
        finally:
            release.set()
            finish_upload.set()
            await asyncio.gather(
                *(task for task in (active, pending) if task is not None),
                return_exceptions=True,
            )
            await registry.unload(model.name)


@pytest.mark.usefixtures("isolated_worker_state", "prometheus_registry")
@pytest.mark.parametrize("transport", ["queue", "zmq"])
async def test_grpc_deadline_retains_slot_until_real_worker_exit(
    _mlserver_settings, sum_model_settings, inference_request, tmp_path, transport
):
    settings = _mlserver_settings
    settings.parallel_workers = 1
    settings.parallel_inference_transport = transport
    settings.inference_max_outstanding_per_pool = 1
    settings.inference_max_input_bytes = 1024
    settings.inference_input_budget_bytes = 2048
    sum_model_settings.implementation = ControlledSumModel
    sum_model_settings.max_batch_size = sum_model_settings.max_batch_time = 0
    sum_model_settings.parameters.extra = {"runtime_predict_barrier": str(tmp_path)}
    server = MLServer(settings)
    registry = server._model_registry
    capacity = registry._admission.capacity
    assert capacity is not None
    startup = asyncio.create_task(server.start([sum_model_settings]))

    try:
        await wait_for_startup(server, startup, wait_for_grpc=True)
        model = await registry.get_model(sum_model_settings.name)
        assert isinstance(model, ParallelModel)
        dispatcher = model._dispatcher
        (worker,) = dispatcher._workers.values()
        blocked = inference_request.model_copy(deep=True)
        blocked.inputs[0].data.root[0] = BLOCKED_PREDICTION_VALUE
        async with aio.insecure_channel(f"{settings.host}:{settings.grpc_port}") as ch:
            stub = GRPCInferenceServiceStub(ch)
            call = stub.ModelInfer(
                ModelInferRequestConverter.from_types(blocked, model.name), timeout=1
            )
            async with asyncio.timeout(5):
                while not (tmp_path / "entered").exists():
                    if call.done():
                        raise AssertionError(await call)
                    await asyncio.sleep(0.01)
            with pytest.raises(aio.AioRpcError) as deadline:
                await call
            assert deadline.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED
            request = ModelInferRequestConverter.from_types(
                inference_request, model.name
            )
            with pytest.raises(aio.AioRpcError) as full:
                await stub.ModelInfer(request, timeout=3)
            assert full.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
            assert full.value.details() == "Inference work capacity exhausted"
            async with asyncio.timeout(5):
                while capacity.snapshot()[1]:
                    await asyncio.sleep(0.01)
            assert capacity.snapshot() == (1024, 0, 1, 0)

            (message_id,) = dispatcher._executions
            worker.kill()
            async with asyncio.timeout(10):
                while not (
                    dispatcher._ready_workers
                    and all(
                        candidate is not worker
                        for candidate in dispatcher._ready_workers.values()
                    )
                ):
                    await asyncio.sleep(0.01)
            assert capacity.snapshot() == (0, 0, 1, 1)
            dispatcher.confirm_worker_exit(worker)
            dispatcher._resolve_response(ModelResponseMessage(id=message_id))
            assert capacity.snapshot() == (0, 0, 1, 1)
            result = await stub.ModelInfer(request, timeout=5)
            assert ModelInferResponseConverter.to_types(result).outputs[
                0
            ].data.root == [6]
            assert capacity.snapshot() == (0, 0, 2, 2)
    finally:
        (tmp_path / "release").touch()
        await server.stop()
        await asyncio.gather(startup, return_exceptions=True)


@pytest.mark.usefixtures("prometheus_registry")
async def test_idle_grpc_stream_returns_input_reservation_on_cancel(
    _mlserver_settings, sum_model_settings, inference_request
):
    settings = _mlserver_settings
    settings.parallel_workers = 0
    settings.inference_max_input_bytes = settings.inference_input_budget_bytes = 1024
    server = MLServer(settings)
    capacity = server._model_registry._admission.capacity
    assert capacity is not None
    startup = asyncio.create_task(server.start([sum_model_settings]))
    try:
        await wait_for_startup(server, startup, wait_for_grpc=True)
        request = ModelInferRequestConverter.from_types(
            inference_request, sum_model_settings.name
        )
        async with aio.insecure_channel(f"{settings.host}:{settings.grpc_port}") as ch:
            stub = GRPCInferenceServiceStub(ch)
            stream = stub.ModelStreamInfer(timeout=10)
            try:
                async with asyncio.timeout(5):
                    while capacity.snapshot() != (1024, 1, 0, 0):
                        if stream.done():
                            pytest.fail(f"Idle stream ended: {await stream.code()}")
                        await asyncio.sleep(0.01)
                with pytest.raises(aio.AioRpcError) as unavailable:
                    await stub.ModelInfer(request, timeout=3)
                assert unavailable.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
            finally:
                stream.cancel()
            assert await stream.code() == grpc.StatusCode.CANCELLED
            async with asyncio.timeout(5):
                while capacity.snapshot() != (0, 0, 0, 0):
                    await asyncio.sleep(0.01)
            assert (await stub.ModelInfer(request, timeout=3)).outputs
    finally:
        await server.stop()
        await asyncio.gather(startup, return_exceptions=True)


@pytest.mark.usefixtures("prometheus_registry")
async def test_grpc_stream_releases_capacity_when_response_send_fails(
    _mlserver_settings, sum_model_settings, inference_request, monkeypatch
):
    settings = _mlserver_settings
    settings.parallel_workers = 0
    settings.grpc_max_message_length = 1024
    settings.inference_max_input_bytes = settings.inference_input_budget_bytes = 1024
    settings.inference_max_outstanding_per_pool = 1
    server = MLServer(settings)
    capacity = server._model_registry._admission.capacity
    assert capacity is not None
    startup = asyncio.create_task(server.start([sum_model_settings]))
    try:
        await wait_for_startup(server, startup, wait_for_grpc=True)
        model = await server._model_registry.get_model(sum_model_settings.name)

        async def predict_stream(payloads):
            async for payload in payloads:
                reply = await model.predict(payload)
                reply.outputs[0].name = "o" * 2048
                yield reply

        monkeypatch.setattr(model, "predict_stream", predict_stream)
        request = ModelInferRequestConverter.from_types(
            inference_request, sum_model_settings.name
        )
        async with aio.insecure_channel(f"{settings.host}:{settings.grpc_port}") as ch:
            stub = GRPCInferenceServiceStub(ch)
            call = stub.ModelStreamInfer(timeout=5)
            await call.write(request)
            await call.done_writing()
            with pytest.raises(aio.AioRpcError) as failed:
                await call.read()
            assert failed.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
            assert "larger than max" in failed.value.details()
            async with asyncio.timeout(3):
                while capacity.snapshot() != (0, 0, 1, 1):
                    await asyncio.sleep(0.01)
            assert (await stub.ModelInfer(request, timeout=3)).outputs
    finally:
        await server.stop()
        await asyncio.gather(startup, return_exceptions=True)
