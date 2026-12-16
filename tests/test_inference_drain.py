import asyncio
import json
import os
import signal
import struct
from multiprocessing import Queue
from threading import Event
from unittest.mock import Mock

import grpc
import pytest
from grpc import aio
from httpx import ASGITransport, AsyncClient, RemoteProtocolError
from starlette.requests import ClientDisconnect

from mlserver.errors import InferenceOverloaded
from mlserver.inference_capacity import InferenceCapacity
from mlserver.grpc.converters import ModelInferRequestConverter
from mlserver.grpc.dataplane_pb2_grpc import GRPCInferenceServiceStub
from mlserver.handlers.custom import custom_handler
from mlserver.batching.adaptive import AdaptiveBatcher
from mlserver.inference_lifetime import finish_inference, inference_cleanup
from mlserver.model import MLModel
from mlserver.parallel.dispatcher import Dispatcher
from mlserver.parallel.errors import NoWorkersAvailable, WorkerError
from mlserver.parallel.messages import ModelRequestMessage, ModelResponseMessage
from mlserver.parallel.model import ParallelModel
from mlserver.parallel.worker import Worker
from mlserver.registry import MultiModelRegistry
from mlserver.server import MLServer
from .fixtures import BLOCKED_PREDICTION_VALUE, ControlledSumModel, SumModel
from .utils import wait_for_event_or_task, wait_for_startup


# Live worker replacement


@pytest.mark.usefixtures("prometheus_registry")
@pytest.mark.parametrize("transport", ["queue", "zmq"])
@pytest.mark.parametrize(
    "mode",
    [
        "json",
        "worker-json",
        "worker-binary",
        "batched",
        "grpc-raw",
        "grpc-stream",
        "sse",
    ],
)
async def test_live_reload_drains_accepted_worker_requests(
    _mlserver_settings,
    sum_model_settings,
    inference_request,
    tmp_path,
    monkeypatch,
    transport,
    mode,
):
    settings = _mlserver_settings
    settings.parallel_workers = 1
    settings.parallel_inference_transport = transport
    settings.rest_worker_json = mode == "worker-json"
    settings.rest_binary_tensor = settings.rest_worker_binary = mode == "worker-binary"
    settings.grpc_raw_input_buffers = mode == "grpc-raw"
    settings.gzip_enabled = mode != "sse"
    settings.strict_readiness = False

    old = sum_model_settings.model_copy(deep=True)
    old.implementation = ControlledSumModel
    old.max_batch_size = 2 if mode == "batched" else 0
    old.max_batch_time = 0.01 if mode == "batched" else 0
    old.parameters.extra = {
        "runtime_predict_barrier": str(tmp_path),
        "runtime_output_name": "old",
    }
    new = old.model_copy(deep=True)
    new.parameters.extra = {"runtime_output_name": "new"}
    other = new.model_copy(deep=True)
    other.name = "other-model"
    if mode == "worker-binary":
        other.parameters.inference_pool_gid = "isolated"
    server = MLServer(settings)
    startup = asyncio.create_task(server.start([old]))
    url = f"http://{settings.host}:{settings.http_port}"
    prediction = mutation = None
    paused_worker = None
    before_send, allow_send = asyncio.Event(), asyncio.Event()
    swapping, allow_swap = asyncio.Event(), asyncio.Event()
    try:
        async with AsyncClient(base_url=url) as http, aio.insecure_channel(
            f"{settings.host}:{settings.grpc_port}"
        ) as channel:
            await wait_for_startup(server, startup, wait_for_grpc=True)
            registry = server._model_registry
            await registry.load(other)
            grpc_client = GRPCInferenceServiceStub(channel)
            original = inference_request.model_copy(deep=True)
            original.id = "hold-for-drain"
            original.inputs[0].data.root[0] = BLOCKED_PREDICTION_VALUE
            inference = f"/v2/models/{old.name}/infer"
            instance = await registry.get_model(old.name)
            assert isinstance(instance, ParallelModel)
            if mode == "batched":
                assert AdaptiveBatcher.get_batcher(instance) is not None
            dispatcher = instance._dispatcher

            async def pause_before_worker_swap(model):
                if model is instance:
                    swapping.set()
                    await allow_swap.wait()
                return model

            registry._on_model_unload.insert(0, pause_before_worker_swap)

            if mode == "worker-binary":
                paused_worker = next(iter(dispatcher._workers.values()))
                os.kill(paused_worker.pid, signal.SIGSTOP)
            elif mode == "batched":
                dispatch = dispatcher.dispatch_request

                async def delayed_dispatch(message):
                    if message.model_name == old.name:
                        before_send.set()
                        await allow_send.wait()
                    return await dispatch(message)

                monkeypatch.setattr(dispatcher, "dispatch_request", delayed_dispatch)

            async def send(path, payload):
                if mode != "worker-binary":
                    return await http.post(path, json=payload.model_dump(mode="json"))
                header = payload.model_dump(mode="json", exclude_none=True)
                tensor = header["inputs"][0]
                data = tensor.pop("data")
                raw = struct.pack(f"<{len(data)}i", *data)
                tensor["parameters"] = {"binary_data_size": len(raw)}
                serialized = json.dumps(header).encode()
                return await http.post(
                    path,
                    content=serialized + raw,
                    headers={
                        "content-type": "application/octet-stream",
                        "inference-header-content-length": str(len(serialized)),
                    },
                )

            async def predict(payload):
                if mode.startswith("grpc"):
                    frame = ModelInferRequestConverter.from_types(
                        payload, old.name, use_raw=mode == "grpc-raw"
                    )
                    if mode == "grpc-stream":

                        async def frames():
                            yield frame

                        replies = [
                            reply
                            async for reply in grpc_client.ModelStreamInfer(
                                frames(), timeout=15
                            )
                        ]
                        assert len(replies) == 1
                        reply = replies[0]
                    else:
                        reply = await grpc_client.ModelInfer(frame, timeout=15)
                    return reply.id, reply.outputs[0].name
                if mode == "sse":
                    response = await send(inference + "_stream", payload)
                    response.raise_for_status()
                    data = next(
                        line
                        for line in response.text.splitlines()
                        if line.startswith("data:")
                    )
                    body = json.loads(data.removeprefix("data:"))
                else:
                    response = await send(inference, payload)
                    response.raise_for_status()
                    body = response.json()
                return body["id"], body["outputs"][0]["name"]

            prediction = asyncio.create_task(predict(original))
            async with asyncio.timeout(8):
                while True:
                    if paused_worker is not None and dispatcher._executions:
                        assert not (tmp_path / "entered").exists()
                        break
                    if mode == "batched" and before_send.is_set():
                        assert not dispatcher._executions
                        break
                    if mode != "batched" and (tmp_path / "entered").exists():
                        break
                    if prediction.done():
                        response = prediction.result()
                        pytest.fail(f"Inference ended before worker entry: {response}")
                    await asyncio.sleep(0.01)
            mutation = asyncio.create_task(registry.load(new))
            async with asyncio.timeout(5):
                while not registry._admission.is_draining(instance):
                    await asyncio.sleep(0)
            if paused_worker is not None:
                os.kill(paused_worker.pid, signal.SIGCONT)
                paused_worker = None
            allow_send.set()
            async with asyncio.timeout(5):
                while not (tmp_path / "entered").exists():
                    await asyncio.sleep(0.01)
            body = inference_request.model_dump(mode="json")
            assert (await send(inference, inference_request)).status_code == 503
            assert (
                await http.post(
                    f"/v2/models/{old.name}/versions/{old.version}/infer", json=body
                )
            ).status_code == 503
            assert (await http.get(f"/v2/models/{old.name}/ready")).status_code != 200
            assert (await http.get("/v2/health/ready")).status_code == 200
            stream = f"/v2/models/{old.name}/infer_stream"
            assert (await http.post(stream, json=body)).status_code == 503
            assert (
                await http.post("/my-custom-endpoint", json=[1, 2])
            ).status_code == 503
            assert (
                await http.post(f"/v2/models/{other.name}/infer", json=body)
            ).status_code == 200
            grpc_request = ModelInferRequestConverter.from_types(
                inference_request, old.name
            )
            with pytest.raises(aio.AioRpcError) as error:
                await grpc_client.ModelInfer(grpc_request, timeout=5)
            assert error.value.code() == grpc.StatusCode.UNAVAILABLE

            async def requests():
                yield grpc_request

            with pytest.raises(aio.AioRpcError) as stream_error:
                await grpc_client.ModelStreamInfer(requests(), timeout=5).read()
            assert stream_error.value.code() == grpc.StatusCode.UNAVAILABLE
            assert not mutation.done()
            (tmp_path / "release").touch()
            assert await asyncio.wait_for(prediction, 5) == (original.id, "old")
            await wait_for_event_or_task(swapping, mutation)
            assert await registry.get_model(new.name) is not instance
            assert not await server._data_plane.model_ready(new.name)
            assert (await send(inference, inference_request)).status_code == 503
            with pytest.raises(aio.AioRpcError) as swapping_error:
                await grpc_client.ModelInfer(grpc_request, timeout=5)
            assert swapping_error.value.code() == grpc.StatusCode.UNAVAILABLE
            assert (
                await http.post(f"/v2/models/{other.name}/infer", json=body)
            ).status_code == 200
            allow_swap.set()
            await asyncio.wait_for(mutation, 10)
            _, output_name = await predict(inference_request)
            assert output_name == "new"
    finally:
        if paused_worker is not None and paused_worker.exitcode is None:
            os.kill(paused_worker.pid, signal.SIGCONT)
        allow_send.set()
        allow_swap.set()
        (tmp_path / "release").touch()
        pending = [task for task in (prediction, mutation) if task is not None]
        await asyncio.gather(*pending, return_exceptions=True)
        await server.stop()
        await asyncio.gather(startup, return_exceptions=True)


# Dispatch ownership and delivery outcomes


@pytest.mark.usefixtures("prometheus_registry")
@pytest.mark.parametrize("terminal", ["response", "worker-exit"])
async def test_cancelled_worker_waiter_keeps_the_model_until_execution_settles(
    sum_model_settings, terminal
):
    registry = MultiModelRegistry()
    capacity = InferenceCapacity(1, None, None)
    registry._admission.capacity = capacity
    model = await registry.load(sum_model_settings)
    worker = Mock(spec=Worker, pid=123)
    dispatcher = Dispatcher({worker.pid: worker}, Mock())
    request = ModelRequestMessage(model_name=model.name, method_name="predict")
    sent = asyncio.Event()
    worker.send_request.side_effect = lambda _, **kwargs: sent.set()

    async def infer():
        with registry._admission.accept(model, model.name):
            return await dispatcher.dispatch_request(request)

    inference = asyncio.create_task(infer())
    unload = None
    reply = ModelResponseMessage(id=request.id)
    try:
        await asyncio.wait_for(sent.wait(), 5)
        inference.cancel()
        with pytest.raises(asyncio.CancelledError):
            await inference
        assert not dispatcher._async_responses._futures
        with pytest.raises(InferenceOverloaded):
            with registry._admission.accept(model, model.name):
                pytest.fail("cancelled caller freed work before completion")
        unload = asyncio.create_task(registry.unload(model.name))
        async with asyncio.timeout(5):
            while not registry._admission.is_draining(model):
                await asyncio.sleep(0)
        dispatcher.revoke_worker(worker, -1)
        assert not unload.done()
        assert request.id in dispatcher._executions
        if terminal == "worker-exit":
            dispatcher.confirm_worker_exit(worker)
        else:
            dispatcher._resolve_response(reply)
        await asyncio.wait_for(unload, 5)
        dispatcher._resolve_response(reply)
        dispatcher.confirm_worker_exit(worker)
        assert not dispatcher._executions
        assert not registry._admission._uses
        assert not capacity._outstanding
    finally:
        dispatcher.confirm_worker_exit(worker)
        inference.cancel()
        await asyncio.gather(inference, return_exceptions=True)
        if unload is not None:
            await asyncio.gather(unload, return_exceptions=True)
        if await registry.get_models():
            await registry.unload(model.name)
        await dispatcher.stop()


@pytest.mark.usefixtures("prometheus_registry")
async def test_exit_before_queue_registration_cannot_strand_execution(
    sum_model_settings, monkeypatch
):
    registry = MultiModelRegistry(model_operation_timeout=1)
    capacity = InferenceCapacity(1, None, None)
    registry._admission.capacity = capacity
    model = await registry.load(sum_model_settings)
    worker = Mock(spec=Worker, pid=123)
    dispatcher = Dispatcher({worker.pid: worker}, Mock())
    select = dispatcher._get_worker

    def select_then_exit():
        selected = select()
        dispatcher.on_worker_stop(worker, 1)
        return selected

    monkeypatch.setattr(dispatcher, "_get_worker", select_then_exit)
    request = ModelRequestMessage(model_name=model.name, method_name="predict")
    try:
        with registry._admission.accept(model, model.name):
            with pytest.raises(NoWorkersAvailable):
                await asyncio.wait_for(dispatcher.dispatch_request(request), 1)
        worker.send_request.assert_not_called()
        assert not dispatcher._executions
        assert not capacity._outstanding
        assert not dispatcher._async_responses._futures
    finally:
        dispatcher.confirm_worker_exit(worker)
        await dispatcher.stop()
        await registry.unload(model.name)


@pytest.mark.usefixtures("prometheus_registry")
async def test_uncertain_queue_send_waits_for_worker_outcome(
    sum_model_settings, monkeypatch
):
    registry = MultiModelRegistry(model_operation_timeout=0.1)
    capacity = InferenceCapacity(1, None, None)
    registry._admission.capacity = capacity
    model = await registry.load(sum_model_settings)
    worker = Mock(spec=Worker, pid=123)
    dispatcher = Dispatcher({worker.pid: worker}, Mock())
    request = ModelRequestMessage(model_name=model.name, method_name="predict")
    queue = Queue()
    worker._requests = queue
    worker.send_request = Worker.send_request.__get__(worker)
    put = queue.put

    def interrupted(message):
        put(message)
        raise OSError("interrupted handoff")

    monkeypatch.setattr(queue, "put", interrupted)
    try:
        with registry._admission.accept(model, model.name):
            with pytest.raises(OSError, match="interrupted handoff"):
                await dispatcher.dispatch_request(request)
        with pytest.raises(InferenceOverloaded):
            with registry._admission.accept(model, model.name):
                pytest.fail("uncertain delivery freed the work slot")
        delivered = await asyncio.to_thread(queue.get, True, 3)
        assert delivered.id == request.id
        assert not dispatcher._async_responses._futures
        with pytest.raises(TimeoutError):
            await registry.unload(model.name)
        dispatcher._resolve_response(ModelResponseMessage(id=request.id))
        monkeypatch.setattr(queue, "put", put)
        queue.close()
        with registry._admission.accept(model, model.name):
            with pytest.raises(ValueError, match="closed"):
                await dispatcher.dispatch_request(request)
        assert not dispatcher._executions
        assert not capacity._outstanding
        await registry.unload(model.name)
    finally:
        queue.close()
        await asyncio.to_thread(queue.join_thread)
        dispatcher.confirm_worker_exit(worker)
        await dispatcher.stop()
        if await registry.get_models():
            await registry.unload(model.name)


@pytest.mark.usefixtures("prometheus_registry")
async def test_worker_outlives_foreign_dispatch_loop(sum_model_settings):
    registry = MultiModelRegistry(model_operation_timeout=1)
    model = await registry.load(sum_model_settings)
    worker = Mock(spec=Worker, pid=123)
    dispatcher = Dispatcher({worker.pid: worker}, Mock())
    request = ModelRequestMessage(model_name=model.name, method_name="predict")

    async def foreign_client():
        sent = asyncio.Event()
        worker.send_request.side_effect = lambda _, **kwargs: sent.set()
        waiting = asyncio.create_task(dispatcher.dispatch_request(request))
        try:
            await asyncio.wait_for(sent.wait(), 3)
        finally:
            waiting.cancel()
            await asyncio.gather(waiting, return_exceptions=True)

    try:
        with registry._admission.accept(model, model.name):
            await asyncio.to_thread(lambda: asyncio.run(foreign_client()))
        assert registry._admission.has_pending
        dispatcher._resolve_response(ModelResponseMessage(id=request.id))
        await registry.unload(model.name)
        assert not registry._admission.has_pending
    finally:
        dispatcher.confirm_worker_exit(worker)
        await dispatcher.stop()


# Server shutdown


@pytest.mark.usefixtures("prometheus_registry")
@pytest.mark.parametrize(
    "expire, loading",
    [(False, False), (True, False), (True, True)],
    ids=["graceful", "deadline", "deadline-during-startup"],
)
async def test_shutdown_drains_or_ends_transport_waiting_for_native_work(
    _mlserver_settings,
    sum_model_settings,
    inference_request,
    monkeypatch,
    expire,
    loading,
):
    settings = _mlserver_settings
    settings.parallel_workers = 0
    settings.model_operation_timeout = 60
    settings.shutdown_drain_timeout = 0.1 if expire else 10
    server = MLServer(settings)
    models = [sum_model_settings]
    starting, finish_startup = asyncio.Event(), asyncio.Event()
    if loading:
        slow = sum_model_settings.model_copy(deep=True)
        slow.name = "still-loading"
        models.append(slow)
        original_load = SumModel.load

        async def load(model):
            if model.name == slow.name:
                starting.set()
                await finish_startup.wait()
            return await original_load(model)

        monkeypatch.setattr(SumModel, "load", load)
    startup = asyncio.create_task(server.start(models))
    entered, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
    index_entered, index_release = asyncio.Event(), asyncio.Event()
    upload_release = asyncio.Event()
    request = index = upload = shutdown = None
    try:
        registry = server._model_registry
        if loading:
            await wait_for_event_or_task(starting, startup)
            async with asyncio.timeout(5):
                while not (
                    server._rest_server._server.started
                    and await server._data_plane.model_ready(sum_model_settings.name)
                ):
                    if startup.done():
                        await startup
                        pytest.fail("Server exited during startup")
                    await asyncio.sleep(0.01)
        else:
            await wait_for_startup(server, startup)
        model = await registry.get_model(sum_model_settings.name)
        predict = model.predict

        async def work(payload):
            entered.set()
            await release.wait()
            response = await predict(payload)
            finished.set()
            return response

        async def blocked(payload):
            return await finish_inference(work(payload))

        monkeypatch.setattr(model, "predict", blocked)
        list_models = server._model_repository.list

        async def blocked_index():
            index_entered.set()
            await index_release.wait()
            return await list_models()

        monkeypatch.setattr(server._model_repository, "list", blocked_index)
        url = f"http://{settings.host}:{settings.http_port}"
        async with AsyncClient(base_url=url) as http:
            infer_path = f"/v2/models/{model.name}/infer"
            request = asyncio.create_task(
                http.post(
                    infer_path,
                    json=inference_request.model_dump(mode="json"),
                )
            )
            await wait_for_event_or_task(entered, request)
            index = asyncio.create_task(http.post("/v2/repository/index", json={}))
            await wait_for_event_or_task(index_entered, index)
            if expire:
                body = inference_request.model_dump_json().encode()

                async def upload_body():
                    yield body[:1]
                    await upload_release.wait()
                    yield body[1:]

                upload = asyncio.create_task(
                    http.post(
                        infer_path,
                        content=upload_body(),
                        headers={"content-type": "application/json"},
                    )
                )
                async with asyncio.timeout(5):
                    while len(server._rest_server._inference_handlers) < 2:
                        await asyncio.sleep(0)
                assert len(server._rest_server._inference_waiters) == 1
            shutdown = asyncio.create_task(server.stop())
            async with asyncio.timeout(5):
                while not registry._admission.closed:
                    await asyncio.sleep(0)
            assert not shutdown.done()
            if expire:
                response = await asyncio.wait_for(request, 5)
                assert response.status_code == 500
                assert not index.done()
                assert not shutdown.done()
                assert not finished.is_set()
                assert registry._admission.has_pending
                assert await registry.get_model(model.name) is model
                upload_release.set()
                assert (await asyncio.wait_for(upload, 5)).status_code == 503
            else:
                # The shorter model operation expires while shutdown continues
                # to wait for the same accepted prediction. Apply this deadline
                # only after startup and the inference barrier have completed.
                monkeypatch.setattr(registry, "_model_operation_timeout", 0.1)
                async with asyncio.timeout(3):
                    with pytest.raises(TimeoutError):
                        await registry.unload(model.name)
                assert await registry.get_model(model.name) is model
                release.set()
                assert (await asyncio.wait_for(request, 5)).status_code == 200
                assert finished.is_set()
            index_release.set()
            assert (await asyncio.wait_for(index, 5)).status_code == 200
            finish_startup.set()
            if expire:
                done, _ = await asyncio.wait((shutdown,), timeout=0.03)
                assert not done, "shutdown abandoned retained native execution"
                release.set()
            await asyncio.wait_for(shutdown, 5)
            assert finished.is_set()
    finally:
        finish_startup.set()
        release.set()
        index_release.set()
        upload_release.set()
        pending = [t for t in (request, index, upload, shutdown) if t is not None]
        await asyncio.gather(*pending, return_exceptions=True)
        if shutdown is None:
            await server.stop()
        await asyncio.gather(startup, return_exceptions=True)
        async with asyncio.timeout(5):
            while (
                server._model_registry._admission.has_pending
                or server._rest_server._inference_handlers
            ):
                await asyncio.sleep(0)
        assert not server._rest_server._inference_waiters


@pytest.mark.usefixtures("prometheus_registry")
async def test_shutdown_ends_rest_stream_wait_while_generator_cleans_up(
    _mlserver_settings, sum_model_settings, inference_request, monkeypatch
):
    settings = _mlserver_settings
    settings.parallel_workers = 0
    settings.shutdown_drain_timeout = 0.1
    server = MLServer(settings)
    startup = asyncio.create_task(server.start([sum_model_settings]))
    cleaning, release = asyncio.Event(), asyncio.Event()
    shutdown = None
    try:
        await wait_for_startup(server, startup)
        registry = server._model_registry
        model = await registry.get_model(sum_model_settings.name)

        async def stream(payloads):
            try:
                yield await model.predict(await anext(payloads))
            finally:
                cleaning.set()
                await finish_inference(release.wait())

        monkeypatch.setattr(model, "predict_stream", stream)
        url = f"http://{settings.host}:{settings.http_port}"
        async with AsyncClient(base_url=url) as client:
            async with client.stream(
                "POST",
                f"/v2/models/{model.name}/infer_stream",
                json=inference_request.model_dump(mode="json"),
            ) as response:
                assert response.status_code == 200
                await asyncio.wait_for(cleaning.wait(), 5)
                shutdown = asyncio.create_task(server.stop())
                assert registry._admission.has_pending
                assert await registry.get_model(model.name) is model
                with pytest.raises(RemoteProtocolError):
                    await asyncio.wait_for(response.aread(), 5)
                assert not shutdown.done()
                release.set()
                await asyncio.wait_for(shutdown, 5)
    finally:
        release.set()
        if shutdown is not None:
            await asyncio.gather(shutdown, return_exceptions=True)
        if not startup.done():
            await server.stop()
        await asyncio.gather(startup, return_exceptions=True)
        async with asyncio.timeout(5):
            while (
                server._model_registry._admission.has_pending
                or server._rest_server._inference_handlers
            ):
                await asyncio.sleep(0)
        assert not server._rest_server._inference_waiters


# Streaming and cancellation


@pytest.mark.usefixtures("prometheus_registry")
@pytest.mark.parametrize("protocol", ["grpc", "rest"])
@pytest.mark.parametrize("natural", [False, True], ids=["cancelled", "exhausted"])
async def test_stream_cancellation_keeps_instance_through_generator_cleanup(
    _mlserver_settings,
    sum_model_settings,
    inference_request,
    monkeypatch,
    protocol,
    natural,
):
    from mlserver.inference_lifetime import _StreamLifetime

    settings = _mlserver_settings
    settings.parallel_workers = 0
    settings.gzip_enabled = False
    server = MLServer(settings)
    startup = asyncio.create_task(server.start([sum_model_settings]))
    iterating, cleaning, release = (
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )
    cancelled = asyncio.Event()
    cancel_stream = _StreamLifetime.cancel

    def cancel(lifetime, driver):
        cancel_stream(lifetime, driver)
        cancelled.set()

    monkeypatch.setattr(_StreamLifetime, "cancel", cancel)
    unload = None
    try:
        await wait_for_startup(server, startup, wait_for_grpc=protocol == "grpc")
        registry = server._model_registry
        model = await registry.get_model(sum_model_settings.name)

        async def stream(payloads):
            try:
                yield await model.predict(await anext(payloads))
                iterating.set()
                if not natural:
                    await release.wait()
            finally:
                with inference_cleanup():
                    cleaning.set()
                    await release.wait()

        monkeypatch.setattr(model, "predict_stream", stream)
        if protocol == "grpc":

            async def requests():
                yield ModelInferRequestConverter.from_types(
                    inference_request, model.name
                )

            target = f"{settings.host}:{settings.grpc_port}"
            async with aio.insecure_channel(target) as channel:
                call = GRPCInferenceServiceStub(channel).ModelStreamInfer(
                    requests(), timeout=8
                )
                assert (await call.read()).outputs
                await asyncio.wait_for(iterating.wait(), 5)
                assert call.cancel()
        else:
            url = f"http://{settings.host}:{settings.http_port}"
            async with AsyncClient(base_url=url) as client:
                # Leave the response context while the next chunk is blocked.
                async with client.stream(
                    "POST",
                    f"/v2/models/{model.name}/infer_stream",
                    json=inference_request.model_dump(mode="json"),
                ) as response:
                    assert response.status_code == 200
                    assert await anext(response.aiter_bytes())
                    await asyncio.wait_for(iterating.wait(), 5)

        await asyncio.wait_for(cleaning.wait(), 5)
        await asyncio.wait_for(cancelled.wait(), 5)
        unload = asyncio.create_task(registry.unload(model.name))
        async with asyncio.timeout(5):
            while not registry._admission.is_draining(model):
                if unload.done():
                    await unload
                    pytest.fail("model unloaded before stream cleanup completed")
                await asyncio.sleep(0)
        done, _ = await asyncio.wait((unload,), timeout=0.03)
        assert not done, "model unloaded before stream cleanup completed"
        release.set()
        await asyncio.wait_for(unload, 5)
    finally:
        release.set()
        if unload is not None:
            await asyncio.gather(unload, return_exceptions=True)
        await server.stop()
        await asyncio.gather(startup, return_exceptions=True)


@pytest.mark.usefixtures("prometheus_registry")
@pytest.mark.parametrize("streaming", [False, True], ids=["unary", "default-stream"])
async def test_grpc_cancellation_reaches_cooperative_prediction(
    _mlserver_settings, sum_model_settings, inference_request, monkeypatch, streaming
):
    settings = _mlserver_settings
    settings.parallel_workers = 0
    server = MLServer(settings)
    startup = asyncio.create_task(server.start([sum_model_settings]))
    entered, cleaned = asyncio.Event(), asyncio.Event()
    release = asyncio.Event()
    try:
        await wait_for_startup(server, startup, wait_for_grpc=True)
        registry = server._model_registry
        model = await registry.get_model(sum_model_settings.name)
        predict = model.predict

        async def prediction(payload):
            entered.set()
            try:
                await release.wait()
                return await predict(payload)
            finally:
                cleaned.set()

        monkeypatch.setattr(model, "predict", prediction)
        async with aio.insecure_channel(f"{settings.host}:{settings.grpc_port}") as ch:
            client = GRPCInferenceServiceStub(ch)
            request = ModelInferRequestConverter.from_types(
                inference_request, model.name
            )

            async def requests():
                yield request

            call = (
                client.ModelStreamInfer(requests(), timeout=10)
                if streaming
                else client.ModelInfer(request, timeout=10)
            )
            await asyncio.wait_for(entered.wait(), 5)
            assert call.cancel()
            await asyncio.wait_for(cleaned.wait(), 5)
            await asyncio.wait_for(registry.unload(model.name), 5)
    finally:
        release.set()
        await server.stop()
        await asyncio.gather(startup, return_exceptions=True)


@pytest.mark.usefixtures("prometheus_registry")
@pytest.mark.parametrize("failed_write", [False, True], ids=["model", "transport"])
async def test_rest_stream_distinguishes_runtime_and_transport_io_failure(
    settings, sum_model_settings, inference_request, monkeypatch, failed_write
):
    settings.parallel_workers = 0
    server = MLServer(settings)
    registry = server._model_registry
    error = OSError("stream I/O failure")

    async def predict_stream(model, payloads):
        payload = await anext(payloads)
        if not failed_write:
            raise error
        yield await model.predict(payload)

    monkeypatch.setattr(SumModel, "predict_stream", predict_stream)
    model = await registry.load(sum_model_settings)

    async def app(scope, receive, send):
        async def write(message):
            if failed_write and message["type"] == "http.response.body":
                raise error
            await send(message)

        await server._rest_server._app(scope, receive, write)

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            with pytest.raises(ClientDisconnect if failed_write else OSError) as caught:
                await client.post(
                    f"/v2/models/{model.name}/infer_stream",
                    json=inference_request.model_dump(mode="json"),
                )
            assert (caught.value.__cause__ if failed_write else caught.value) is error
        assert not registry._admission.has_pending
    finally:
        await registry.unload(model.name)


# Custom REST routes


@pytest.mark.usefixtures("prometheus_registry")
async def test_published_custom_route_serves_before_old_cleanup_finishes(
    settings, sum_model_settings, inference_request, monkeypatch
):
    settings.parallel_workers = 0
    server = MLServer(settings)
    registry = server._model_registry
    cleaning, release = asyncio.Event(), asyncio.Event()

    @custom_handler(rest_path="/my-custom-endpoint")
    async def endpoint(model):
        return "old" if model is old else "new"

    async def pause_old_cleanup(model):
        if model is old:
            cleaning.set()
            await release.wait()
        return model

    monkeypatch.setattr(ControlledSumModel, "my_payload", endpoint)
    registry._on_model_unload.insert(0, pause_old_cleanup)
    sum_model_settings.implementation = ControlledSumModel
    old = await registry.load(sum_model_settings)
    next_settings = sum_model_settings.model_copy(deep=True)
    next_settings.parameters.extra = {"runtime_output_name": "replacement"}
    replacement = asyncio.create_task(registry.load(next_settings))
    try:
        await wait_for_event_or_task(cleaning, replacement)
        assert await registry.get_model(old.name, old.version) is not old
        assert await server._data_plane.model_ready(old.name, old.version)
        result = await server._data_plane.infer(inference_request, old.name)
        assert result.outputs[0].name == "replacement"
        async with AsyncClient(
            transport=ASGITransport(app=server._rest_server._app),
            base_url="http://test",
        ) as client:
            response = await client.post("/my-custom-endpoint")
            assert (response.status_code, response.json()) == (200, "new")
        release.set()
        await asyncio.wait_for(replacement, 5)
    finally:
        release.set()
        await asyncio.gather(replacement, return_exceptions=True)
        await registry.unload(old.name)


@pytest.mark.usefixtures("prometheus_registry")
async def test_wrapped_custom_route_drains_with_its_published_instance(
    settings, sum_model_settings, monkeypatch
):
    settings.parallel_workers = 0
    server = MLServer(settings)
    registry = server._model_registry
    preparing, publish = asyncio.Event(), asyncio.Event()
    entered, release = asyncio.Event(), asyncio.Event()
    unloaded = asyncio.Event()

    @custom_handler(rest_path="/my-custom-endpoint")
    async def endpoint(model):
        entered.set()
        await release.wait()
        return model.name

    monkeypatch.setattr(SumModel, "my_payload", endpoint)

    async def wrap(inner):
        class Wrapper(MLModel):
            async def load(self):
                inner.ready = await inner.load()
                preparing.set()
                await publish.wait()
                return inner.ready

            async def unload(self):
                unloaded.set()
                return await inner.unload()

        return Wrapper(inner.settings)

    registry._on_model_load.append(wrap)
    path = "/my-custom-endpoint"
    load = asyncio.create_task(registry.load(sum_model_settings))
    request = unload = None
    async with AsyncClient(
        transport=ASGITransport(app=server._rest_server._app), base_url="http://test"
    ) as client:
        try:
            await wait_for_event_or_task(preparing, load)
            assert (await client.post(path)).status_code == 400
            publish.set()
            model = await asyncio.wait_for(load, 5)
            request = asyncio.create_task(client.post(path))
            await wait_for_event_or_task(entered, request)
            unload = asyncio.create_task(registry.unload(model.name))
            async with asyncio.timeout(5):
                while not registry._admission.is_draining(model):
                    await asyncio.sleep(0)
            assert (await client.post(path)).status_code == 503
            assert not unloaded.is_set()
            release.set()
            response = await asyncio.wait_for(request, 5)
            assert (response.status_code, response.json()) == (200, model.name)
            await asyncio.wait_for(unload, 5)
            assert unloaded.is_set()
            assert (await client.post(path)).status_code == 404
        finally:
            publish.set()
            release.set()
            await asyncio.gather(
                *(t for t in (load, request, unload) if t is not None),
                return_exceptions=True,
            )
            if await registry.get_models():
                await registry.unload(sum_model_settings.name)


@pytest.mark.usefixtures("prometheus_registry")
async def test_custom_rest_cancellation_reaches_admitted_handler(
    settings, sum_model_settings, monkeypatch
):
    settings.parallel_workers = 0
    server = MLServer(settings)
    entered, cleaned, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    cleaning = asyncio.Event()

    @custom_handler(rest_path="/my-custom-endpoint")
    async def blocked(model):
        entered.set()
        try:
            await release.wait()
            return model.name
        finally:
            cleaning.set()
            await release.wait()
            cleaned.set()

    monkeypatch.setattr(SumModel, "my_payload", blocked)
    registry = server._model_registry
    model = await registry.load(sum_model_settings)
    async with AsyncClient(
        transport=ASGITransport(app=server._rest_server._app),
        base_url="http://test",
    ) as client:
        request = asyncio.create_task(client.post("/my-custom-endpoint"))
        try:
            await wait_for_event_or_task(entered, request)
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
            await asyncio.wait_for(cleaning.wait(), 5)
            assert registry._admission.has_pending
            release.set()
            await asyncio.wait_for(cleaned.wait(), 5)
            await asyncio.wait_for(registry.unload(model.name), 5)
        finally:
            release.set()
            await asyncio.gather(request, return_exceptions=True)
            if await registry.get_models():
                await registry.unload(model.name)


@pytest.mark.usefixtures("prometheus_registry")
@pytest.mark.parametrize("phase", ["endpoint", "dependency", "background", "stream"])
async def test_custom_rest_thread_stays_owned_after_cancellation(
    settings, sum_model_settings, monkeypatch, phase
):
    from fastapi import Depends
    from starlette.background import BackgroundTask
    from starlette.responses import Response, StreamingResponse

    settings.parallel_workers = 0
    server = MLServer(settings)
    entered, exited = asyncio.Event(), asyncio.Event()
    release = Event()
    loop = asyncio.get_running_loop()

    def block():
        loop.call_soon_threadsafe(entered.set)
        try:
            assert release.wait(10)
        finally:
            loop.call_soon_threadsafe(exited.set)

    def sync_endpoint(model):
        block()
        return Response()

    async def dependency(model, dep=Depends(block)):
        return Response()

    async def background(model):
        return Response(background=BackgroundTask(block))

    def chunks():
        block()
        yield b"chunk"

    async def stream(model):
        return StreamingResponse(chunks())

    endpoints = dict(
        endpoint=sync_endpoint,
        dependency=dependency,
        background=background,
        stream=stream,
    )
    route = custom_handler(rest_path="/my-custom-endpoint")(endpoints[phase])
    monkeypatch.setattr(SumModel, "my_payload", route)
    registry = server._model_registry
    model = await registry.load(sum_model_settings)
    mutation = None
    async with AsyncClient(
        transport=ASGITransport(app=server._rest_server._app), base_url="http://test"
    ) as client:
        request = asyncio.create_task(client.post("/my-custom-endpoint"))
        try:
            await wait_for_event_or_task(entered, request)
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
            mutation = asyncio.create_task(registry.unload(model.name))
            async with asyncio.timeout(5):
                while not registry._admission.is_draining(model):
                    if mutation.done():
                        await mutation
                        pytest.fail("Model unloaded while its thread was running")
                    await asyncio.sleep(0)
            assert registry._admission.has_pending
            done, _ = await asyncio.wait((mutation,), timeout=0.03)
            assert not done, "Model unloaded while its custom-route thread was running"
            release.set()
            await asyncio.wait_for(exited.wait(), 5)
            await asyncio.wait_for(mutation, 5)
        finally:
            release.set()
            tasks = [request] if mutation is None else [request, mutation]
            try:
                if entered.is_set():
                    await asyncio.wait_for(exited.wait(), 5)
            finally:
                await asyncio.gather(*tasks, return_exceptions=True)
                if await registry.get_models():
                    await registry.unload(model.name)


# Worker serialization failures


@pytest.mark.usefixtures("prometheus_registry")
async def test_worker_request_serialization_failure_releases_admission(
    _mlserver_settings, sum_model_settings, inference_request
):
    settings = _mlserver_settings
    settings.parallel_workers = 1
    settings.parallel_inference_transport = "queue"
    settings.rest_worker_json = True
    server = MLServer(settings)
    startup = asyncio.create_task(server.start([sum_model_settings]))
    try:
        await wait_for_startup(server, startup)
        registry = server._model_registry
        model = await registry.get_model(sum_model_settings.name)
        assert isinstance(model, ParallelModel)
        dispatcher = model._dispatcher
        # Queue serialization happens after put() has returned. A confirmed
        # feeder rejection must settle the same request ID.
        bad = ModelRequestMessage(
            model_name=model.name,
            model_version=model.version,
            method_name="predict",
            method_args=[lambda: None],
        )
        with registry._admission.accept(model, model.name):
            with pytest.raises(WorkerError, match="<lambda>"):
                await asyncio.wait_for(dispatcher.dispatch_request(bad), 5)
        assert bad.id not in dispatcher._executions
        assert not registry._admission.has_pending
        response = await asyncio.wait_for(
            server._data_plane.infer(inference_request, model.name), 5
        )
        assert response.outputs
        await asyncio.wait_for(registry.unload(model.name), 5)
    finally:
        await server.stop()
        await asyncio.gather(startup, return_exceptions=True)


@pytest.mark.usefixtures("prometheus_registry")
@pytest.mark.parametrize("transport", ["queue", "zmq"])
async def test_worker_response_serialization_failure_settles_only_its_request(
    _mlserver_settings, sum_model_settings, inference_request, transport, tmp_path
):
    settings = _mlserver_settings
    settings.parallel_workers = 1
    settings.parallel_inference_transport = transport
    sum_model_settings.implementation = ControlledSumModel
    sum_model_settings.max_batch_size = 0
    sum_model_settings.max_batch_time = 0
    sum_model_settings.parameters.extra = {
        "unserializable_response": "bad-result",
        "runtime_predict_barrier": str(tmp_path),
    }
    server = MLServer(settings)
    startup = asyncio.create_task(server.start([sum_model_settings]))
    healthy = None
    try:
        await wait_for_startup(server, startup)
        registry = server._model_registry
        model = await registry.get_model(sum_model_settings.name)
        assert isinstance(model, ParallelModel)
        (worker,) = model._dispatcher._workers.values()
        payload = inference_request.model_copy(deep=True)
        payload.id = "healthy-request"
        payload.inputs[0].data.root[0] = BLOCKED_PREDICTION_VALUE
        healthy = asyncio.create_task(server._data_plane.infer(payload, model.name))
        async with asyncio.timeout(5):
            while not (tmp_path / "entered").exists():
                if healthy.done():
                    await healthy
                    pytest.fail("healthy request did not enter the worker barrier")
                await asyncio.sleep(0.01)
        invalid = inference_request.model_copy(update={"id": "bad-result"})
        with pytest.raises(WorkerError, match="Could not serialize response"):
            await asyncio.wait_for(server._data_plane.infer(invalid, model.name), 5)
        assert not healthy.done()
        assert len(model._dispatcher._executions) == 1
        (tmp_path / "release").touch()
        response = await asyncio.wait_for(healthy, 5)
        assert response.id == payload.id
        expected = await SumModel(sum_model_settings).predict(payload)
        assert response.outputs == expected.outputs
        assert tuple(model._dispatcher._workers.values()) == (worker,)
        assert worker.is_alive()
        assert not model._dispatcher._executions
        await asyncio.wait_for(registry.unload(model.name), 5)
    finally:
        (tmp_path / "release").touch()
        if healthy is not None:
            healthy.cancel()
            await asyncio.gather(healthy, return_exceptions=True)
        await server.stop()
        await asyncio.gather(startup, return_exceptions=True)
