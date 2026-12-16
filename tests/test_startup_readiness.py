"""Live W3 tests wait for listeners as well as model startup."""

import asyncio
from unittest.mock import Mock

import pytest
from grpc import aio
from httpx import AsyncClient

from mlserver.grpc.converters import ModelInferRequestConverter
from mlserver.grpc.dataplane_pb2_grpc import GRPCInferenceServiceStub
from mlserver.server import MLServer
from .utils import wait_for_startup
from .utils import wait_for_event_or_task


@pytest.mark.usefixtures("prometheus_registry")
@pytest.mark.parametrize("transport", ["rest", "grpc"])
async def test_startup_waits_for_the_required_listener(
    _mlserver_settings, sum_model_settings, inference_request, monkeypatch, transport
):
    settings = _mlserver_settings
    settings.parallel_workers = 0
    settings.metrics_endpoint = None
    sum_model_settings.max_batch_size = sum_model_settings.max_batch_time = 0
    server = MLServer(settings)
    held, release, probed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    target = server._rest_server if transport == "rest" else server._grpc_server
    start_transport = target.start

    async def delayed_start():
        held.set()
        await release.wait()
        await start_transport()

    monkeypatch.setattr(target, "start", delayed_start)
    get = AsyncClient.get

    async def observe_probe(client, *args, **kwargs):
        try:
            return await get(client, *args, **kwargs)
        finally:
            probed.set()

    monkeypatch.setattr(AsyncClient, "get", observe_probe)
    startup = asyncio.create_task(server.start([sum_model_settings]))
    readiness = None
    try:
        await wait_for_event_or_task(held, startup)
        async with asyncio.timeout(5):
            while not server._data_plane.is_startup_complete:
                if startup.done():
                    await startup
                    pytest.fail("Server exited during startup")
                await asyncio.sleep(0.01)
        readiness = asyncio.create_task(
            wait_for_startup(server, startup, wait_for_grpc=transport == "grpc")
        )
        await wait_for_event_or_task(probed, readiness)
        done, _ = await asyncio.wait((readiness,), timeout=0.03)
        assert not done, "model startup did not establish listener readiness"
        assert not release.is_set()
        release.set()
        await asyncio.wait_for(readiness, 5)

        model = await server._model_registry.get_model(sum_model_settings.name)
        predict = model.predict
        calls = 0

        async def counted_predict(payload):
            nonlocal calls
            calls += 1
            return await predict(payload)

        monkeypatch.setattr(model, "predict", counted_predict)
        if transport == "grpc":
            async with aio.insecure_channel(
                f"{settings.host}:{settings.grpc_port}"
            ) as channel:
                result = await GRPCInferenceServiceStub(channel).ModelInfer(
                    ModelInferRequestConverter.from_types(
                        inference_request, model.name
                    ),
                    timeout=5,
                )
            assert result.model_name == model.name
        else:
            async with AsyncClient(
                base_url=f"http://{settings.host}:{settings.http_port}", trust_env=False
            ) as client:
                response = await client.post(
                    f"/v2/models/{model.name}/infer",
                    json=inference_request.model_dump(mode="json"),
                )
            assert response.status_code == 200
            assert response.json()["model_name"] == model.name
        assert calls == 1, "the inference under test must not be retried"
    finally:
        still_held = not release.is_set()
        release.set()
        if readiness is not None:
            readiness.cancel()
            await asyncio.gather(readiness, return_exceptions=True)
        try:
            if still_held:
                # A failed assertion can precede bind. Let the released listener
                # initialize before stopping it, without using the helper under test.
                async with asyncio.timeout(5):
                    if transport == "rest":
                        while not (
                            getattr(target, "_server", None) and target._server.started
                        ):
                            if startup.done():
                                await startup
                                break
                            await asyncio.sleep(0.01)
                    else:
                        async with aio.insecure_channel(
                            f"{settings.host}:{settings.grpc_port}"
                        ) as channel:
                            await channel.channel_ready()
        finally:
            await server.stop()
            await asyncio.gather(startup, return_exceptions=True)


@pytest.mark.parametrize("outcome", ["exit", "failure", "cancel", "timeout"])
async def test_startup_readiness_failure_closes_the_probe(
    settings, monkeypatch, outcome
):
    server = Mock()
    server._settings = settings
    server._data_plane.is_startup_complete = True
    entered, finish, probe_closed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    error = RuntimeError("startup failed before listener readiness")

    async def blocked_probe(*args, **kwargs):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            probe_closed.set()

    monkeypatch.setattr(AsyncClient, "get", blocked_probe)

    async def start():
        await finish.wait()
        if outcome == "failure":
            raise error

    startup = asyncio.create_task(start())
    readiness = asyncio.create_task(
        wait_for_startup(server, startup, timeout=0.1 if outcome == "timeout" else 5)
    )
    try:
        await wait_for_event_or_task(entered, readiness)
        if outcome == "cancel":
            startup.cancel()
        elif outcome != "timeout":
            finish.set()
        expected = {
            "exit": pytest.fail.Exception,
            "failure": RuntimeError,
            "cancel": asyncio.CancelledError,
            "timeout": TimeoutError,
        }[outcome]
        with pytest.raises(expected) as raised:
            await asyncio.wait_for(readiness, 1)
        if outcome == "failure":
            assert raised.value is error
        if outcome == "timeout":
            assert not startup.done(), "the helper does not own the startup task"
        assert probe_closed.is_set(), "the failed readiness probe was left running"
    finally:
        readiness.cancel()
        startup.cancel()
        await asyncio.gather(readiness, startup, return_exceptions=True)
