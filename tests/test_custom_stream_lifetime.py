"""Custom async response cleanup follows the admitted model's lifetime."""

import asyncio

import pytest
from httpx import ASGITransport, AsyncClient, RemoteProtocolError
from starlette.responses import StreamingResponse

from mlserver.handlers.custom import custom_handler
from mlserver.errors import ModelDraining
from mlserver.inference_lifetime import inference_cleanup
from mlserver.rest.server import _custom_request
from mlserver.server import MLServer
from .fixtures import SumModel
from .utils import wait_for_startup
from .utils import wait_for_event_or_task


@pytest.mark.usefixtures("prometheus_registry")
@pytest.mark.parametrize("mode", ["caller", "disconnect", "shutdown"])
@pytest.mark.parametrize("replace", [False, True], ids=["unload", "replace"])
@pytest.mark.parametrize("sync_endpoint", [False, True], ids=["async", "sync"])
@pytest.mark.parametrize("natural", [False, True], ids=["cancelled", "exhausted"])
async def test_custom_async_stream_keeps_cleanup_owned(
    _mlserver_settings,
    sum_model_settings,
    inference_request,
    monkeypatch,
    mode,
    replace,
    sync_endpoint,
    natural,
):
    settings = _mlserver_settings
    settings.parallel_workers = 0
    settings.gzip_enabled = False
    settings.shutdown_drain_timeout = 0.05
    settings.model_operation_timeout = 5
    server = MLServer(settings)
    iterating, cleaning, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    cleaned, aborted = asyncio.Event(), asyncio.Event()
    cancellation = []

    async def chunks():
        try:
            yield b"first"
            iterating.set()
            # ASGI 2.4 reports disconnect on a subsequent send. Keep producing
            # cooperatively so live HTTP exercises that path as well.
            while not natural:
                await asyncio.sleep(0.01)
                yield b"more"
        finally:
            with inference_cleanup():
                cleaning.set()
                try:
                    await release.wait()
                    cleaned.set()
                except asyncio.CancelledError:
                    aborted.set()
                    raise

    def response(model):
        cancellation.append(_custom_request.get())
        return StreamingResponse(chunks(), headers={"x-model": model.name})

    if sync_endpoint:
        endpoint = response
    else:

        async def endpoint(model):
            return response(model)

    monkeypatch.setattr(
        SumModel,
        "my_payload",
        custom_handler(rest_path="/my-custom-endpoint")(endpoint),
    )
    other = sum_model_settings.model_copy(deep=True)
    other.name = "unrelated-model"
    startup = asyncio.create_task(server.start([sum_model_settings, other]))
    caller = shutdown = mutation = None
    try:
        await wait_for_startup(server, startup)
        registry = server._model_registry
        model = await registry.get_model(sum_model_settings.name)
        url = f"http://{settings.host}:{settings.http_port}"
        async with AsyncClient(base_url=url) as http:
            if mode == "caller":
                async with AsyncClient(
                    transport=ASGITransport(app=server._rest_server._app),
                    base_url="http://test",
                ) as direct:
                    caller = asyncio.create_task(direct.post("/my-custom-endpoint"))
                    await wait_for_event_or_task(iterating, caller)
                    caller.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await asyncio.wait_for(caller, 5)
            else:
                async with http.stream("POST", "/my-custom-endpoint") as result:
                    assert result.status_code == 200
                    assert result.headers["x-model"] == model.name
                    body = result.aiter_bytes()
                    assert (await anext(body)).startswith(b"first")
                    await asyncio.wait_for(iterating.wait(), 5)
                    if mode == "shutdown":
                        shutdown = asyncio.create_task(server.stop())
                        await asyncio.wait_for(cleaning.wait(), 5)
                        done, _ = await asyncio.wait((shutdown,), timeout=0.03)
                        assert not done, "shutdown abandoned iterator cleanup"
                        with pytest.raises(RemoteProtocolError):

                            async def remainder():
                                return [chunk async for chunk in body]

                            await asyncio.wait_for(remainder(), 5)
                # Leaving the response context exercises an actual disconnect.
            await asyncio.wait_for(cleaning.wait(), 5)
            assert not cleaned.is_set()
            assert not aborted.is_set()
            for _ in range(2):
                cancellation[0].cancel()
                await asyncio.sleep(0)
            assert not aborted.is_set()
            assert registry._admission.has_pending
            mutation = asyncio.create_task(
                registry.load(sum_model_settings.model_copy(deep=True))
                if replace
                else registry.unload(model.name)
            )
            if mode == "shutdown" and replace:
                # Closing rejects new preparation, but must still retain the
                # admitted stream and allow its eventual unload to drain it.
                with pytest.raises(ModelDraining):
                    await asyncio.wait_for(mutation, 5)
                assert await registry.get_model(model.name) is model
                assert not cleaned.is_set() and not aborted.is_set()
                assert registry._admission.has_pending
                mutation = asyncio.create_task(registry.unload(model.name))
            async with asyncio.timeout(5):
                while not registry._admission.is_draining(model):
                    if mutation.done():
                        await mutation
                        pytest.fail("model changed before custom-stream cleanup")
                    await asyncio.sleep(0)
            done, _ = await asyncio.wait((mutation,), timeout=0.03)
            assert not done
            if mode != "shutdown":
                unrelated = await http.post(
                    f"/v2/models/{other.name}/infer",
                    json=inference_request.model_dump(mode="json"),
                )
                assert unrelated.status_code == 200
                assert unrelated.json()["model_name"] == other.name
                assert (await http.get("/v2/health/live")).status_code == 200
            release.set()
            await asyncio.wait_for(mutation, 5)
            if shutdown is not None:
                await asyncio.wait_for(shutdown, 5)
            assert cleaned.is_set()
            assert not aborted.is_set()
            assert not registry._admission.has_pending
    finally:
        release.set()
        if caller is not None:
            caller.cancel()
        await asyncio.gather(
            *(task for task in (caller, mutation, shutdown) if task is not None),
            return_exceptions=True,
        )
        await server.stop()
        await asyncio.gather(startup, return_exceptions=True)
        async with asyncio.timeout(5):
            while server._rest_server._inference_handlers:
                await asyncio.sleep(0)
        for remaining in await server._model_registry.get_models():
            await server._model_registry.unload(remaining.name)


@pytest.mark.usefixtures("prometheus_registry")
@pytest.mark.parametrize("body", ["empty", "bytes", "chunked"])
async def test_custom_stream_disconnect_monitor_preserves_request_body(
    settings, sum_model_settings, monkeypatch, body
):
    from starlette.requests import Request

    settings.parallel_workers = 0
    server = MLServer(settings)

    @custom_handler(rest_path="/my-custom-endpoint")
    async def echo(model, request: Request):
        async def content():
            async for chunk in request.stream():
                yield chunk

        return StreamingResponse(content())

    monkeypatch.setattr(SumModel, "my_payload", echo)
    registry = server._model_registry
    model = await registry.load(sum_model_settings)

    async def app(scope, receive, send):
        scope = dict(scope, asgi={"version": "3.0", "spec_version": "2.4"})
        await server._rest_server._app(scope, receive, send)

    async def upload():
        yield b"first"
        await asyncio.sleep(0)
        yield b"second"

    data = (
        upload() if body == "chunked" else (b"" if body == "empty" else b"firstsecond")
    )
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await asyncio.wait_for(
                client.post("/my-custom-endpoint", content=data), 5
            )
        assert response.status_code == 200
        assert response.content == (b"" if body == "empty" else b"firstsecond")
        assert not registry._admission.has_pending
    finally:
        await registry.unload(model.name)


@pytest.mark.usefixtures("prometheus_registry")
@pytest.mark.parametrize("reason", ["caller", "receive-error"])
async def test_custom_stream_closes_suspended_iterator_before_model_change(
    settings, sum_model_settings, monkeypatch, reason
):
    settings.parallel_workers = 0
    settings.gzip_enabled = False
    settings.model_operation_timeout = 5
    server = MLServer(settings)
    sending, cleaning, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    cleaned, aborted = asyncio.Event(), asyncio.Event()
    cancellation = []
    error = ValueError("disconnect reader failed")

    async def chunks():
        try:
            yield b"first"
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            try:
                await release.wait()
                cleaned.set()
            except asyncio.CancelledError:
                aborted.set()
                raise

    @custom_handler(rest_path="/my-custom-endpoint")
    async def response(model):
        cancellation.append(_custom_request.get())
        return StreamingResponse(chunks())

    monkeypatch.setattr(SumModel, "my_payload", response)
    registry = server._model_registry
    model = await registry.load(sum_model_settings)

    async def app(scope, receive, send):
        if scope["path"] != "/my-custom-endpoint":
            await server._rest_server._app(scope, receive, send)
            return
        scope = dict(scope, asgi={"version": "3.0", "spec_version": "2.4"})

        async def read():
            if reason == "receive-error":
                await sending.wait()
                raise error
            return await receive()

        async def write(message):
            if message["type"] == "http.response.body" and message.get("body"):
                sending.set()
                await asyncio.Event().wait()
            await send(message)

        await server._rest_server._app(scope, read, write)

    mutation = None
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        caller = asyncio.create_task(client.post("/my-custom-endpoint"))
        try:
            await wait_for_event_or_task(sending, caller)
            if reason == "caller":
                caller.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(caller, 5)
            await asyncio.wait_for(cleaning.wait(), 5)
            for _ in range(2):
                cancellation[0].cancel()
                await asyncio.sleep(0)
            assert registry._admission.has_pending
            assert not aborted.is_set()
            mutation = asyncio.create_task(registry.unload(model.name))
            done, _ = await asyncio.wait((mutation,), timeout=0.03)
            assert not done
            assert (await client.get("/v2/health/live")).status_code == 200
            release.set()
            await asyncio.wait_for(mutation, 5)
            if reason == "receive-error":
                with pytest.raises(ValueError) as failure:
                    await asyncio.wait_for(caller, 5)
                assert failure.value is error
            assert cleaned.is_set()
            assert not aborted.is_set()
            assert not registry._admission.has_pending
        finally:
            release.set()
            caller.cancel()
            await asyncio.gather(
                *(task for task in (caller, mutation) if task is not None),
                return_exceptions=True,
            )
            if await registry.get_models():
                await registry.unload(model.name)
