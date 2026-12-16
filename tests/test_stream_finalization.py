"""Ordinary generator finalization retains real resources until retirement."""

import asyncio
import errno
import os
from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack, aclosing
from pathlib import Path
from typing import BinaryIO

import pytest
from grpc import aio
from httpx import ASGITransport, AsyncClient
from starlette.responses import StreamingResponse

from mlserver.grpc.converters import ModelInferRequestConverter
from mlserver.grpc.dataplane_pb2_grpc import GRPCInferenceServiceStub
from mlserver.handlers.custom import custom_handler
from mlserver.inference_lifetime import (
    _StreamLifetime,
    finish_inference,
    inference_cleanup,
)
from mlserver.server import MLServer
from mlserver.settings import ModelSettings, Settings
from mlserver.types import InferenceRequest
from .fixtures import SumModel
from .utils import wait_for_startup
from .utils import wait_for_event_or_task


@pytest.mark.usefixtures("prometheus_registry")
@pytest.mark.parametrize(
    "entrypoint", ["direct", "rest", "grpc", "custom-caller", "custom-disconnect"]
)
@pytest.mark.parametrize("ending", ["exhausted", "error"])
@pytest.mark.parametrize("replace", [False, True], ids=["unload", "replace"])
@pytest.mark.parametrize("protection", ["scope", "task"])
async def test_generator_finalization_retains_descriptor(
    _mlserver_settings: Settings,
    sum_model_settings: ModelSettings,
    inference_request: InferenceRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entrypoint: str,
    ending: str,
    replace: bool,
    protection: str,
) -> None:
    settings = _mlserver_settings
    settings.parallel_workers = 0
    settings.metrics_endpoint = None
    settings.gzip_enabled = False
    settings.model_operation_timeout = 5
    model_settings = sum_model_settings.model_copy(deep=True)
    model_settings.max_batch_size = model_settings.max_batch_time = 0
    other = model_settings.model_copy(deep=True)
    other.name = "unrelated"
    server = MLServer(settings)
    registry = server._model_registry
    unload_hooks = registry._on_model_unload
    assert isinstance(unload_hooks, list)
    plane = server._data_plane
    cleaning, released, cleaned, aborted, retired = (asyncio.Event() for _ in range(5))
    cancellation = asyncio.Event()
    cancel_stream = _StreamLifetime.cancel
    cancellation_targets = []
    resources: list[BinaryIO] = []
    error = ValueError("generation failed before natural finalization")
    startup = caller = mutation = None
    retirement_hook = None

    def cancel(lifetime: _StreamLifetime, driver: asyncio.Task) -> None:
        cancellation_targets.append((lifetime, driver))
        cancel_stream(lifetime, driver)
        cancellation.set()

    monkeypatch.setattr(_StreamLifetime, "cancel", cancel)

    async def finalize(resource: BinaryIO) -> None:
        cleaning.set()
        try:
            await released.wait()
            resource.close()
            cleaned.set()
        except asyncio.CancelledError:
            aborted.set()
            raise

    async def values():
        resource = (tmp_path / "response-resource").open("w+b")
        stack.callback(resource.close)
        resources.append(resource)
        try:
            yield (
                b"first"
                if entrypoint.startswith("custom")
                else await model.predict(inference_request)
            )
            if ending == "error":
                raise error
        finally:
            if protection == "scope":
                with inference_cleanup():
                    await finalize(resource)
            else:
                # The review's passing control: retain a separate finalizer
                # task when cleanup has no task-local scope to preserve.
                await finish_inference(finalize(resource))

    @custom_handler(rest_path="/my-custom-endpoint")
    async def response(model):
        return StreamingResponse(values())

    monkeypatch.setattr(SumModel, "my_payload", response)
    live = entrypoint in ("rest", "grpc", "custom-disconnect")
    async with AsyncExitStack() as stack:
        try:
            if live:
                startup = asyncio.create_task(server.start([model_settings, other]))
                await wait_for_startup(
                    server, startup, wait_for_grpc=entrypoint == "grpc"
                )
            else:
                await registry.load(model_settings)
                await registry.load(other)
            model = await registry.get_model(model_settings.name)
            monkeypatch.setattr(model, "predict_stream", lambda _: values())

            async def check_retirement(candidate):
                if candidate is model:
                    assert cleaned.is_set(), "model retired before its finalizer"
                    assert resources[0].closed
                    retired.set()
                return candidate

            unload_hooks.insert(0, check_retirement)
            retirement_hook = check_retirement

            async def payloads():
                yield inference_request

            if entrypoint == "direct":

                async def consume():
                    async for result in plane.infer_stream(payloads(), model.name):
                        assert result.outputs

                caller = asyncio.create_task(consume())
            elif entrypoint == "custom-caller":
                client = await stack.enter_async_context(
                    AsyncClient(
                        transport=ASGITransport(app=server._rest_server._app),
                        base_url="http://test",
                    )
                )
                caller = asyncio.create_task(client.post("/my-custom-endpoint"))
            elif entrypoint == "grpc":
                channel = await stack.enter_async_context(
                    aio.insecure_channel(f"{settings.host}:{settings.grpc_port}")
                )

                async def requests():
                    yield ModelInferRequestConverter.from_types(
                        inference_request, model.name
                    )

                call = GRPCInferenceServiceStub(channel).ModelStreamInfer(
                    requests(), timeout=10
                )
                assert (await call.read()).outputs
            else:
                client = await stack.enter_async_context(
                    AsyncClient(base_url=f"http://{settings.host}:{settings.http_port}")
                )
                path = (
                    "/my-custom-endpoint"
                    if entrypoint == "custom-disconnect"
                    else f"/v2/models/{model.name}/infer_stream"
                )
                result = await stack.enter_async_context(
                    client.stream(
                        "POST",
                        path,
                        json=(
                            inference_request.model_dump(mode="json")
                            if entrypoint == "rest"
                            else None
                        ),
                    )
                )
                assert result.status_code == 200
                body = result.aiter_bytes()
                assert isinstance(body, AsyncGenerator)
                await stack.enter_async_context(aclosing(body))
                assert await anext(body)

            if caller is not None:
                await wait_for_event_or_task(cleaning, caller)
            else:
                await asyncio.wait_for(cleaning.wait(), 5)
            descriptor = resources[0].fileno()
            os.fstat(descriptor)
            assert not cleaned.is_set() and not aborted.is_set()
            assert not cancellation.is_set(), "cancellation preceded cleanup entry"
            if caller is not None:
                caller.cancel()
            elif entrypoint == "grpc":
                assert call.cancel()
            else:
                await result.aclose()
            await asyncio.wait_for(cancellation.wait(), 5)

            # Exercise the real driver's cancellation hook repeatedly, rather
            # than only cancelling an HTTP client task that has already exited.
            for _ in range(2):
                for lifetime, driver in tuple(cancellation_targets):
                    cancel_stream(lifetime, driver)
                if caller is not None:
                    caller.cancel()
                await asyncio.sleep(0)
            assert not aborted.is_set()
            assert registry._admission.has_pending
            os.fstat(descriptor)

            mutation = asyncio.create_task(
                registry.load(model_settings.model_copy(deep=True))
                if replace
                else registry.unload(model.name)
            )
            async with asyncio.timeout(5):
                while not registry._admission.is_draining(model):
                    if mutation.done():
                        await mutation
                        pytest.fail("model changed before generator finalization")
                    await asyncio.sleep(0)
            done, _ = await asyncio.wait((mutation,), timeout=0.03)
            assert not done
            assert await registry.get_model(model.name) is model
            assert not retired.is_set()
            os.fstat(descriptor)
            assert (await plane.infer(inference_request, other.name)).outputs

            released.set()
            await asyncio.wait_for(mutation, 5)
            assert cleaned.is_set() and retired.is_set()
            assert not aborted.is_set()
            assert resources[0].closed
            with pytest.raises(OSError) as closed:
                os.fstat(descriptor)
            assert closed.value.errno == errno.EBADF
            if replace:
                assert await registry.get_model(model.name) is not model
            assert not registry._admission.has_pending
        finally:
            released.set()
            if caller is not None:
                caller.cancel()
            await asyncio.gather(
                *(task for task in (caller, mutation) if task is not None),
                return_exceptions=True,
            )
            await server.stop()
            if startup is not None:
                await asyncio.gather(startup, return_exceptions=True)
            # Preserve cleanup even on an injected production failure. The
            # successful-path assertions above must establish release first.
            for resource in resources:
                resource.close()
            if retirement_hook is not None:
                unload_hooks.remove(retirement_hook)
            for remaining in await registry.get_models():
                await registry.unload(remaining.name)
