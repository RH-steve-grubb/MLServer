"""Shared preparation contracts, including actual supported native loaders."""

import asyncio
import gc
import logging
import errno
import os
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from functools import partial
from threading import Event, Lock
import weakref
from unittest.mock import AsyncMock, Mock

import pytest
from grpc import aio, StatusCode
from httpx import AsyncClient

from mlserver import ModelSettings, Settings
from mlserver.context import model_load_context
from mlserver.errors import ModelDraining, ModelLoadError
from mlserver.inference_lifetime import InferenceAdmission
from mlserver.grpc.dataplane_pb2 import RepositoryModelLoadRequest
from mlserver.grpc.dataplane_pb2_grpc import GRPCInferenceServiceStub
from mlserver.preparation import PreparedModel, prepare_in_thread, prepare_model
from mlserver import preparation
from mlserver.registry import MultiModelRegistry
from mlserver.server import MLServer
from mlserver.settings import ModelParameters

from .utils import make_native_settings, wait_for_startup

pytestmark = pytest.mark.usefixtures("restore_start_method")


async def wait_entered(event: Event) -> None:
    async with asyncio.timeout(5):
        while not event.is_set():
            await asyncio.sleep(0.001)


# Shared helper ownership and capacity


def test_preparation_setting_default_and_environment(monkeypatch):
    monkeypatch.delenv("MLSERVER_MODEL_PREPARATION_THREAD", raising=False)
    assert not ModelParameters().preparation_thread
    monkeypatch.setenv("MLSERVER_MODEL_PREPARATION_THREAD", "true")
    assert ModelParameters().preparation_thread
    assert not ModelParameters(preparation_thread=False).preparation_thread
    with pytest.raises(ValueError):
        ModelParameters(preparation_thread="invalid")


async def test_complete_result_transfer_does_not_retain_native_value():
    class Native:
        pass

    result = PreparedModel(Native())
    reference = weakref.ref(result.value)
    native = result.take()
    assert result.value is None
    del native
    gc.collect()
    assert reference() is None
    result.discard()
    with pytest.raises(RuntimeError, match="already transferred"):
        result.take()


async def test_abandoned_failure_releases_native_locals_and_slot(caplog):
    entered, release = Event(), Event()
    references = []

    class Native:
        pass

    def fail():
        native = Native()
        references.append(weakref.ref(native))
        entered.set()
        assert release.wait(5)
        raise RuntimeError("late preparation failure")

    settings = ModelSettings(
        name="incoming",
        implementation="tests.fixtures.SumModel",
        parameters=ModelParameters(preparation_thread=True),
    )
    task = asyncio.create_task(prepare_model(fail, settings, lambda result: None))
    try:
        await wait_entered(entered)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
    gc.collect()
    assert references[0]() is None
    assert "late preparation failure" in caplog.text
    assert await prepare_model(lambda: 7, settings, lambda result: None) == 7


async def test_cancelled_job_keeps_slot_until_native_return():
    started, release = Event(), Event()

    def prepare():
        started.set()
        assert release.wait(5)
        return object()

    task = asyncio.create_task(prepare_in_thread(prepare))
    try:
        await wait_entered(started)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        with pytest.raises(ModelLoadError, match="capacity exhausted"):
            await prepare_in_thread(object)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
    assert await prepare_in_thread(lambda: "retry") == "retry"


async def test_executor_construction_failure_releases_slot(monkeypatch):
    def fail(**kwargs):
        raise RuntimeError("executor construction")

    with monkeypatch.context() as patch:
        patch.setattr("mlserver.preparation.ThreadPoolExecutor", fail)
        with pytest.raises(RuntimeError, match="executor construction"):
            await prepare_in_thread(object)
    assert await prepare_in_thread(partial(int, "7")) == 7


async def test_preparation_retains_operation_context():
    operation = ContextVar("preparation-operation", default="unset")
    token = operation.set("candidate-1")
    try:
        assert await prepare_in_thread(operation.get) == "candidate-1"
    finally:
        operation.reset(token)
    assert await prepare_in_thread(operation.get) == "unset"


async def test_abandoned_result_disposed_before_slot_reuse():
    started, release = Event(), Event()
    refs = []
    disposed = []

    class Native:
        pass

    def prepare():
        started.set()
        assert release.wait(5)
        native = Native()
        refs.append(weakref.ref(native))
        return {"session": native}

    def discard(result):
        result.clear()
        disposed.append(True)

    task = asyncio.create_task(prepare_in_thread(prepare, discard))
    try:
        await wait_entered(started)
        task.cancel()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
    gc.collect()
    assert disposed == [True]
    assert refs[0]() is None
    assert await prepare_in_thread(lambda: "retry") == "retry"


@pytest.fixture
def disposal_descriptors(monkeypatch):
    # A disposal failure intentionally poisons this process-local helper. Keep
    # that state private to the test and close every real descriptor afterward.
    monkeypatch.setattr(preparation, "_failed_disposals", [], raising=False)
    monkeypatch.setattr(preparation, "_slot", Lock())
    descriptors = set()
    try:
        yield descriptors
    finally:
        for descriptor in descriptors:
            try:
                os.close(descriptor)
            except OSError as error:
                assert error.errno == errno.EBADF


@pytest.mark.usefixtures("prometheus_registry")
@pytest.mark.parametrize("transition", ["cancel", "obsolete-sync", "obsolete-thread"])
@pytest.mark.parametrize("disposal_fails", [False, True])
async def test_disposal_retains_exact_result_and_primary_interruption(
    disposal_descriptors, monkeypatch, caplog, transition, disposal_fails
):
    discarded = []
    settings = ModelSettings(
        name="incoming",
        implementation="tests.fixtures.SumModel",
        parameters=ModelParameters(preparation_thread=transition != "obsolete-sync"),
    )

    async def exercise_disposal():
        # Nothing returned from this helper can keep the owner or result alive.
        class Native:
            def __init__(self):
                self.descriptor = os.open(os.devnull, os.O_RDONLY)
                disposal_descriptors.add(self.descriptor)

        admission = InferenceAdmission()
        entered, release = Event(), Event()
        references = []
        cleanup_error = RuntimeError("disposal failed before closing descriptor")

        def construct():
            result = Native()
            references.append(weakref.ref(result))
            entered.set()
            if transition == "cancel":
                assert release.wait(5)
            else:
                admission.close_loading()
            return result

        def discard(result):
            discarded.append(result.descriptor)
            if disposal_fails:
                raise cleanup_error
            os.close(result.descriptor)
            disposal_descriptors.remove(result.descriptor)

        with model_load_context(admission.load_guard(settings.name)):
            task = asyncio.create_task(prepare_model(construct, settings, discard))
        try:
            await wait_entered(entered)
            if transition == "cancel":
                task.cancel()
                await asyncio.sleep(0)
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done()
            release.set()
            async with asyncio.timeout(5):
                while not task.done():
                    await asyncio.sleep(0.001)
            primary = (
                asyncio.CancelledError if transition == "cancel" else ModelDraining
            )
            with pytest.raises(primary) as failure:
                await task
            assert len(discarded) == 1
            if disposal_fails:
                assert failure.value.cleanup_error is cleanup_error
                owner = failure.value.preparation_cleanup
                assert owner.result is references[0]()
                assert owner.discard is discard
                assert owner.error is cleanup_error
                assert owner.interruption is failure.value
                owner_reference = weakref.ref(owner)
                preparation._clear_preparation_frames(failure.value)
            else:
                owner_reference = None
            return owner_reference, references[0], discarded[0]
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)

    # Captured exc_info would be another strong ownership source. Suppress this
    # logger during the exercise, before any capture handler can retain it.
    with caplog.at_level(logging.CRITICAL, logger=preparation.logger.name):
        owner_reference, result_reference, descriptor = await exercise_disposal()
    # Let completed task callbacks release their references before collection.
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    gc.collect()
    if disposal_fails:
        assert owner_reference() is not None
        assert result_reference() is not None
        os.fstat(descriptor)
        next_preparation = Mock(return_value="new candidate")
        for _ in range(2):
            with pytest.raises(ModelLoadError, match="cleanup failed") as blocked:
                await prepare_in_thread(next_preparation)
            assert blocked.value.cleanup_error is owner_reference().error
            assert blocked.value.preparation_cleanup is owner_reference()
        with pytest.raises(ModelLoadError, match="cleanup failed"):
            await prepare_model(next_preparation, settings, lambda result: None)
        next_preparation.assert_not_called()
        server = MLServer(Settings(parallel_workers=0, metrics_endpoint=None))
        for component in (server._rest_server, server._grpc_server):
            monkeypatch.setattr(component, "stop", AsyncMock())
        for _ in range(2):
            with pytest.raises(ModelLoadError, match="cleanup failed") as stopped:
                await asyncio.wait_for(server.stop(), 5)
            assert stopped.value.cleanup_error is owner_reference().error
            assert stopped.value.preparation_cleanup is owner_reference()
            assert not server._shutdown_complete
        assert len(discarded) == 1
        os.fstat(descriptor)
    else:
        assert result_reference() is None
        with pytest.raises(OSError) as closed:
            os.fstat(descriptor)
        assert closed.value.errno == errno.EBADF
        assert not preparation._failed_disposals
        assert await prepare_in_thread(lambda: "retry") == "retry"


async def test_close_before_executor_entry_rejects_native_work(monkeypatch):
    started, release = Event(), Event()
    admission = InferenceAdmission()
    prepare = Mock(return_value="prepared")

    class DelayedExecutor(ThreadPoolExecutor):
        def submit(self, function, *args, **kwargs):
            def delayed():
                started.set()
                assert release.wait(5)
                return function(*args, **kwargs)

            return super().submit(delayed)

    monkeypatch.setattr("mlserver.preparation.ThreadPoolExecutor", DelayedExecutor)
    with model_load_context(admission.load_guard("incoming")):
        load = asyncio.create_task(prepare_in_thread(prepare))
    try:
        await wait_entered(started)
        admission.close_loading()
    finally:
        release.set()
    with pytest.raises(ModelDraining):
        await asyncio.wait_for(load, 5)
    prepare.assert_not_called()
    assert await prepare_in_thread(lambda: "retry") == "retry"


# Registry and server lifecycle


@pytest.mark.usefixtures("prometheus_registry")
@pytest.mark.parametrize("workers", [0, 1])
async def test_shutdown_rejects_loads_before_native_preparation(
    sum_model_settings, monkeypatch, workers
):
    server = MLServer(Settings(parallel_workers=workers, metrics_endpoint=None))
    draining, release = asyncio.Event(), asyncio.Event()
    initialiser = Mock(wraps=server._model_registry._model_initialiser)
    monkeypatch.setattr(server._model_registry, "_model_initialiser", initialiser)

    async def drain():
        draining.set()
        await release.wait()

    # Hold the real stop entry at its inference-drain boundary; no sockets or
    # children need starting to establish that load admission is already closed.
    monkeypatch.setattr(server._model_registry._admission, "shutdown", drain)
    monkeypatch.setattr(server, "_stop_resources", AsyncMock())
    stop = asyncio.create_task(server.stop())
    try:
        await asyncio.wait_for(draining.wait(), 5)
        with pytest.raises(ModelDraining) as failure:
            await server._model_registry.load(sum_model_settings)
        assert failure.value.status_code == 503
        initialiser.assert_not_called()
        assert not server._model_registry._models
        assert not server._model_registry._load_failures
    finally:
        release.set()
        await asyncio.wait_for(stop, 5)
        if server._inference_pool_registry:
            await server._inference_pool_registry.close()


async def test_shutdown_rejects_load_waiting_for_operation_lock(sum_model_settings):
    registry = MultiModelRegistry()
    lock = registry._get_operation_lock(sum_model_settings.name)
    await lock.acquire()
    load = asyncio.create_task(registry.load(sum_model_settings))
    try:
        await asyncio.sleep(0)
        assert not load.done()
        registry.stop_loading()
        lock.release()
        with pytest.raises(ModelDraining):
            await asyncio.wait_for(load, 5)
        assert not registry._models and not registry._load_tasks
    finally:
        if lock.locked():
            lock.release()
        await asyncio.gather(load, return_exceptions=True)
        if registry._models:
            await registry.unload(sum_model_settings.name)


async def test_close_owns_hook_and_invalidates_it_across_reactivation(
    sum_model_settings,
):
    entered_hook, interrupted, release = (
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )
    candidates = []

    async def hook(model):
        candidates.append(model)
        if len(candidates) == 1:
            entered_hook.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                interrupted.set()
                await release.wait()
        return model

    registry = MultiModelRegistry(on_model_load=[hook])
    load = asyncio.create_task(registry.load(sum_model_settings))
    cleanup = None
    try:
        await asyncio.wait_for(entered_hook.wait(), 5)
        registry.stop_loading()
        await asyncio.wait_for(interrupted.wait(), 5)
        cleanup = asyncio.create_task(registry.wait_for_load_cleanup())
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(asyncio.shield(cleanup), 0.02)
        assert not cleanup.done() and not load.done()
        # Reopening admission must not revalidate an old operation's guard.
        registry._admission.closed = False
        release.set()
        with pytest.raises(ModelDraining) as failure:
            await asyncio.wait_for(load, 5)
        assert getattr(failure.value, "_interrupted")
        await asyncio.wait_for(cleanup, 5)
        assert await registry.get_models() == []
        assert not registry._load_failures and not registry._load_tasks
        assert not candidates[0].ready
        retry = await registry.load(sum_model_settings)
        assert retry is candidates[1] and retry.ready
    finally:
        release.set()
        await asyncio.gather(
            load, *([cleanup] if cleanup else []), return_exceptions=True
        )
        if registry._models:
            await registry.unload(sum_model_settings.name)


@pytest.mark.usefixtures("prometheus_registry")
@pytest.mark.parametrize("workers", [0, 1])
@pytest.mark.parametrize("protocol", ["rest", "grpc"])
async def test_live_repository_load_rejected_while_shutdown_drains(
    _mlserver_settings, sum_model_settings, tmp_path, monkeypatch, workers, protocol
):
    _mlserver_settings.parallel_workers = workers
    _mlserver_settings.model_repository_root = str(tmp_path)
    _mlserver_settings.metrics_endpoint = None
    _mlserver_settings.load_models_at_startup = False
    sum_model_settings.max_batch_size = sum_model_settings.max_batch_time = 0
    server = MLServer(_mlserver_settings)
    incoming = sum_model_settings.model_copy(
        deep=True, update={"name": "shutdown-incoming"}
    )
    directory = tmp_path / incoming.name
    directory.mkdir()
    (directory / "model-settings.json").write_text(
        incoming.model_dump_json(by_alias=True)
    )
    startup = asyncio.create_task(server.start([sum_model_settings]))
    stop = None
    try:
        await wait_for_startup(server, startup, wait_for_grpc=True)
        registry = server._model_registry
        model = await registry.get_model(sum_model_settings.name)
        with registry._admission.accept(model, model.name):
            stop = asyncio.create_task(server.stop())
            async with asyncio.timeout(5):
                while not registry._admission.closed:
                    await asyncio.sleep(0)
            # The request owner keeps transports alive at the drain boundary.
            # Neither protocol may start construction of another model now.
            initialiser = Mock(wraps=registry._model_initialiser)
            monkeypatch.setattr(registry, "_model_initialiser", initialiser)
            if protocol == "rest":
                async with AsyncClient(trust_env=False, timeout=5) as client:
                    response = await client.post(
                        f"http://127.0.0.1:{_mlserver_settings.http_port}"
                        f"/v2/repository/models/{incoming.name}/load",
                        json={},
                    )
                    assert response.status_code == 503
            else:
                async with aio.insecure_channel(
                    f"127.0.0.1:{_mlserver_settings.grpc_port}"
                ) as channel:
                    with pytest.raises(aio.AioRpcError) as failure:
                        await GRPCInferenceServiceStub(channel).RepositoryModelLoad(
                            RepositoryModelLoadRequest(model_name=incoming.name),
                            timeout=5,
                        )
                    assert failure.value.code() == StatusCode.UNAVAILABLE
            initialiser.assert_not_called()
            assert incoming.name not in registry._models
            assert not registry.has_load_failure(incoming)
        await asyncio.wait_for(stop, 15)
        await asyncio.wait_for(startup, 15)
    finally:
        try:
            await server.stop()
        finally:
            await asyncio.wait_for(
                asyncio.gather(
                    *([stop] if stop else []), startup, return_exceptions=True
                ),
                20,
            )


# Native integrations across all four runtimes


async def test_native_timeout_retry_owns_exact_candidate(
    native_settings, native_request, monkeypatch
):
    implementation = native_settings.implementation
    prepare = implementation._prepare
    entered, release = Event(), Event()
    candidates, allocations = [], []

    def blocked(self, uri):
        candidates.append(self)
        result = prepare(self, uri)
        value = result.value if isinstance(result, PreparedModel) else result.session
        allocations.append(weakref.ref(value))
        if len(candidates) == 1:
            entered.set()
            assert release.wait(5)
        return result

    monkeypatch.setattr(implementation, "_prepare", blocked)
    registry = MultiModelRegistry(model_operation_timeout=0.1)
    first = asyncio.create_task(registry.load(native_settings))
    retry = None
    try:
        await wait_entered(entered)
        with pytest.raises(TimeoutError):
            await first
        assert await registry.get_models() == []
        registry._model_operation_timeout = 5
        for single in registry._models.values():
            single._model_operation_timeout = 5
        retry = asyncio.create_task(registry.load(native_settings))
        await asyncio.sleep(0.01)
        assert len(candidates) == 1 and not retry.done()
        release.set()
        loaded = await asyncio.wait_for(retry, 5)
        assert loaded is candidates[1]
        gc.collect()
        assert allocations[0]() is None
        assert (await loaded.predict(native_request)).outputs[0].data.root == [2.0]
        assert await registry.get_model(loaded.name) is loaded
    finally:
        release.set()
        try:
            await asyncio.gather(
                first, *([retry] if retry else []), return_exceptions=True
            )
        finally:
            if registry._models:
                await registry.unload(native_settings.name)


@pytest.mark.usefixtures("prometheus_registry")
async def test_native_shutdown_retains_work_and_reports_timeout(
    native_settings, monkeypatch
):
    prepare = native_settings.implementation._prepare
    entered, release = Event(), Event()

    def blocked(self, uri):
        result = prepare(self, uri)
        entered.set()
        assert release.wait(5)
        return result

    monkeypatch.setattr(native_settings.implementation, "_prepare", blocked)
    server = MLServer(
        Settings(
            parallel_workers=0,
            model_operation_timeout=0.05,
            shutdown_cleanup_timeout=0.05,
        )
    )
    for component in (server._rest_server, server._grpc_server, server._metrics_server):
        if component:
            monkeypatch.setattr(component, "stop", AsyncMock())
    load = asyncio.create_task(server._model_registry.load(native_settings))
    server._startup_model_tasks.append(load)
    try:
        await wait_entered(entered)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(server.stop(), 2)
        assert not server._shutdown_complete
        assert server._model_registry._models
    finally:
        release.set()
        try:
            await asyncio.gather(load, return_exceptions=True)
        finally:
            try:
                await asyncio.wait_for(server.stop(), 5)
            finally:
                if server._model_registry._models:
                    await server._model_registry.unload(native_settings.name)


@pytest.mark.parametrize(
    "pair",
    [
        ("sklearn", "xgboost"),
        ("xgboost", "lightgbm"),
        ("lightgbm", "onnx"),
        ("onnx", "sklearn"),
    ],
)
async def test_native_runtimes_share_one_preparation_slot(tmp_path, monkeypatch, pair):
    first_settings = make_native_settings(pair[0], tmp_path / "first")
    second_settings = make_native_settings(pair[1], tmp_path / "second", 3)
    entered, release = Event(), Event()
    first = first_settings.implementation(first_settings)
    second = second_settings.implementation(second_settings)
    prepare = first._prepare

    def blocked(uri):
        result = prepare(uri)
        entered.set()
        assert release.wait(5)
        return result

    monkeypatch.setattr(first, "_prepare", blocked)
    load = asyncio.create_task(first.load())
    try:
        try:
            await wait_entered(entered)
            with pytest.raises(ModelLoadError, match="capacity exhausted"):
                await second.load()
            assert not hasattr(second, "_model")
        finally:
            release.set()
            try:
                await asyncio.wait_for(load, 5)
            finally:
                await first.unload()
        assert await second.load()
    finally:
        await second.unload()


async def test_preparation_and_cleanup_failures_remain_distinct(
    native_settings, monkeypatch
):
    native_settings.parameters.preparation_thread = True
    implementation = native_settings.implementation
    registry = MultiModelRegistry()

    def fail(self, uri):
        raise RuntimeError("preparation failed")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(implementation, "_prepare", fail)
            patch.setattr(
                implementation,
                "unload",
                AsyncMock(side_effect=RuntimeError("cleanup failed")),
            )
            with pytest.raises(
                ModelLoadError, match="load and cleanup failed"
            ) as failure:
                await registry.load(native_settings)
            assert "preparation failed" in str(failure.value.__cause__)
            assert "cleanup failed" in str(failure.value.cleanup_error)
            assert await registry.get_models() == []
            with pytest.raises(RuntimeError, match="cleanup failed"):
                await registry.wait_for_load_cleanup()
    finally:
        # Restore unload before retrying cleanup, including after a failed assertion.
        if registry._models:
            await registry.unload(native_settings.name)


async def test_close_before_scheduled_preparation_starts(native_settings, monkeypatch):
    implementation = native_settings.implementation
    registry = MultiModelRegistry()
    create = asyncio.create_task
    prepare = Mock(wraps=implementation._prepare)
    monkeypatch.setattr(implementation, "_prepare", prepare)

    def schedule(coro, *args, **kwargs):
        task = create(coro, *args, **kwargs)
        if coro.cr_code.co_name == "prepare":
            registry.stop_loading()
        return task

    monkeypatch.setattr(asyncio, "create_task", schedule)
    try:
        with pytest.raises(ModelDraining):
            await registry.load(native_settings)
        prepare.assert_not_called()
        assert not registry._load_failures
        assert await registry.get_models() == []
    finally:
        if registry._models:
            await registry.unload(native_settings.name)


@pytest.mark.parametrize("threaded", [False, True])
async def test_close_during_uri_resolution_never_starts_native_work(
    native_settings, monkeypatch, threaded
):
    native_settings.parameters.preparation_thread = threaded
    implementation = native_settings.implementation
    registry = MultiModelRegistry()
    resolving, release = asyncio.Event(), asyncio.Event()
    prepare = Mock(wraps=implementation._prepare)

    async def resolve(*args, **kwargs):
        resolving.set()
        await release.wait()
        return native_settings.parameters.uri

    monkeypatch.setattr(f"{implementation.__module__}.get_model_uri", resolve)
    monkeypatch.setattr(implementation, "_prepare", prepare)
    load = asyncio.create_task(registry.load(native_settings))
    try:
        try:
            await asyncio.wait_for(resolving.wait(), 5)
            registry.stop_loading()
            # Exercise the generation check as well as the currently closed gate.
            registry._admission.closed = False
        finally:
            release.set()
        await asyncio.gather(load, return_exceptions=True)
        await asyncio.wait_for(registry.wait_for_load_cleanup(), 5)
        prepare.assert_not_called()
        assert await registry.get_models() == []
        assert not registry._load_failures and not registry._load_tasks
    finally:
        release.set()
        try:
            await asyncio.gather(load, return_exceptions=True)
        finally:
            if registry._models:
                await registry.unload(native_settings.name)
