import asyncio

import pytest

from mlserver import MLServer
from mlserver.settings import Settings


async def test_server_start_is_single_flight(mocker, prometheus_registry):
    server = MLServer(Settings())
    transports_started = asyncio.Event()
    transports_released = asyncio.Event()
    started_count = 0
    transport_count = 2 + int(server._metrics_server is not None)

    async def transport():
        nonlocal started_count
        started_count += 1
        if started_count == transport_count:
            transports_started.set()
        await transports_released.wait()

    async def stop_transport(*args, **kwargs):
        transports_released.set()

    for transport_server in (
        server._rest_server,
        server._grpc_server,
        server._metrics_server,
    ):
        if transport_server is not None:
            mocker.patch.object(transport_server, "start", new=transport)
            mocker.patch.object(transport_server, "stop", new=stop_transport)

    startup_task = asyncio.create_task(server.start())
    await transports_started.wait()

    assert len(server._server_tasks) == transport_count
    assert not server._startup_model_tasks
    assert server._stop_task is None
    assert server._live

    await server.start()
    assert len(server._server_tasks) == transport_count
    assert not startup_task.done()

    await server.stop()
    await startup_task

    assert not server._server_tasks
    assert not server._startup_model_tasks
    assert server._stop_task is None
    assert not server._live


async def test_start_returns_while_shutdown_is_in_progress(mocker, prometheus_registry):
    server = MLServer(Settings())
    original_stop_resources = server._stop_resources
    cleanup_started = asyncio.Event()
    release_cleanup = asyncio.Event()

    async def stop_resources(_sig=None):
        cleanup_started.set()
        await release_cleanup.wait()

    mocker.patch.object(server, "_stop_resources", new=stop_resources)

    try:
        stop_task = asyncio.create_task(server.stop())
        await cleanup_started.wait()

        await server.start()
        assert not server._live
    finally:
        release_cleanup.set()
        await stop_task
        server._stop_resources = original_stop_resources
        await server.stop()


async def test_stop_cancels_server_tasks_when_resource_cleanup_fails(
    mocker, prometheus_registry
):
    server = MLServer(Settings())
    original_stop_resources = server._stop_resources
    task_started = asyncio.Event()

    async def server_task_body():
        task_started.set()
        await asyncio.Future()

    server_task = asyncio.create_task(server_task_body())
    server._server_tasks.append(server_task)
    await task_started.wait()

    async def failing_stop_resources(_sig=None):
        raise RuntimeError("resource cleanup failed")

    mocker.patch.object(server, "_stop_resources", new=failing_stop_resources)

    try:
        with pytest.raises(RuntimeError, match="resource cleanup failed") as failure:
            await server.stop()

        assert server_task.cancelled()
        assert server._stop_task is None
        assert server._stop_result.exception() is failure.value
    finally:
        server._stop_resources = original_stop_resources
        await server.stop()


async def test_stop_cancels_startup_model_tasks(mocker, prometheus_registry):
    server = MLServer(Settings())
    original_stop_resources = server._stop_resources
    task_started = asyncio.Event()

    async def model_task_body():
        task_started.set()
        await asyncio.Future()

    model_task = asyncio.create_task(model_task_body())
    server._startup_model_tasks.append(model_task)
    await task_started.wait()
    mocker.patch.object(server, "_stop_resources", new=mocker.AsyncMock())

    try:
        await server.stop()

        assert model_task.cancelled()
        assert server._stop_task is None
    finally:
        server._stop_resources = original_stop_resources
        await server.stop()


async def test_start_validation_failure_resets_live(mocker, prometheus_registry):
    server = MLServer(Settings())
    mocker.patch(
        "mlserver.server.log_runtime_security_mode",
        side_effect=RuntimeError("invalid trusted runtimes"),
    )

    try:
        with pytest.raises(RuntimeError, match="invalid trusted runtimes allowlist"):
            await server.start()

        assert not server._live
        assert server._stop_task is None
    finally:
        await server.stop()


async def test_server_propagates_model_operation_timeout(prometheus_registry):
    model_operation_timeout = 37
    server = MLServer(Settings(model_operation_timeout=model_operation_timeout))

    try:
        assert (
            server._model_registry._model_operation_timeout == model_operation_timeout
        )
        assert (
            server._model_repository_handlers._model_operation_timeout
            == model_operation_timeout
        )
    finally:
        await server.stop()


async def test_repeated_stop_does_not_start_duplicate_cleanup(
    mocker, prometheus_registry
):
    server = MLServer(Settings())
    original_stop_resources = server._stop_resources
    cleanup_started = asyncio.Event()
    release_cleanup = asyncio.Event()
    cleanup_calls = 0

    async def stop_resources(_sig=None):
        nonlocal cleanup_calls
        cleanup_calls += 1
        cleanup_started.set()
        await release_cleanup.wait()

    mocker.patch.object(server, "_stop_resources", new=stop_resources)

    try:
        first_stop = asyncio.create_task(server.stop())
        await cleanup_started.wait()
        await server.stop()

        assert cleanup_calls == 1
    finally:
        release_cleanup.set()
        await first_stop
        try:
            await server.stop()
            assert cleanup_calls == 1
        finally:
            server._stop_resources = original_stop_resources


async def test_completed_shutdown_does_not_repeat_expired_drain(
    mocker, prometheus_registry
):
    server = MLServer(Settings(shutdown_drain_timeout=0.01))
    admission = server._model_registry._admission

    async def blocked_drain():
        await asyncio.Event().wait()

    drain = mocker.patch.object(admission, "shutdown", side_effect=blocked_drain)
    close = mocker.patch.object(server, "_stop_resources")
    await asyncio.wait_for(server.stop(), 5)
    await asyncio.wait_for(server.stop(), 5)
    drain.assert_awaited_once()
    close.assert_awaited_once()


@pytest.mark.parametrize("cancel_start", [False, True])
@pytest.mark.parametrize(
    "load_result", ["success", "failure", "interrupted", "cancelled"]
)
@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_start_joins_signal_shutdown_after_startup_settles(
    mocker,
    prometheus_registry,
    sum_model_settings,
    cancel_start,
    load_result,
    cleanup_fails,
):
    from mlserver.utils import defer_cancellation
    from mlserver.errors import ModelDraining

    server = MLServer(Settings(parallel_workers=0))
    loading, finish_load = asyncio.Event(), asyncio.Event()
    transports_done, closing, release = (
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )
    cleaned = asyncio.Event()
    error = ValueError("startup preparation failed")
    cleanup_error = RuntimeError("pool close failed")

    @defer_cancellation(timeout=5)
    async def load(_):
        loading.set()
        await finish_load.wait()
        if load_result == "failure":
            raise error
        if load_result == "cancelled":
            raise asyncio.CancelledError()
        if load_result == "interrupted":
            interrupted = ModelDraining(sum_model_settings.name)
            setattr(interrupted, "_interrupted", True)
            raise interrupted

    async def transport():
        await transports_done.wait()

    async def cleanup(_sig=None):
        transports_done.set()
        await asyncio.gather(*server._startup_model_tasks, return_exceptions=True)
        closing.set()
        await release.wait()
        cleaned.set()
        if cleanup_fails:
            raise cleanup_error

    mocker.patch.object(server._model_registry, "load", new=load)
    mocker.patch.object(server, "_stop_resources", new=cleanup)
    for component in (server._rest_server, server._grpc_server, server._metrics_server):
        if component is not None:
            mocker.patch.object(component, "start", new=transport)
    start = asyncio.create_task(server.start([sum_model_settings]))
    stop = None
    try:
        await asyncio.wait_for(loading.wait(), 5)
        stop = asyncio.create_task(server.stop())
        await asyncio.wait_for(transports_done.wait(), 5)
        finish_load.set()
        await asyncio.wait_for(closing.wait(), 5)
        if cancel_start:
            start.cancel()
            await asyncio.sleep(0)
            start.cancel()
        done, _ = await asyncio.wait((start,), timeout=0.03)
        assert not done
        assert not stop.done()
        assert not cleaned.is_set()
        release.set()
        if load_result == "failure":
            with pytest.raises(ValueError) as failure:
                await asyncio.wait_for(start, 5)
            assert failure.value is error
        elif cancel_start:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(start, 5)
        elif cleanup_fails:
            with pytest.raises(RuntimeError) as failure:
                await asyncio.wait_for(start, 5)
            assert failure.value is cleanup_error
        else:
            await asyncio.wait_for(start, 5)
        if cleanup_fails:
            with pytest.raises(RuntimeError) as failure:
                await asyncio.wait_for(stop, 5)
            assert failure.value is cleanup_error
            assert server._stop_result.exception() is cleanup_error
            assert not server._shutdown_complete
        else:
            await asyncio.wait_for(stop, 5)
        assert cleaned.is_set()
    finally:
        finish_load.set()
        transports_done.set()
        release.set()
        await asyncio.gather(
            *(task for task in (start, stop) if task is not None),
            return_exceptions=True,
        )


def _stub_load_shutdown_transports(server, monkeypatch):
    done = asyncio.Event()

    async def transport():
        await done.wait()

    async def stop_transport(_sig=None):
        done.set()

    for component in (server._rest_server, server._grpc_server):
        monkeypatch.setattr(component, "start", transport)
        monkeypatch.setattr(component, "stop", stop_transport)
    return done


@pytest.mark.parametrize("mode", ["startup", "dynamic", "reload"])
async def test_stop_rejects_active_load_without_changing_state(
    monkeypatch, prometheus_registry, sum_model_settings, mode
):
    server = MLServer(Settings(parallel_workers=0, metrics_endpoint=None))
    transports_done = _stub_load_shutdown_transports(server, monkeypatch)
    admission = server._model_registry._admission
    rejected = []

    def state():
        return (
            server._live,
            server._shutdown_complete,
            server._stop_task,
            server._stop_result,
            server._shutdown_deadline,
            admission.closed,
            admission._load_generation,
        )

    async def hook(model):
        assert asyncio.current_task() in server._model_registry._load_tasks
        before = state()
        for _ in range(2):
            try:
                await server.stop()
            except RuntimeError as error:
                assert "active model load" in str(error)
                rejected.append(error)
            else:
                raise RuntimeError("reentrant shutdown was not rejected")
            assert state() == before
            assert asyncio.current_task().cancelling() == 0
        return model

    start = None
    try:
        if mode == "reload":
            await server._model_registry.load(sum_model_settings)
        server._model_registry._on_model_load.insert(0, hook)
        start = asyncio.create_task(
            server.start([sum_model_settings] if mode == "startup" else [])
        )
        if mode != "startup":
            async with asyncio.timeout(5):
                while not server._data_plane.is_startup_complete:
                    await asyncio.sleep(0)
            await server._model_registry.load(sum_model_settings)
        async with asyncio.timeout(5):
            while not server._data_plane.is_startup_complete:
                await asyncio.sleep(0)
        assert len(rejected) == 2
        model = await server._model_registry.get_model(sum_model_settings.name)
        assert model.ready and server._live and not admission.closed
        await asyncio.wait_for(server.stop(), 5)
        await asyncio.wait_for(server.stop(), 5)
        await asyncio.wait_for(start, 5)
        assert server._shutdown_complete
    finally:
        transports_done.set()
        await server.stop()
        if start is not None:
            await asyncio.gather(start, return_exceptions=True)
        for model in await server._model_registry.get_models():
            await server._model_registry.unload(model.name)


@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_reentrant_stop_rejection_keeps_cleanup_failure_visible(
    monkeypatch, prometheus_registry, sum_model_settings, cleanup_fails
):
    from unittest.mock import AsyncMock

    from mlserver.errors import ModelLoadError
    from tests.fixtures import SumModel

    server = MLServer(Settings(parallel_workers=0, metrics_endpoint=None))
    transports_done = _stub_load_shutdown_transports(server, monkeypatch)
    candidate = SumModel(sum_model_settings)
    cleanup_error = RuntimeError("candidate cleanup failed")

    async def hook(model):
        await server.stop()
        return model

    async def unload():
        if cleanup_fails:
            raise cleanup_error
        return True

    monkeypatch.setattr(candidate, "unload", unload)
    server._model_registry._model_initialiser = lambda _: candidate
    server._model_registry._on_model_load.insert(0, hook)
    start = asyncio.create_task(server.start())
    try:
        async with asyncio.timeout(5):
            while not server._data_plane.is_startup_complete:
                await asyncio.sleep(0)
        if cleanup_fails:
            with pytest.raises(ModelLoadError) as failed:
                await server._model_registry.load(sum_model_settings)
            assert isinstance(failed.value.__cause__, RuntimeError)
            assert "active model load" in str(failed.value.__cause__)
            assert failed.value.cleanup_error is cleanup_error
        else:
            with pytest.raises(RuntimeError, match="active model load"):
                await server._model_registry.load(sum_model_settings)
        assert server._live and not server._shutdown_complete
        assert not server._model_registry._admission.closed
        assert (
            server._stop_task
            is server._stop_result
            is server._shutdown_deadline
            is None
        )
        for _ in range(2):
            if cleanup_fails:
                with pytest.raises(RuntimeError) as failed:
                    await asyncio.wait_for(server.stop(), 5)
                assert failed.value is cleanup_error
                assert not server._shutdown_complete
            else:
                await asyncio.wait_for(server.stop(), 5)
                assert server._shutdown_complete
    finally:
        transports_done.set()
        monkeypatch.setattr(candidate, "unload", AsyncMock(return_value=True))
        if candidate.name in server._model_registry._models:
            await server._model_registry.unload(candidate.name)
        await server.stop()
        await asyncio.gather(start, return_exceptions=True)


@pytest.mark.parametrize("startup", [False, True], ids=["dynamic", "startup"])
@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_load_hook_can_schedule_shutdown_without_awaiting_it(
    monkeypatch, prometheus_registry, sum_model_settings, startup, cleanup_fails
):
    from unittest.mock import AsyncMock

    from tests.fixtures import SumModel

    server = MLServer(Settings(parallel_workers=0, metrics_endpoint=None))
    transports_done = _stub_load_shutdown_transports(server, monkeypatch)
    candidate = SumModel(sum_model_settings)
    cleaning, release = asyncio.Event(), asyncio.Event()
    cleanup_error = RuntimeError("candidate cleanup failed")
    stops, loads, transports = [], [], []

    async def hook(model):
        transports.extend(server._server_tasks)
        stops.append(asyncio.create_task(server.stop()))
        return model

    async def unload():
        cleaning.set()
        await release.wait()
        if cleanup_fails:
            raise cleanup_error
        return True

    monkeypatch.setattr(candidate, "unload", unload)
    server._model_registry._model_initialiser = lambda _: candidate
    server._model_registry._on_model_load.insert(0, hook)
    start = asyncio.create_task(server.start([sum_model_settings] if startup else []))
    try:
        if not startup:
            async with asyncio.timeout(5):
                while not server._data_plane.is_startup_complete:
                    await asyncio.sleep(0)
            loads.append(
                asyncio.create_task(server._model_registry.load(sum_model_settings))
            )
        await asyncio.wait_for(cleaning.wait(), 5)
        assert not stops[0].done() and not server._shutdown_complete
        owner = server._model_registry._models[candidate.name]._cleanup_tasks[candidate]
        assert not owner.done() and not candidate.ready
        release.set()
        if cleanup_fails:
            with pytest.raises(RuntimeError) as failed:
                await asyncio.wait_for(asyncio.shield(stops[0]), 5)
            assert failed.value is cleanup_error
            assert not server._shutdown_complete
        else:
            await asyncio.wait_for(asyncio.shield(stops[0]), 5)
            assert server._shutdown_complete
        await asyncio.gather(start, *loads, return_exceptions=True)
        assert await server._model_registry.get_models() == []
    finally:
        release.set()
        transports_done.set()
        transports.extend(server._server_tasks)
        if not stops:
            stops.append(asyncio.create_task(server.stop()))
        await asyncio.gather(start, *loads, *stops, *transports, return_exceptions=True)
        monkeypatch.setattr(candidate, "unload", AsyncMock(return_value=True))
        if candidate.name in server._model_registry._models:
            await server._model_registry.unload(candidate.name)
        await server.stop()


@pytest.mark.parametrize(
    ("depth", "genuine_failure", "base_group"),
    [
        (0, False, False),
        (1, False, False),
        (2, False, False),
        (1, True, False),
        (0, False, True),
        (0, True, True),
        (0, "fatal", True),
    ],
    ids=["direct", "grouped", "nested", "mixed", "base", "base-mixed", "base-fatal"],
)
@pytest.mark.parametrize("cancel_start", [False, True])
@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_real_stop_classifies_delegated_preparation(
    monkeypatch,
    prometheus_registry,
    sum_model_settings,
    caplog,
    depth,
    genuine_failure,
    base_group,
    cancel_start,
    cleanup_fails,
):
    from unittest.mock import Mock

    from mlserver.errors import ModelDraining
    from mlserver.preparation import prepare_model

    server = MLServer(Settings(parallel_workers=0, metrics_endpoint=None))
    stopping, release_stop, transports_done = (
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )
    construct = Mock(return_value="native result")
    discard = Mock()
    genuine_error = (
        GeneratorExit("fatal hook failure")
        if genuine_failure == "fatal"
        else ValueError("genuine hook failure")
    )
    stop_error = RuntimeError("transport stop failed")
    stop_tasks = []
    transport_tasks = []
    load_tasks = []
    candidates = []

    async def transport():
        await transports_done.wait()

    async def stop_transport(_sig=None):
        stopping.set()
        await release_stop.wait()
        transports_done.set()
        if cleanup_fails:
            raise stop_error

    for component in (server._rest_server, server._grpc_server):
        monkeypatch.setattr(component, "start", transport)
        monkeypatch.setattr(component, "stop", stop_transport)

    async def hook(model):
        candidates.append(model)
        load_tasks.extend(server._startup_model_tasks)
        transport_tasks.extend(server._server_tasks)
        # Real stop closes admission before the delegated child can enter
        # preparation. Cancellation and exception groups follow normal tasks.
        stop_tasks.append(asyncio.create_task(server.stop()))

        if base_group:
            # Hooks may explicitly aggregate cancellation, unlike TaskGroup,
            # which omits child CancelledError from its exception groups.
            try:
                await stopping.wait()
            finally:
                try:
                    await prepare_model(construct, model.settings, discard)
                except ModelDraining as interrupted:
                    failures: list[BaseException] = [
                        interrupted,
                        asyncio.CancelledError("cancelled child"),
                    ]
                    if genuine_failure:
                        failures.append(genuine_error)
                    raise BaseExceptionGroup("hook outcomes", failures)

        async def prepare():
            await stopping.wait()
            await prepare_model(construct, model.settings, discard)

        async def fail():
            await stopping.wait()
            raise genuine_error

        async def delegate(level):
            if level == 0:
                await prepare()
                return
            async with asyncio.TaskGroup() as group:
                group.create_task(delegate(level - 1))
                if genuine_failure:
                    group.create_task(fail())

        await delegate(depth)
        return model

    server._model_registry._on_model_load.insert(0, hook)
    start = asyncio.create_task(server.start([sum_model_settings]))
    try:
        await asyncio.wait_for(stopping.wait(), 5)
        await asyncio.wait_for(
            asyncio.gather(
                *(asyncio.shield(task) for task in load_tasks), return_exceptions=True
            ),
            5,
        )
        if cancel_start:
            start.cancel()
            await asyncio.sleep(0)
            start.cancel()
        assert not stop_tasks[0].done()
        assert not start.done()
        construct.assert_not_called()
        discard.assert_not_called()
        assert await server._model_registry.get_models() == []
        assert all(not model.ready for model in candidates)
        if not genuine_failure:
            assert not server._model_registry._load_failures
        release_stop.set()
        if genuine_failure:
            expected = BaseExceptionGroup if base_group else ExceptionGroup
            with pytest.raises(expected) as failed:
                await asyncio.wait_for(start, 5)
            assert failed.value.subgroup(type(genuine_error)) is not None
            assert "A failure occurred during server startup" in caplog.text
        elif cancel_start:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(start, 5)
        elif cleanup_fails:
            with pytest.raises(RuntimeError) as failed:
                await asyncio.wait_for(start, 5)
            assert failed.value is stop_error
        else:
            await asyncio.wait_for(start, 5)
        if not genuine_failure:
            assert "A failure occurred during server startup" not in caplog.text
        if cleanup_fails:
            with pytest.raises(RuntimeError) as failed:
                await asyncio.wait_for(stop_tasks[0], 5)
            assert failed.value is stop_error
            assert not server._shutdown_complete
        else:
            await asyncio.wait_for(stop_tasks[0], 5)
            assert server._shutdown_complete
    finally:
        release_stop.set()
        transports_done.set()
        transport_tasks.extend(server._server_tasks)
        if not stop_tasks:
            stop_tasks.append(asyncio.create_task(server.stop()))
        await asyncio.gather(
            start, *stop_tasks, *transport_tasks, return_exceptions=True
        )


@pytest.mark.parametrize(
    ("second_outcome", "failure_first"),
    [("failed", False), ("failed", True), ("interrupted", False), ("success", False)],
    ids=["late-failure", "early-failure", "both-interrupted", "sibling-success"],
)
@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_start_checks_all_startup_load_outcomes(
    monkeypatch,
    prometheus_registry,
    sum_model_settings,
    caplog,
    second_outcome,
    failure_first,
    cleanup_fails,
):
    from mlserver.registry import _is_load_interrupted

    server = MLServer(Settings(parallel_workers=0, metrics_endpoint=None))
    entered = {name: asyncio.Event() for name in ("a", "b")}
    gates = {name: asyncio.Event() for name in ("a", "b")}
    stopping, release_stop, transports_done = (
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )
    genuine_error = ValueError("second model failed while unwinding")
    stop_error = RuntimeError("transport stop failed")
    models = [
        sum_model_settings.model_copy(update={"name": name}) for name in ("a", "b")
    ]

    async def transport():
        await transports_done.wait()

    async def stop_transport(_sig=None):
        stopping.set()
        await release_stop.wait()
        transports_done.set()
        if cleanup_fails:
            raise stop_error

    for component in (server._rest_server, server._grpc_server):
        monkeypatch.setattr(component, "start", transport)
        monkeypatch.setattr(component, "stop", stop_transport)

    async def hook(model):
        entered[model.name].set()
        if model.name == "b" and second_outcome == "success":
            return model
        try:
            await asyncio.Future()
        finally:
            await gates[model.name].wait()
            if model.name == "b" and second_outcome == "failed":
                raise genuine_error

    server._model_registry._on_model_load.insert(0, hook)
    start = asyncio.create_task(server.start(models))
    stop = None
    transports = []
    try:
        await asyncio.wait_for(
            asyncio.gather(*(event.wait() for event in entered.values())), 5
        )
        loads = tuple(server._startup_model_tasks)
        transports = tuple(server._server_tasks)
        if second_outcome == "success":
            await asyncio.wait_for(asyncio.shield(loads[1]), 5)
        stop = asyncio.create_task(server.stop())
        await asyncio.wait_for(stopping.wait(), 5)
        order = (1, 0) if failure_first else (0, 1)
        for index in order:
            gates[models[index].name].set()
            result = (
                await asyncio.wait_for(
                    asyncio.gather(
                        asyncio.shield(loads[index]), return_exceptions=True
                    ),
                    5,
                )
            )[0]
            if index == 1 and second_outcome == "failed":
                assert result is genuine_error
            elif index == 0 or second_outcome == "interrupted":
                assert _is_load_interrupted(result)
            assert not start.done()
        release_stop.set()
        if second_outcome == "failed":
            with pytest.raises(ValueError) as failed:
                await asyncio.wait_for(start, 5)
            assert failed.value is genuine_error
            assert "A failure occurred during server startup" in caplog.text
        elif cleanup_fails:
            with pytest.raises(RuntimeError) as failed:
                await asyncio.wait_for(start, 5)
            assert failed.value is stop_error
        else:
            await asyncio.wait_for(start, 5)
        if cleanup_fails:
            with pytest.raises(RuntimeError) as failed:
                await asyncio.wait_for(stop, 5)
            assert failed.value is stop_error
        else:
            await asyncio.wait_for(stop, 5)
        assert server._shutdown_complete is not cleanup_fails
    finally:
        for gate in gates.values():
            gate.set()
        release_stop.set()
        transports_done.set()
        transports = (*transports, *server._server_tasks)
        if stop is None:
            stop = asyncio.create_task(server.stop())
        await asyncio.gather(
            start,
            stop,
            *transports,
            return_exceptions=True,
        )
        for model in await server._model_registry.get_models():
            await server._model_registry.unload(model.name)


@pytest.mark.parametrize(
    "unload_outcome",
    [
        "cancelled",
        "failed",
        "successful",
        "cancel-group",
        "nested-cancel",
        "mixed-group",
        "nested-mixed",
        "ordinary-group",
        "fatal",
        "nested-fatal",
    ],
)
@pytest.mark.parametrize("expire", [False, True])
async def test_stop_distinguishes_child_cleanup_cancellation(
    monkeypatch, prometheus_registry, sum_model_settings, caplog, unload_outcome, expire
):
    import errno
    import os
    from unittest.mock import AsyncMock

    from mlserver.errors import ModelLoadError, ModelUnloadError
    from mlserver.inference_lifetime import own_inference_task
    from tests.fixtures import SumModel

    server = MLServer(
        Settings(
            parallel_workers=0,
            metrics_endpoint=None,
            shutdown_drain_timeout=0.01,
            shutdown_cleanup_timeout=0.05 if expire else 5,
        )
    )
    for component in (server._rest_server, server._grpc_server):
        monkeypatch.setattr(component, "stop", AsyncMock())
    candidate = SumModel(sum_model_settings)
    cancelled = asyncio.CancelledError("runtime unload cancelled")
    failure = RuntimeError("runtime unload failed")
    ordinary = ExceptionGroup("ordinary cleanup errors", [failure])
    failures = {
        "cancelled": cancelled,
        "failed": failure,
        "successful": None,
        "cancel-group": BaseExceptionGroup("cleanup", [cancelled]),
        "nested-cancel": BaseExceptionGroup(
            "cleanup",
            [
                BaseExceptionGroup("nested", [cancelled]),
            ],
        ),
        "mixed-group": BaseExceptionGroup("cleanup", [cancelled, failure]),
        "nested-mixed": BaseExceptionGroup(
            "cleanup",
            [
                BaseExceptionGroup("nested", [cancelled]),
                ordinary,
            ],
        ),
        "ordinary-group": ordinary,
        "fatal": BaseExceptionGroup("cleanup", [cancelled, GeneratorExit()]),
        "nested-fatal": BaseExceptionGroup(
            "cleanup",
            [
                BaseExceptionGroup("nested", [cancelled, GeneratorExit()]),
            ],
        ),
    }
    cleanup_error = failures[unload_outcome]
    fatal = unload_outcome in ("fatal", "nested-fatal")

    async def reject(model):
        raise ValueError("load rejection triggers candidate cleanup")

    async def unload():
        if cleanup_error is not None:
            raise cleanup_error
        return True

    entered, release, independent_wait = (
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )
    descriptors = []

    async def finalizer():
        descriptor = os.open(os.devnull, os.O_RDONLY)
        descriptors.append(descriptor)
        entered.set()
        try:
            await release.wait()
        finally:
            os.close(descriptor)

    admission = server._model_registry._admission
    original_wait = admission.wait_for_cleanup
    wait_count = 0

    async def wait_for_cleanup():
        nonlocal wait_count
        wait_count += 1
        if wait_count == 2:
            independent_wait.set()
        await original_wait()

    monkeypatch.setattr(admission, "wait_for_cleanup", wait_for_cleanup)
    owned = stop = None
    served = None
    try:
        served = await server._model_registry.load(
            sum_model_settings.model_copy(update={"name": "serving"})
        )
        with admission.accept(served, served.name):
            owned = asyncio.create_task(finalizer())
            own_inference_task(owned)
        await asyncio.wait_for(entered.wait(), 5)
        server._model_registry._model_initialiser = lambda _: candidate
        server._model_registry._on_model_load.insert(0, reject)
        monkeypatch.setattr(candidate, "unload", unload)
        with pytest.raises((ValueError, ModelLoadError, BaseExceptionGroup)):
            await server._model_registry.load(sum_model_settings)
        stop = asyncio.create_task(server.stop())
        if fatal:
            with pytest.raises(BaseExceptionGroup) as stopped:
                await asyncio.wait_for(asyncio.shield(stop), 5)
            assert stopped.value is cleanup_error
            assert stopped.value.subgroup(GeneratorExit) is not None
            assert not independent_wait.is_set()
        else:
            # Race against stop itself so the old early-exit bug fails promptly.
            waiting = asyncio.create_task(independent_wait.wait())
            try:
                done, _ = await asyncio.wait(
                    (waiting, stop), timeout=5, return_when=asyncio.FIRST_COMPLETED
                )
                assert waiting in done, "stop skipped independent inference cleanup"
                if not expire:
                    assert not stop.done()
            finally:
                waiting.cancel()
                await asyncio.gather(waiting, return_exceptions=True)
            assert wait_count == 2
            assert "Inference drain timed out" in caplog.text
            assert admission.has_pending and not owned.done()
            os.fstat(descriptors[0])
            if not expire:
                release.set()
                await asyncio.wait_for(asyncio.shield(owned), 5)
            if unload_outcome == "successful":
                if expire:
                    with pytest.raises(TimeoutError, match="shutdown_cleanup_timeout"):
                        await asyncio.wait_for(asyncio.shield(stop), 5)
                else:
                    await asyncio.wait_for(asyncio.shield(stop), 5)
            elif unload_outcome in ("failed", "ordinary-group"):
                with pytest.raises(type(cleanup_error)) as stopped:
                    await asyncio.wait_for(asyncio.shield(stop), 5)
                assert stopped.value is cleanup_error
            else:
                with pytest.raises(ModelUnloadError) as stopped:
                    await asyncio.wait_for(asyncio.shield(stop), 5)
                if unload_outcome == "cancelled":
                    assert isinstance(stopped.value.__cause__, asyncio.CancelledError)
                else:
                    assert stopped.value.__cause__ is cleanup_error
            if expire:
                assert "Inference cleanup timed out" in caplog.text
                assert admission.has_pending and not owned.done()
        if fatal or expire:
            assert not owned.done()
            os.fstat(descriptors[0])
        else:
            assert not admission.has_pending
            with pytest.raises(OSError) as closed:
                os.fstat(descriptors[0])
            assert closed.value.errno == errno.EBADF
        assert server._shutdown_complete is (cleanup_error is None and not expire)
    finally:
        release.set()
        await asyncio.gather(
            *(task for task in (owned, stop) if task is not None),
            return_exceptions=True,
        )
        monkeypatch.setattr(candidate, "unload", AsyncMock(return_value=True))
        if candidate.name in server._model_registry._models:
            await server._model_registry.unload(candidate.name)
        await server.stop()
        if served is not None and served.name in server._model_registry._models:
            await server._model_registry.unload(served.name)


async def test_shutdown_join_cannot_await_itself(prometheus_registry):
    server = MLServer(Settings(parallel_workers=0))
    server._stop_task = asyncio.current_task()
    loop = asyncio.get_running_loop()
    server._stop_result = loop.create_future()
    settle_owner = loop.call_soon(server._stop_result.set_result, None)
    try:
        await server._wait_for_shutdown()
        assert not server._stop_result.done(), "shutdown attempted to join itself"
    finally:
        settle_owner.cancel()
        server._stop_result.cancel()
        server._stop_task = None
        await server.stop()


@pytest.mark.parametrize("expire", [False, True])
async def test_shutdown_owns_retained_cleanup_after_transports_stop(
    mocker, prometheus_registry, sum_model_settings, expire
):
    from mlserver.inference_lifetime import own_inference_task

    server = MLServer(
        Settings(
            parallel_workers=0,
            shutdown_drain_timeout=0.01,
            shutdown_cleanup_timeout=0.05 if expire else 5,
        )
    )
    transports_done, closing, release = (
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )

    async def transport():
        await transports_done.wait()

    async def stop_resources(_sig=None):
        transports_done.set()

    async def cleanup():
        closing.set()
        await release.wait()

    for component in (server._rest_server, server._grpc_server, server._metrics_server):
        if component is not None:
            mocker.patch.object(component, "start", new=transport)
    mocker.patch.object(server, "_stop_resources", new=stop_resources)
    model = await server._model_registry.load(sum_model_settings)
    admission = server._model_registry._admission
    with admission.accept(model, model.name):
        owned = asyncio.create_task(cleanup())
        own_inference_task(owned)
    start = asyncio.create_task(server.start())
    stop = None
    try:
        await asyncio.wait_for(closing.wait(), 5)
        async with asyncio.timeout(5):
            while not server._data_plane.is_startup_complete:
                await asyncio.sleep(0)
        stop = asyncio.create_task(server.stop())
        await asyncio.wait_for(transports_done.wait(), 5)
        assert not start.done() and not stop.done()
        done, _ = await asyncio.wait((start, stop), timeout=0.02)
        assert not done, "shutdown returned while retained cleanup was blocked"
        assert admission.has_pending
        if expire:
            results = await asyncio.wait_for(
                asyncio.gather(start, stop, return_exceptions=True), 5
            )
            assert all(isinstance(error, TimeoutError) for error in results)
            assert all("shutdown_cleanup_timeout" in str(error) for error in results)
            assert not owned.done(), "cleanup expiry must not pretend work settled"
            assert not server._shutdown_complete
            assert server._stop_result.exception() is results[1]
        else:
            release.set()
            await asyncio.wait_for(asyncio.gather(start, stop), 5)
            assert owned.done()
            assert not admission.has_pending
            assert server._shutdown_complete
    finally:
        release.set()
        await asyncio.gather(
            *(task for task in (owned, start, stop) if task is not None),
            return_exceptions=True,
        )
        await server.stop()
        await server._model_registry.unload(model.name)


async def test_start_reports_cancelled_signal_shutdown(mocker, prometheus_registry):
    server = MLServer(Settings(parallel_workers=0))
    transports_done, closing, release = (
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )

    async def transport():
        await transports_done.wait()

    async def cleanup(_sig=None):
        transports_done.set()
        closing.set()
        await release.wait()

    for component in (server._rest_server, server._grpc_server, server._metrics_server):
        if component is not None:
            mocker.patch.object(component, "start", new=transport)
    mocker.patch.object(server, "_stop_resources", new=cleanup)
    start = asyncio.create_task(server.start())
    stop = None
    try:
        async with asyncio.timeout(5):
            while not server._data_plane.is_startup_complete:
                await asyncio.sleep(0)
        stop = asyncio.create_task(server.stop())
        await asyncio.wait_for(closing.wait(), 5)
        stop.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(stop, 5)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(start, 5)
    finally:
        release.set()
        transports_done.set()
        await asyncio.gather(
            *(task for task in (start, stop) if task is not None),
            return_exceptions=True,
        )
        await server.stop()
