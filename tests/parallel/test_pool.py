import os
import pytest
import asyncio
import numpy as np
from collections.abc import AsyncIterator
from copy import deepcopy
from unittest.mock import Mock

from mlserver.errors import MLServerError, ModelLoadError
from mlserver.model import MLModel
from mlserver.settings import Settings, ModelSettings
from mlserver.types import InferenceRequest
from mlserver.codecs import NumpyCodec, StringCodec
from mlserver.parallel.pool import (
    InferencePool,
    WorkerRegistry,
    _RecoveryObservers,
)
from mlserver.parallel.dispatcher import Dispatcher, DispatchUpdateSettlement
from mlserver.parallel.errors import NoWorkersAvailable, WorkerError, WorkerStop
from mlserver.parallel.messages import (
    ModelLoadSettlementMessage,
    ModelUpdateMessage,
    ModelUpdateType,
)
from mlserver.registry import (
    MultiModelRegistry,
    _LoadOutcome,
    _ModelLoadHook,
    _model_load_hook,
)
from mlserver.parallel.worker import Worker
from mlserver.parallel.errors import InferencePoolUnavailable

from ..fixtures import ErrorModel, SumModel
from ..utils import wait_for_event_or_task


def check_pid(pid):
    """
    Check For the existence of a unix pid.

    From https://stackoverflow.com/a/568285/5015573
    """
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    else:
        return True


async def _wait_for_workers(pool: InferencePool, expected: int):
    while len(pool._workers) < expected:
        await asyncio.sleep(0.1)


@pytest.fixture
def startup_worker(mocker):
    # These unit tests control replay without spawning a process. Represent a
    # live child accurately: exit status zero means confirmed exit, not liveness.
    worker = Mock(spec=Worker, pid=987654, exitcode=None, queues_retired=False)

    async def stop():
        worker.exitcode = 0

    async def retire(_timeout):
        worker.queues_retired = True

    worker.stop = stop
    worker.join = lambda _timeout: None
    worker.kill = mocker.Mock(side_effect=lambda: worker.record_exit(-9))
    worker.record_exit = lambda code: setattr(worker, "exitcode", code)
    worker.retire_queues = retire
    return worker


def test_pools_keep_independent_settings():
    settings = Settings(parallel_workers=2, extensions=["one"])
    default = InferencePool(settings)
    named = InferencePool(settings, pool_gid="named")

    named._settings.parallel_workers = 1
    named._settings.extensions.append("two")
    assert default._settings.parallel_workers == settings.parallel_workers == 2
    assert default._settings.extensions == settings.extensions == ["one"]


@pytest.fixture
async def replay_pool(settings: Settings) -> AsyncIterator[InferencePool]:
    # The replay test controls dispatch and needs no native workers or metrics.
    settings.parallel_workers = 0
    settings.metrics_endpoint = None
    pool = InferencePool(settings)
    try:
        await pool.start()
        yield pool
    finally:
        await pool.close()


@pytest.mark.parametrize(
    "transition", ["complete", "committed-failure", "staged-failure", "cancel", "close"]
)
@pytest.mark.usefixtures("restore_start_method")
async def test_replay_respects_single_preparation_capacity(
    replay_pool, sum_model, startup_worker, mocker, transition
):
    inference_pool = replay_pool
    committed = [sum_model.settings.model_copy(deep=True) for _ in range(2)]
    for index, model_settings in enumerate(committed):
        model_settings.name = f"committed-{index}"
        inference_pool._worker_registry.add(model_settings)
    staged = sum_model.settings.model_copy(deep=True)
    staged.name = "staged"
    inference_pool._pending_reload[inference_pool._model_key(staged)] = SumModel(staged)
    entered, release = asyncio.Event(), asyncio.Event()
    calls = []
    active = 0

    async def dispatch(worker, message):
        nonlocal active
        active += 1
        try:
            assert active == 1
            name = message.model_settings.name
            calls.append(name)
            if len(calls) == 1:
                entered.set()
                await release.wait()
            if (transition == "committed-failure" and name == "committed-0") or (
                transition == "staged-failure" and name == "staged"
            ):
                raise RuntimeError("native preparation failed")
        finally:
            active -= 1

    mocker.patch.object(
        inference_pool._dispatcher, "dispatch_update_to_worker", side_effect=dispatch
    )
    replay = asyncio.create_task(inference_pool._replay_worker(startup_worker))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        await asyncio.sleep(0)
        assert calls == ["committed-0"]
        if transition == "cancel":
            replay.cancel()
        elif transition == "close":
            inference_pool._closing = True
        release.set()
        if transition == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await replay
        elif transition.endswith("failure"):
            with pytest.raises(RuntimeError, match="native preparation failed"):
                await replay
        else:
            await replay
        assert calls == (
            ["committed-0"]
            if transition in ("cancel", "close")
            else (
                ["committed-0", "committed-1"]
                if transition == "committed-failure"
                else ["committed-0", "committed-1", "staged"]
            )
        )
    finally:
        release.set()
        try:
            inference_pool._closing = False
            await asyncio.gather(replay, return_exceptions=True)
        finally:
            inference_pool._worker_registry.clear()
            inference_pool._pending_reload.clear()


def test_workers_start(inference_pool: InferencePool, settings: Settings):
    assert len(inference_pool._workers) == settings.parallel_workers
    assert (
        inference_pool._dispatcher._model_operation_timeout
        == settings.model_operation_timeout
    )
    assert (
        inference_pool._dispatcher._worker_start_timeout
        == settings.worker_start_timeout
    )

    for worker_pid in inference_pool._workers:
        assert check_pid(worker_pid)


async def test_on_worker_stop(
    settings: Settings, inference_pool: InferencePool, sum_model: MLModel, mocker
):
    # Ensure pool has some loaded models
    await inference_pool.load_model(sum_model)

    prev_workers = list(inference_pool._workers.values())
    stopped_worker = prev_workers[0]
    close_queues = mocker.spy(stopped_worker, "close_queues")

    assert stopped_worker.pid is not None
    stopped_worker.kill()
    stopped_worker.join(settings.parallel_workers_timeout)
    await inference_pool.on_worker_stop(stopped_worker.pid, 23)
    close_queues.assert_called_once_with()

    # Wait for replacement worker (started via create_task in on_worker_stop)
    await asyncio.wait_for(
        _wait_for_workers(inference_pool, settings.parallel_workers),
        timeout=5,
    )

    # Make sure worker is taken out of the rota and a new worker is started
    new_workers = list(inference_pool._workers.values())
    assert len(new_workers) == settings.parallel_workers
    for worker in new_workers:
        assert worker.pid != stopped_worker.pid


async def test_start_worker(
    settings: Settings,
    inference_pool: InferencePool,
    sum_model: MLModel,
    inference_request: InferenceRequest,
):
    # Ensure pool has some loaded models
    model = await inference_pool.load_model(sum_model)

    # Assert no traffic errors while new worker is starting
    start_worker_task = asyncio.create_task(inference_pool._start_worker())
    while not start_worker_task.done():
        inference_response = await model.predict(inference_request)
        assert len(inference_response.outputs) == 1

    await start_worker_task

    # Make a last pass through all workers
    for _ in range(settings.parallel_workers + 2):
        inference_response = await model.predict(inference_request)
        assert len(inference_response.outputs) == 1


async def test_start_worker_new_model(
    settings: Settings,
    inference_pool: InferencePool,
    sum_model: MLModel,
    simple_model: MLModel,
):
    # Ensure pool has some loaded models
    await inference_pool.load_model(sum_model)

    # Assert new models make their way through to the new worker
    start_worker_task = asyncio.create_task(inference_pool._start_worker())
    new_model = await inference_pool.load_model(simple_model)
    inference_request = InferenceRequest(
        inputs=[
            NumpyCodec.encode_input("foo", np.array([[1, 2]], dtype=np.int32)),
            StringCodec.encode_input("bar", ["asd", "qwe"]),
        ]
    )
    while not start_worker_task.done():
        inference_response = await new_model.predict(inference_request)
        assert len(inference_response.outputs) == 1

    await start_worker_task

    # Make a last pass through all workers
    for _ in range(settings.parallel_workers + 2):
        inference_response = await new_model.predict(inference_request)
        assert len(inference_response.outputs) == 1


async def test_close_is_terminal(inference_pool: InferencePool, sum_model: MLModel):
    worker_pids = [pid for pid in inference_pool._workers]
    inference_pool._worker_registry.add(sum_model.settings)
    inference_pool._pending_reload[inference_pool._model_key(sum_model.settings)] = (
        sum_model
    )

    await inference_pool.close()

    assert len(inference_pool._workers) == 0
    assert inference_pool.empty()
    assert not inference_pool._pending_reload
    for worker_pid in worker_pids:
        assert not check_pid(worker_pid)

    with pytest.raises(InferencePoolUnavailable):
        await inference_pool.load_model(sum_model)
    with pytest.raises(InferencePoolUnavailable):
        await inference_pool.unload_model(sum_model)
    assert await inference_pool._start_worker() is None

    # Test idempotency
    await inference_pool.close()


async def test_close_clears_tracking_when_worker_cleanup_fails(
    settings: Settings, sum_model: MLModel, mocker
):
    # Purpose: Exercise an error raised after real worker cleanup has already finished.
    # Expect: Terminal close clears replay/replacement state while preserving its
    # recorded error for repeated callers.
    # Method: Populate both inventories, wrap successful native cleanup to raise
    # afterward and check empty model tracking, retired workers and the second close
    # result.
    inference_pool = InferencePool(settings)
    await inference_pool.start()
    inference_pool._worker_registry.add(sum_model.settings)
    inference_pool._pending_reload[inference_pool._model_key(sum_model.settings)] = (
        sum_model
    )
    close_workers = inference_pool._close_workers

    async def cleanup_then_fail():
        await close_workers()
        raise RuntimeError("worker cleanup failed")

    mocker.patch.object(inference_pool, "_close_workers", new=cleanup_then_fail)

    with pytest.raises(RuntimeError, match="worker cleanup failed"):
        await inference_pool.close()

    assert inference_pool.empty()
    assert not inference_pool._pending_reload
    with pytest.raises(RuntimeError, match="worker cleanup failed"):
        await inference_pool.close()
    assert not inference_pool._closing_workers


def test_worker_registry_keeps_model_name_and_version_keys_distinct(
    sum_model_settings: ModelSettings,
):
    first_settings = deepcopy(sum_model_settings)
    assert first_settings.parameters is not None
    first_settings.name = "foo-bar"
    first_settings.parameters.version = "v1"
    second_settings = deepcopy(sum_model_settings)
    assert second_settings.parameters is not None
    second_settings.name = "foo"
    second_settings.parameters.version = "bar-v1"

    registry = WorkerRegistry()
    registry.add(first_settings)
    registry.add(second_settings)

    assert len(registry) == 2
    assert registry.has_model(first_settings)
    assert registry.has_model(second_settings)

    registry.remove(first_settings)

    assert len(registry) == 1
    assert not registry.has_model(first_settings)
    assert registry.has_model(second_settings)


async def test_pending_reload_keeps_model_name_and_version_keys_distinct(
    inference_pool: InferencePool,
    sum_model_settings: ModelSettings,
):
    first_settings = deepcopy(sum_model_settings)
    assert first_settings.parameters is not None
    first_settings.name = "foo-bar"
    first_settings.parameters.version = "v1"
    second_settings = deepcopy(sum_model_settings)
    assert second_settings.parameters is not None
    second_settings.name = "foo"
    second_settings.parameters.version = "bar-v1"
    first_model = SumModel(first_settings)
    second_model = SumModel(second_settings)

    inference_pool._pending_reload[inference_pool._model_key(first_settings)] = (
        first_model
    )
    inference_pool._pending_reload[inference_pool._model_key(second_settings)] = (
        second_model
    )

    assert len(inference_pool._pending_reload) == 2
    assert (
        inference_pool._pending_reload[inference_pool._model_key(first_settings)]
        is first_model
    )
    assert (
        inference_pool._pending_reload[inference_pool._model_key(second_settings)]
        is second_model
    )

    del inference_pool._pending_reload[inference_pool._model_key(first_settings)]

    assert len(inference_pool._pending_reload) == 1
    assert (
        inference_pool._pending_reload[inference_pool._model_key(second_settings)]
        is second_model
    )


async def test_load(
    inference_pool: InferencePool,
    sum_model: MLModel,
    inference_request: InferenceRequest,
):
    sum_model.settings.name = "foo"
    assert len(inference_pool._worker_registry) == 0
    model = await inference_pool.load_model(sum_model)
    assert len(inference_pool._worker_registry) == 1

    # NOTE: This should leverage the worker inference_pool, after wrapping the
    # model
    inference_response = await model.predict(inference_request)

    assert inference_response.id == inference_request.id
    assert inference_response.model_name == sum_model.settings.name
    assert len(inference_response.outputs) == 1

    await inference_pool.unload_model(sum_model)
    assert len(inference_pool._worker_registry) == 0


async def test_load_error(
    inference_pool: InferencePool,
    load_error_model: MLModel,
):
    assert len(inference_pool._worker_registry) == 0
    with pytest.raises(MLServerError) as excinfo:
        await inference_pool.load_model(load_error_model)

    assert len(inference_pool._worker_registry) == 0
    expected_msg = f"mlserver.errors.MLServerError: {ErrorModel.error_message}"
    assert str(excinfo.value) == expected_msg


async def test_start_worker_waits_for_load_lock(
    inference_pool: InferencePool, sum_model: MLModel, mocker, startup_worker
):
    dispatch_started = asyncio.Event()
    release_dispatch = asyncio.Event()
    startup_started = asyncio.Event()
    worker = startup_worker

    async def controlled_dispatch(_message):
        dispatch_started.set()
        await release_dispatch.wait()
        return DispatchUpdateSettlement([])

    mocker.patch.object(
        inference_pool._dispatcher,
        "dispatch_update",
        side_effect=controlled_dispatch,
    )
    mocker.patch("mlserver.parallel.pool._spawn_worker", return_value=worker)

    async def replay_worker(_worker):
        return None

    mocker.patch.object(inference_pool, "_replay_worker", new=replay_worker)

    original_on_worker_start = inference_pool._dispatcher.on_worker_start

    async def controlled_start(worker, init_coro):
        startup_started.set()
        await original_on_worker_start(worker, init_coro)

    mocker.patch.object(
        inference_pool._dispatcher, "on_worker_start", side_effect=controlled_start
    )

    load_task = asyncio.create_task(inference_pool.load_model(sum_model))
    await dispatch_started.wait()
    start_worker_task = asyncio.create_task(inference_pool._start_worker())
    await asyncio.sleep(0)

    assert not start_worker_task.done()
    assert not startup_started.is_set()
    release_dispatch.set()
    await asyncio.gather(load_task, start_worker_task)

    assert startup_started.is_set()


async def test_load_model_serializes(
    inference_pool: InferencePool, sum_model_settings: ModelSettings, mocker
):
    dispatch_started = asyncio.Event()
    release_dispatch = asyncio.Event()
    dispatch_count = 0

    async def controlled_dispatch(_message):
        nonlocal dispatch_count
        dispatch_count += 1
        if dispatch_count == 1:
            dispatch_started.set()
        await release_dispatch.wait()
        return DispatchUpdateSettlement([])

    mocker.patch.object(
        inference_pool._dispatcher,
        "dispatch_update",
        side_effect=controlled_dispatch,
    )
    first_settings = deepcopy(sum_model_settings)
    second_settings = deepcopy(sum_model_settings)
    assert second_settings.parameters is not None
    second_settings.name = "second-model"
    first = SumModel(first_settings)
    second = SumModel(second_settings)

    first_load = asyncio.create_task(inference_pool.load_model(first))
    await dispatch_started.wait()
    second_load = asyncio.create_task(inference_pool.load_model(second))
    await asyncio.sleep(0)

    assert not second_load.done()
    release_dispatch.set()
    await asyncio.gather(first_load, second_load)

    assert len(inference_pool._worker_registry) == 2


async def test_load_and_unload_serialize(
    inference_pool: InferencePool, sum_model: MLModel, mocker
):
    dispatch_started = asyncio.Event()
    release_dispatch = asyncio.Event()
    dispatch_count = 0

    async def controlled_dispatch(_message):
        nonlocal dispatch_count
        dispatch_count += 1
        if dispatch_count == 1:
            dispatch_started.set()
        await release_dispatch.wait()
        return DispatchUpdateSettlement([])

    mocker.patch.object(
        inference_pool._dispatcher,
        "dispatch_update",
        side_effect=controlled_dispatch,
    )

    load_task = asyncio.create_task(inference_pool.load_model(sum_model))
    await dispatch_started.wait()
    unload_task = asyncio.create_task(inference_pool.unload_model(sum_model))
    await asyncio.sleep(0)

    assert not unload_task.done()
    release_dispatch.set()
    await asyncio.gather(load_task, unload_task)

    assert inference_pool.empty()


async def test_load_and_close_serialize(
    inference_pool: InferencePool, sum_model: MLModel, mocker
):
    dispatch_started = asyncio.Event()
    release_dispatch = asyncio.Event()

    async def controlled_dispatch(_message):
        dispatch_started.set()
        await release_dispatch.wait()
        return DispatchUpdateSettlement([])

    mocker.patch.object(
        inference_pool._dispatcher,
        "dispatch_update",
        side_effect=controlled_dispatch,
    )

    load_task = asyncio.create_task(inference_pool.load_model(sum_model))
    await dispatch_started.wait()
    close_task = asyncio.create_task(inference_pool.close())
    await asyncio.sleep(0)

    assert not close_task.done()
    assert inference_pool._closing

    release_dispatch.set()
    results = await asyncio.gather(load_task, close_task, return_exceptions=True)
    assert isinstance(results[0], InferencePoolUnavailable)
    assert results[1] is None

    assert inference_pool._closing
    assert inference_pool.empty()


async def test_start_worker_cancellation_settles_startup(
    inference_pool: InferencePool, mocker, startup_worker
):
    worker = startup_worker
    replay_started = asyncio.Event()
    release_replay = asyncio.Event()

    async def controlled_replay(_worker):
        replay_started.set()
        await release_replay.wait()

    mocker.patch("mlserver.parallel.pool._spawn_worker", return_value=worker)
    mocker.patch.object(inference_pool, "_replay_worker", side_effect=controlled_replay)

    start_task = asyncio.create_task(inference_pool._start_worker())
    await replay_started.wait()
    start_task.cancel()
    await asyncio.sleep(0)

    assert not start_task.done()
    release_replay.set()
    await start_task

    assert worker.pid in inference_pool._dispatcher._ready_workers


async def test_start_worker_replay_failure_kills_replacement(
    inference_pool: InferencePool, mocker, startup_worker
):
    worker = startup_worker

    async def replay_worker(_worker):
        raise RuntimeError("replay failed")

    mocker.patch("mlserver.parallel.pool._spawn_worker", return_value=worker)
    mocker.patch.object(inference_pool, "_replay_worker", new=replay_worker)

    with pytest.raises(RuntimeError, match="replay failed"):
        await inference_pool._start_worker()

    worker.kill.assert_called_once_with()
    assert worker.pid not in inference_pool._dispatcher._ready_workers


async def test_load_model_cancellation_settles_and_preserves_tracking(
    inference_pool: InferencePool, sum_model: MLModel, mocker
):
    dispatch_started = asyncio.Event()
    release_dispatch = asyncio.Event()

    async def controlled_dispatch(_message):
        dispatch_started.set()
        await release_dispatch.wait()
        return DispatchUpdateSettlement([])

    mocker.patch.object(
        inference_pool._dispatcher,
        "dispatch_update",
        side_effect=controlled_dispatch,
    )
    load_task = asyncio.create_task(inference_pool.load_model(sum_model))
    await dispatch_started.wait()

    load_task.cancel()
    await asyncio.sleep(0)
    assert not load_task.done()
    release_dispatch.set()

    await load_task

    assert inference_pool.has_model(sum_model.settings)


async def test_cancelled_load_observes_late_dispatch_failure(
    settings: Settings, sum_model: MLModel, mocker
):
    dispatch_started = asyncio.Event()
    dispatch_finished = asyncio.Event()
    release_dispatch = asyncio.Event()
    late_failure = WorkerError(ValueError("late load failed"))

    async def controlled_dispatch(message):
        dispatch_started.set()
        try:
            if message.update_type == ModelUpdateType.Load:
                await release_dispatch.wait()
                return DispatchUpdateSettlement(
                    [],
                    load_outcome=_LoadOutcome(error=late_failure),
                    deferred_loads=1,
                )
            return DispatchUpdateSettlement([])
        finally:
            dispatch_finished.set()

    # Recovery now captures its routing snapshot through the dispatcher API.
    dispatcher = Mock(pause_routing=Mock(return_value={}))
    dispatcher.dispatch_update = controlled_dispatch
    dispatcher._ready_workers = {}
    dispatcher._reset_round_robin = Mock()
    dispatcher.on_worker_ready = Mock()
    inference_pool = InferencePool(settings)
    inference_pool._owned_dispatcher = dispatcher

    hook = _ModelLoadHook(asyncio.current_task())
    token = _model_load_hook.set(hook)
    dispatch_task = None
    try:
        message = ModelUpdateMessage(
            update_type=ModelUpdateType.Load,
            model_settings=sum_model.settings,
        )
        dispatch_task = asyncio.create_task(
            inference_pool._dispatch_owned(message, sum_model)
        )
        await wait_for_event_or_task(dispatch_started, dispatch_task)

        dispatch_task.cancel()
        with pytest.raises(asyncio.CancelledError) as cancellation:
            await dispatch_task

        observed: list[_LoadOutcome | None] = []
        observed_event = asyncio.Event()

        def record(error):
            observed.append(error)
            observed_event.set()

        release_dispatch.set()
        await asyncio.wait_for(dispatch_finished.wait(), timeout=1)
        await inference_pool._settle_recovery()

        # Registration can race with recovery: a confirmed failure must be
        # delivered immediately even while another deferred worker remains
        # unresolved.
        observe = hook.observer_for(cancellation.value)
        assert observe is not None
        observe(record)
        await asyncio.wait_for(observed_event.wait(), timeout=5)

        assert len(observed) == 1
        assert observed[0] is not None
        assert observed[0].error is late_failure
        assert not observed[0].interrupted
    finally:
        release_dispatch.set()
        _model_load_hook.reset(token)
        try:
            if dispatch_task is not None:
                await asyncio.wait_for(
                    asyncio.gather(dispatch_task, return_exceptions=True), timeout=5
                )
        finally:
            await asyncio.wait_for(inference_pool._settle_recovery(), timeout=5)


@pytest.mark.parametrize("primary_pending", [False, True])
async def test_worker_deadline_transfers_aggregate_deferred_observation(
    settings, sum_model, mocker, primary_pending
):
    # The first interrupted reply need not be the worker retaining preparation.
    primary = WorkerError(
        TimeoutError(), deadline_expired=True, settlement_pending=primary_pending
    )
    dispatcher = Mock(
        _ready_workers={},
        pause_routing=Mock(return_value={}),
        dispatch_update=mocker.AsyncMock(
            side_effect=[
                DispatchUpdateSettlement(
                    [],
                    primary_error=primary,
                    load_outcome=_LoadOutcome(error=primary, interrupted=True),
                    deferred_loads=1,
                    deferred_workers={123},
                ),
                DispatchUpdateSettlement([]),
            ]
        ),
    )
    pool = InferencePool(settings)
    pool._owned_dispatcher = dispatcher
    hook = _ModelLoadHook(asyncio.current_task())
    token = _model_load_hook.set(hook)
    try:
        message = ModelUpdateMessage(
            update_type=ModelUpdateType.Load, model_settings=sum_model.settings
        )
        with pytest.raises(WorkerError) as raised:
            await pool._dispatch_owned(message, sum_model)
        assert raised.value is primary
        assert hook.observer_for(primary) is not None
        await pool._settle_recovery()
        assert dispatcher.dispatch_update.await_count == 2
        dispatcher.configure_load_settlement.assert_called_with(message.id, 1, {123})
    finally:
        _model_load_hook.reset(token)
        await pool._settle_recovery()


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("cleanup_fails", [False, True])
@pytest.mark.parametrize("late_failure", [False, True])
async def test_task_group_preserves_deferred_load_observation(
    settings, sum_model_settings, mocker, mixed, cleanup_fails, late_failure
):
    primary = WorkerError(
        TimeoutError(), deadline_expired=True, settlement_pending=True
    )
    callbacks = []
    dispatcher = Mock(_ready_workers={}, pause_routing=Mock(return_value={}))
    dispatcher.register_load_settlement.side_effect = (
        lambda key, callback: callbacks.append(callback)
    )
    dispatcher.dispatch_update = mocker.AsyncMock(
        side_effect=[
            DispatchUpdateSettlement(
                [],
                primary_error=primary,
                load_outcome=_LoadOutcome(error=primary, interrupted=True),
                deferred_loads=1,
                deferred_workers={101},
            ),
            DispatchUpdateSettlement([]),
        ]
    )
    pool = InferencePool(settings)
    pool._owned_dispatcher = dispatcher
    groups = []

    async def load(model):
        async def child():
            try:
                return await pool.load_model(model)
            except WorkerError as error:
                if mixed:
                    raise ExceptionGroup("mixed", [error, ValueError("independent")])
                raise

        try:
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(child())
        except ExceptionGroup as error:
            groups.append(error)
            raise
        return model

    async def unload(model):
        nonlocal cleanup_fails
        if cleanup_fails:
            cleanup_fails = False
            raise RuntimeError("frontend cleanup failed")
        return model

    registry = MultiModelRegistry(on_model_load=[load], on_model_unload=[unload])
    expected = ModelLoadError if cleanup_fails else ExceptionGroup
    try:
        async with asyncio.timeout(10):
            with pytest.raises(expected) as raised:
                await registry.load(sum_model_settings)
            assert len(groups) == 1
            if expected is ModelLoadError:
                assert raised.value.__cause__ is groups[0]
                assert raised.value.cleanup_error is not None
                assert bool(getattr(raised.value, "_interrupted", False)) == (not mixed)
            else:
                assert raised.value is groups[0]
            await pool._settle_recovery()
            assert registry.has_load_failure(sum_model_settings) == mixed
            assert len(callbacks) == 1
            callbacks[0](
                _LoadOutcome(error=ValueError("late rejection"))
                if late_failure
                else _LoadOutcome()
            )
            assert registry.has_load_failure(sum_model_settings) == (
                mixed or late_failure
            )
    finally:
        await pool._settle_recovery()
        single = registry._models.get(sum_model_settings.name)
        if single is not None:
            await single._drain_cleanup(retry=True)
            await registry.unload(sum_model_settings.name)


async def test_recovery_forwards_load_outcome_after_rollback(
    settings: Settings, sum_model: MLModel, mocker
):
    late_failure = WorkerError(ValueError("late load failed"))
    outcome = _LoadOutcome(error=late_failure)
    dispatch = asyncio.get_running_loop().create_future()
    dispatch.set_result(DispatchUpdateSettlement([], load_outcome=outcome))
    rollback = mocker.AsyncMock(return_value=DispatchUpdateSettlement([]))

    inference_pool = InferencePool(settings)
    inference_pool._recovery_task = asyncio.current_task()
    inference_pool._owned_dispatcher = Mock(dispatch_update=rollback)
    message = ModelUpdateMessage(
        update_type=ModelUpdateType.Load,
        model_settings=sum_model.settings,
    )
    observed: list[_LoadOutcome | None] = []
    observers = _RecoveryObservers()
    observers.append(observed.append)

    await inference_pool._recover_update(dispatch, message, observers)

    assert observed == [outcome]
    rollback.assert_awaited_once()


async def test_close_workers_preserves_failure_reported_during_stop(
    settings, responses, startup_worker, load_message
):
    pool = InferencePool(settings)
    worker = startup_worker
    pool._workers[worker.pid] = worker
    dispatcher = Dispatcher(pool._workers, responses)
    pool._owned_dispatcher = dispatcher
    observed = []
    dispatcher.register_load_settlement("closing-load", observed.append)
    dispatcher.configure_load_settlement("closing-load", 1, {worker.pid})
    waiter = dispatcher._async_responses._schedule(load_message, worker)

    async def stop():
        assert not dispatcher.has_ready_workers
        assert observed == []
        responses.put(
            ModelLoadSettlementMessage(
                id="closing-load",
                worker_pid=worker.pid,
                exception=WorkerError(ValueError("failure during worker shutdown")),
            )
        )
        worker.exitcode = 0

    worker.stop = stop
    dispatcher.start()
    try:
        await asyncio.wait_for(pool._close_workers(), 5)
        await asyncio.wait_for(dispatcher.stop(), 10)
        with pytest.raises(WorkerStop):
            await dispatcher._async_responses._wait(load_message.id)
        assert len(observed) == 1
        assert "failure during worker shutdown" in str(observed[0].error)
        assert not observed[0].interrupted
        assert not pool._closing_workers
        assert worker.queues_retired
    finally:
        if waiter.done() and not waiter.cancelled():
            waiter.exception()
        await dispatcher.stop()


async def test_recovery_configures_deferred_settlement_before_pool_close(
    sum_model: MLModel, mocker
):
    dispatch = asyncio.get_running_loop().create_future()
    dispatch.set_result(
        DispatchUpdateSettlement(
            [],
            load_outcome=_LoadOutcome(interrupted=True),
            deferred_loads=1,
            deferred_workers={123},
        )
    )
    dispatcher = Mock()
    inference_pool = object.__new__(InferencePool)
    inference_pool._closing = True
    inference_pool._recovery_task = asyncio.current_task()
    inference_pool._quarantined_workers = {}
    inference_pool._workers = {}
    inference_pool._owned_dispatcher = dispatcher
    message = ModelUpdateMessage(
        update_type=ModelUpdateType.Load,
        model_settings=sum_model.settings,
    )
    observed: list[_LoadOutcome | None] = []
    observers = _RecoveryObservers()
    observers.append(observed.append)

    await inference_pool._recover_update(dispatch, message, observers)

    dispatcher.configure_load_settlement.assert_called_once_with(message.id, 1, {123})
    assert observed == []

    observers.settle_late(_LoadOutcome(error=WorkerError(ValueError("late failure"))))

    assert len(observed) == 1
    assert observed[0] is not None
    assert not observed[0].interrupted


async def test_recovery_preserves_confirmed_failure_over_late_success(
    settings: Settings, sum_model: MLModel, mocker
):
    confirmed = _LoadOutcome(error=WorkerError(ValueError("load failed")))
    dispatch = asyncio.get_running_loop().create_future()
    dispatch.set_result(
        DispatchUpdateSettlement([], load_outcome=confirmed, deferred_loads=1)
    )
    rollback = mocker.AsyncMock(return_value=DispatchUpdateSettlement([]))

    inference_pool = InferencePool(settings)
    inference_pool._recovery_task = asyncio.current_task()
    inference_pool._owned_dispatcher = Mock(dispatch_update=rollback)
    message = ModelUpdateMessage(
        update_type=ModelUpdateType.Load,
        model_settings=sum_model.settings,
    )
    observed: list[_LoadOutcome | None] = []
    observers = _RecoveryObservers()
    observers.append(observed.append)

    await inference_pool._recover_update(dispatch, message, observers)
    # A confirmed failure is final for diagnostics even when another worker's
    # deferred settlement remains unresolved.
    assert observed == [confirmed]

    observers.settle_late(_LoadOutcome())

    assert observed == [confirmed]
    rollback.assert_awaited_once()


async def test_recovery_reports_confirmed_failure_when_rollback_fails(
    settings: Settings, sum_model: MLModel, mocker
):
    confirmed = _LoadOutcome(error=WorkerError(ValueError("load failed")))
    rollback_error = WorkerError(ValueError("rollback failed"))
    dispatch = asyncio.get_running_loop().create_future()
    dispatch.set_result(
        DispatchUpdateSettlement([], load_outcome=confirmed, deferred_loads=1)
    )
    rollback = mocker.AsyncMock(
        return_value=DispatchUpdateSettlement([], primary_error=rollback_error)
    )

    inference_pool = InferencePool(settings)
    inference_pool._recovery_task = asyncio.current_task()
    inference_pool._owned_dispatcher = Mock(dispatch_update=rollback)
    message = ModelUpdateMessage(
        update_type=ModelUpdateType.Load,
        model_settings=sum_model.settings,
    )
    observed: list[_LoadOutcome | None] = []
    observers = _RecoveryObservers()
    observers.append(observed.append)

    with pytest.raises(WorkerError):
        await inference_pool._recover_update(dispatch, message, observers)

    assert observed == [confirmed]
    rollback.assert_awaited_once()


@pytest.mark.parametrize("register_late", [False, True])
@pytest.mark.parametrize("settle_before_rollback", [False, True])
@pytest.mark.parametrize("outcome", ["failure", "success", "interrupted"])
@pytest.mark.parametrize("rollback_fails", [False, True])
async def test_deferred_load_notification_while_rollback_is_pending(
    settings,
    responses,
    sum_model,
    mocker,
    register_late,
    settle_before_rollback,
    outcome,
    rollback_fails,
):
    workers = {pid: Mock(spec=Worker, pid=pid) for pid in (101, 202)}
    dispatcher = Dispatcher(workers, responses)
    primary = WorkerError(
        TimeoutError(), deadline_expired=True, settlement_pending=True
    )
    rollback_error = WorkerError(ValueError("rollback failed"))
    rollback_started = asyncio.Event()
    release_rollback = asyncio.Event()

    async def dispatch(message):
        if message.update_type == ModelUpdateType.Load:
            return DispatchUpdateSettlement(
                [],
                primary_error=primary,
                load_outcome=_LoadOutcome(error=primary, interrupted=True),
                deferred_loads=2,
                deferred_workers={101, 202},
            )
        rollback_started.set()
        await release_rollback.wait()
        return DispatchUpdateSettlement(
            [], primary_error=rollback_error if rollback_fails else None
        )

    mocker.patch.object(
        dispatcher,
        "dispatch_update",
        side_effect=dispatch,
    )
    pool = InferencePool(settings)
    pool._workers.update(workers)
    pool._owned_dispatcher = dispatcher
    message = ModelUpdateMessage(
        update_type=ModelUpdateType.Load, model_settings=sum_model.settings
    )
    rejection = WorkerError(ValueError("deferred rejection"))
    hook = _ModelLoadHook(asyncio.current_task())
    token = _model_load_hook.set(hook)
    observed = []
    async with asyncio.timeout(10):
        try:
            with pytest.raises(WorkerError) as raised:
                await pool._dispatch_owned(message, sum_model)
            assert raised.value is primary
            observe = hook.observer_for(primary)
            assert observe is not None
            if not register_late:
                observe(observed.append)
            if not settle_before_rollback:
                await rollback_started.wait()
            dispatcher._resolve_response(
                ModelLoadSettlementMessage(
                    id=message.id,
                    worker_pid=101,
                    exception=rejection if outcome == "failure" else None,
                    interrupted=outcome == "interrupted",
                )
            )
            if outcome != "failure":
                # Complete the correlation so the non-failure controls reach
                # the pool observer while rollback is still held.
                dispatcher._resolve_response(
                    ModelLoadSettlementMessage(id=message.id, worker_pid=202)
                )
            if register_late:
                observe(observed.append)
            await rollback_started.wait()
            assert len(observed) == (1 if outcome == "failure" else 0)
            assert pool._recovery_task is not None
            assert not pool._recovery_task.done()
            assert set(pool._quarantined_workers) == {101, 202}
            assert not dispatcher.has_ready_workers
            assert (message.id in dispatcher._pending_load_settlements) == (
                outcome == "failure"
            )

            release_rollback.set()
            if rollback_fails:
                with pytest.raises(WorkerError) as rollback:
                    await pool._settle_recovery()
                assert rollback.value is rollback_error
                assert set(pool._quarantined_workers) == {101, 202}
                assert not dispatcher.has_ready_workers
            else:
                await pool._settle_recovery()
                assert not pool._quarantined_workers
                assert dispatcher.has_ready_workers
            assert len(observed) == 1
            assert observed[0].error is (rejection if outcome == "failure" else None)
            assert observed[0].interrupted == (outcome == "interrupted")
            await dispatcher.stop()
            assert len(observed) == 1
        finally:
            release_rollback.set()
            _model_load_hook.reset(token)
            if pool._recovery_task is not None:
                await asyncio.gather(pool._recovery_task, return_exceptions=True)
            await dispatcher.stop()


async def test_worker_rollback_retires_settlement_only_after_exit(
    settings, responses, mocker
):
    worker = Mock(spec=Worker, pid=101, exitcode=None, queues_retired=False)
    pool = InferencePool(settings)
    dispatcher = Dispatcher({101: worker}, responses)
    pool._owned_dispatcher = dispatcher
    observed = []
    dispatcher.register_load_settlement("rollback", observed.append)
    dispatcher.configure_load_settlement("rollback", 1, {101})
    retire = dispatcher.retire_worker_load_settlements

    def retire_after_exit(pid):
        assert worker.exitcode is not None
        retire(pid)

    retirement = mocker.patch.object(
        dispatcher, "retire_worker_load_settlements", side_effect=retire_after_exit
    )
    rejection = WorkerError(ValueError("rejected while stopping"))

    def kill():
        retirement.assert_not_called()
        assert not dispatcher.has_ready_workers
        responses.put(
            ModelLoadSettlementMessage(
                id="rollback", worker_pid=101, exception=rejection
            )
        )
        worker.exitcode = -9

    worker.kill.side_effect = kill
    worker.retire_queues = mocker.AsyncMock()
    try:
        async with asyncio.timeout(10):
            await pool._rollback_worker(worker)
            retirement.assert_called_once_with(101)
            worker.retire_queues.assert_awaited_once()
            assert not pool._closing_workers
            dispatcher.start()
            await dispatcher.stop()
            assert len(observed) == 1
            assert observed[0].error is not None
            assert not observed[0].interrupted
            assert not dispatcher._pending_load_settlements
    finally:
        await dispatcher.stop()


async def test_recover_prepared_uses_dispatch_settlement(sum_model: MLModel, mocker):
    inference_pool = object.__new__(InferencePool)
    captured = {}

    def begin_recovery(dispatch, message, observers=None):
        captured["dispatch"] = dispatch
        captured["message"] = message
        captured["observers"] = observers

    mocker.patch.object(inference_pool, "_begin_recovery", side_effect=begin_recovery)
    message = ModelUpdateMessage(
        update_type=ModelUpdateType.Load,
        model_settings=sum_model.settings,
    )

    inference_pool._recover_prepared(message)

    settlement = captured["dispatch"].result()
    assert isinstance(settlement, DispatchUpdateSettlement)
    assert settlement.successes == []
    assert settlement.primary_error is None
    assert settlement.load_outcome is None
    assert captured["message"] is message
    assert captured["observers"] is None


async def test_interrupted_load_preserves_primary_error_without_failure_marker(
    sum_model: MLModel, mocker
):
    primary = NoWorkersAvailable()
    dispatcher = Mock(
        dispatch_update=mocker.AsyncMock(
            return_value=DispatchUpdateSettlement(
                [], primary_error=primary, load_outcome=_LoadOutcome(interrupted=True)
            )
        )
    )
    inference_pool = object.__new__(InferencePool)
    inference_pool._owned_dispatcher = dispatcher
    mocker.patch.object(inference_pool, "_begin_recovery")
    message = ModelUpdateMessage(
        update_type=ModelUpdateType.Load,
        model_settings=sum_model.settings,
    )

    with pytest.raises(NoWorkersAvailable) as raised:
        await inference_pool._dispatch_owned(message, sum_model)

    assert raised.value is primary
    assert getattr(primary, "_interrupted") is True


async def test_confirmed_worker_failure_overrides_interrupted_primary(
    sum_model: MLModel, mocker
):
    interrupted = WorkerError(TimeoutError(), deadline_expired=True)
    confirmed = WorkerError(ValueError("runtime load failed"))
    dispatcher = Mock(
        dispatch_update=mocker.AsyncMock(
            return_value=DispatchUpdateSettlement(
                [],
                primary_error=interrupted,
                load_outcome=_LoadOutcome(error=confirmed),
            )
        )
    )
    inference_pool = object.__new__(InferencePool)
    inference_pool._owned_dispatcher = dispatcher
    mocker.patch.object(inference_pool, "_begin_recovery")
    message = ModelUpdateMessage(
        update_type=ModelUpdateType.Load,
        model_settings=sum_model.settings,
    )

    with pytest.raises(WorkerError) as raised:
        await inference_pool._dispatch_owned(message, sum_model)

    assert raised.value is interrupted
    assert getattr(interrupted, "_interrupted") is False


async def test_reload_cancellation_settles_and_preserves_pending_state(
    inference_pool: InferencePool, sum_model: MLModel, mocker
):
    dispatch_started = asyncio.Event()
    release_dispatch = asyncio.Event()
    inference_pool._worker_registry.add(sum_model.settings)
    replacement = SumModel(deepcopy(sum_model.settings))

    async def controlled_dispatch(_message):
        dispatch_started.set()
        await release_dispatch.wait()
        return DispatchUpdateSettlement([])

    mocker.patch.object(
        inference_pool._dispatcher,
        "dispatch_update",
        side_effect=controlled_dispatch,
    )
    reload_task = asyncio.create_task(inference_pool.load_model(replacement))
    await dispatch_started.wait()

    reload_task.cancel()
    await asyncio.sleep(0)
    assert not reload_task.done()
    release_dispatch.set()

    await reload_task

    model_key = inference_pool._model_key(replacement.settings)
    assert inference_pool.has_model(sum_model.settings)
    assert inference_pool._pending_reload[model_key] is not None

    await inference_pool.unload_model(replacement)
    assert inference_pool.has_model(sum_model.settings)
    assert model_key not in inference_pool._pending_reload


async def test_unload_model_cancellation_settles_and_clears_tracking(
    inference_pool: InferencePool, sum_model: MLModel, mocker
):
    dispatch_started = asyncio.Event()
    release_dispatch = asyncio.Event()
    inference_pool._worker_registry.add(sum_model.settings)

    async def controlled_dispatch(_message):
        dispatch_started.set()
        await release_dispatch.wait()
        return DispatchUpdateSettlement([])

    mocker.patch.object(
        inference_pool._dispatcher,
        "dispatch_update",
        side_effect=controlled_dispatch,
    )
    unload_task = asyncio.create_task(inference_pool.unload_model(sum_model))
    await dispatch_started.wait()

    unload_task.cancel()
    await asyncio.sleep(0)
    assert not unload_task.done()
    release_dispatch.set()

    await unload_task

    assert inference_pool.empty()


async def test_failed_reload_preserves_committed_model_for_rollback(
    inference_pool: InferencePool, sum_model: MLModel, mocker
):
    inference_pool._worker_registry.add(sum_model.settings)
    replacement = SumModel(deepcopy(sum_model.settings))
    dispatch = mocker.patch.object(
        inference_pool._dispatcher,
        "dispatch_update",
        side_effect=[
            DispatchUpdateSettlement(
                [], primary_error=RuntimeError("replacement load failed")
            ),
            DispatchUpdateSettlement([]),
        ],
    )

    with pytest.raises(RuntimeError, match="replacement load failed"):
        await inference_pool.load_model(replacement)

    model_key = inference_pool._model_key(replacement.settings)
    assert inference_pool.has_model(sum_model.settings)
    assert model_key not in inference_pool._pending_reload

    dispatch.side_effect = None
    dispatch.return_value = DispatchUpdateSettlement([])
    await inference_pool.unload_model(replacement)

    assert inference_pool.has_model(sum_model.settings)
    assert model_key not in inference_pool._pending_reload
