"""Memory reservations across real worker pools, rollback and replacement."""

import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path

import pytest

from mlserver.errors import ModelLoadError, ModelUnloadError, ModelValidationError
from mlserver.model import MLModel
from mlserver.parallel.errors import WorkerError
from mlserver.parallel.messages import ModelUpdateType
from mlserver.server import MLServer
from mlserver.settings import ModelMemoryEstimate, Settings
from tests_support.workers import kill_between_response_writes

from ..utils import wait_for_event_or_task

pytestmark = pytest.mark.usefixtures("restore_start_method", "prometheus_registry")


def _memory(settings, name, resident=40, temporary=20, group=None):
    result = settings.model_copy(deep=True)
    result.name = name
    result.max_batch_size = 0
    result.parameters.inference_pool_gid = group
    result.parameters.memory_requirements = {
        "host": ModelMemoryEstimate(
            resident_bytes=resident,
            preparation_bytes=temporary,
            execution_bytes=5,
            margin_bytes=5,
        )
    }
    return result


@asynccontextmanager
async def _server(tmp_path, workers=2, budget=250, transport="queue", overhead=0):
    server = MLServer(
        Settings(
            parallel_workers=workers,
            parallel_inference_transport=transport,
            model_memory_budgets={"host": budget},
            model_memory_worker_overhead={"host": overhead},
            metrics_endpoint=None,
            environments_dir=str(tmp_path / "env"),
            metrics_dir=str(tmp_path / "metrics"),
        )
    )
    try:
        yield server
    finally:
        pools = server._inference_pool_registry
        owners = [
            pools._default_pool,
            *pools._pools.values(),
            *pools._failed_pools.values(),
        ]
        workers = {
            worker
            for pool in owners
            if pool is not None
            for worker in [
                *pool._workers.values(),
                *pool._starting_workers.values(),
                *pool._closing_workers.values(),
            ]
        }
        await server.stop()
        assert all(
            worker.exitcode is not None and worker.queues_retired for worker in workers
        )


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("transport", ["queue", "zmq"])
async def test_pools_share_budget_and_charge_each_replica_once(
    tmp_path, sum_model_settings, inference_request, workers, transport
):
    async with _server(
        tmp_path, workers=workers, budget=100 * workers, transport=transport
    ) as server:
        registry = server._model_registry
        first = _memory(sum_model_settings, "a")
        second = _memory(sum_model_settings, "b", group="b")
        a = await registry.load(first)
        assert server._model_capacity.snapshot()["host"].resident == 50 * workers
        try:
            default = server._inference_pool_registry._default_pool
            before = set(default._workers)
            with pytest.raises(ModelLoadError, match="No unused worker"):
                await default._start_worker()
            assert set(default._workers) == before
            with pytest.raises(ModelLoadError, match="capacity exhausted"):
                await registry.load(second)
            response = await a.predict(inference_request)
            assert response.outputs[0].data.root == [6]
            assert await registry.get_model(first.name) is a and a.ready
            assert server._model_capacity.snapshot()["host"].reserved == 50 * workers
            await registry.unload(first.name)
            b = await registry.load(second)
            assert (await b.predict(inference_request)).outputs[0].data.root == [6]
            pools = server._inference_pool_registry
            assert (
                pools._default_pool._model_capacity is pools._pools["b"]._model_capacity
            )
        finally:
            for name in list(registry._models):
                await registry.unload(name)
        assert server._model_capacity.snapshot()["host"].reserved == 0


@pytest.mark.parametrize("transport", ["queue", "zmq"])
async def test_parallel_replacement_holds_old_charge_until_worker_unload_ack(
    tmp_path, sum_model_settings, inference_request, monkeypatch, transport
):
    async with _server(tmp_path, workers=1, budget=150, transport=transport) as server:
        registry = server._model_registry
        settings = _memory(sum_model_settings, "a")
        old = await registry.load(settings)
        pool = server._inference_pool_registry._default_pool
        original = pool._dispatch_owned
        cleaning, release = asyncio.Event(), asyncio.Event()

        async def held(message, candidate=None, **kwargs):
            if message.update_type.name == "Unload":
                cleaning.set()
                await release.wait()
            return await original(message, candidate, **kwargs)

        monkeypatch.setattr(pool, "_dispatch_owned", held)
        load = asyncio.create_task(registry.load(settings))
        try:
            await asyncio.wait_for(cleaning.wait(), 10)
            new = await registry.get_model("a")
            assert new is not old
            assert server._model_capacity.snapshot()["host"].resident == 100
            with pytest.raises(ModelLoadError, match="capacity exhausted"):
                await registry.load(_memory(sum_model_settings, "b", group="b"))
            release.set()
            await asyncio.wait_for(load, 10)
            assert server._model_capacity.snapshot()["host"].resident == 50
            assert (await new.predict(inference_request)).outputs[0].data.root == [6]
        finally:
            release.set()
            await asyncio.gather(load, return_exceptions=True)
            for name in list(registry._models):
                await registry.unload(name)


async def _allocate_worker_resource(model):
    """Fault hooks allocate a real descriptor owned by this exact candidate."""
    extra = model.settings.parameters.extra or {}
    if "capacity_control" not in extra:
        return model
    folder = Path(extra["capacity_control"])
    model._capacity_test_descriptor = os.open(os.devnull, os.O_RDONLY)
    (folder / f"{os.getpid()}-allocated").touch()
    if (folder / "fail-load").read_text() == str(os.getpid()):
        raise ValueError("selected worker rejected load")
    return model


async def _release_worker_resource(model):
    extra = model.settings.parameters.extra or {}
    if "capacity_control" not in extra:
        return model
    folder = Path(extra["capacity_control"])
    marker = folder / "fail-unload"
    if marker.exists() and marker.read_text() == str(os.getpid()):
        raise RuntimeError("selected worker cleanup failed")
    descriptor = getattr(model, "_capacity_test_descriptor", None)
    if descriptor is not None:
        os.close(descriptor)
        del model._capacity_test_descriptor
        (folder / f"{os.getpid()}-closed").touch()
    return model


@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_partial_worker_load_keeps_failed_cleanup_charged(
    tmp_path, sum_model_settings, inference_request, cleanup_fails
):
    server = MLServer(
        Settings(
            parallel_workers=2,
            metrics_endpoint=None,
            model_memory_budgets={"host": 250},
            environments_dir=str(tmp_path / "env"),
            metrics_dir=str(tmp_path / "metrics"),
        )
    )
    pools = server._inference_pool_registry
    pools._on_worker_load = [_allocate_worker_resource]
    pools._on_worker_unload = [_release_worker_resource]
    pools._default_pool._on_worker_load = [_allocate_worker_resource]
    pools._default_pool._on_worker_unload = [_release_worker_resource]
    pool = pools._default_pool
    registry = server._model_registry
    try:
        a = await registry.load(_memory(sum_model_settings, "a"))
        failing_pid = next(iter(pool._workers))
        (tmp_path / "fail-load").write_text(str(failing_pid))
        if cleanup_fails:
            (tmp_path / "fail-unload").write_text(str(failing_pid))
        failing = _memory(sum_model_settings, "b")
        failing.parameters.extra = {"capacity_control": str(tmp_path)}
        with pytest.raises((ModelLoadError, WorkerError)):
            await registry.load(failing)
        if cleanup_fails:
            with pytest.raises(WorkerError):
                await asyncio.wait_for(pool._settle_recovery(), 10)
            assert server._model_capacity.snapshot()["host"].reserved == 240
            assert not pool._dispatcher.has_ready_workers
            with pytest.raises(ModelLoadError, match="capacity exhausted"):
                await registry.load(_memory(sum_model_settings, "c", group="c"))
        else:
            await asyncio.wait_for(pool._settle_recovery(), 10)
            assert server._model_capacity.snapshot()["host"].reserved == 100
            assert (await a.predict(inference_request)).outputs[0].data.root == [6]
            for pid in pool._workers:
                assert (tmp_path / f"{pid}-closed").exists()
        assert pool.has_model(a.settings)
    finally:
        (tmp_path / "fail-unload").unlink(missing_ok=True)
        if cleanup_fails:
            # Failed pool close still reports its retained rollback error;
            # process exit closes the child's descriptor even in this control.
            with pytest.raises(WorkerError):
                await server.stop()
            assert all(
                worker.exitcode is not None for worker in pool._closing_workers.values()
            )
        else:
            await server.stop()


@pytest.mark.parametrize("transport", ["queue", "zmq"])
@pytest.mark.parametrize("overhead", [0, 10])
async def test_worker_recovery_requires_temporary_headroom_before_spawn(
    tmp_path, sum_model_settings, inference_request, caplog, transport, overhead
):
    async with _server(
        tmp_path, budget=150 + 4 * overhead, transport=transport, overhead=overhead
    ) as server:
        registry = server._model_registry
        a = await registry.load(_memory(sum_model_settings, "a"))
        # Two 20-byte resident copies plus 100 resident bytes in the default pool.
        other = _memory(
            sum_model_settings, "other", resident=10, temporary=0, group="other"
        )
        await registry.load(other)
        assert server._model_capacity.snapshot()["host"].resident == 140
        pool = server._inference_pool_registry._default_pool
        killed = next(iter(pool._workers.values()))
        await kill_between_response_writes(killed, pool._responses)
        async with asyncio.timeout(20):
            while "waiting for model memory capacity" not in caplog.text:
                await asyncio.sleep(0.01)
        assert "capacity exhausted" in caplog.text
        assert len(pool._workers) == 1 and not pool._starting_workers
        assert server._model_capacity.snapshot()["host"].reserved == 140 + 3 * overhead
        assert (await a.predict(inference_request)).outputs[0].data.root == [6]
        await registry.unload(other.name)
        async with asyncio.timeout(20):
            while len(pool._workers) != 2 or set(pool._workers) != set(
                pool._dispatcher._ready_workers
            ):
                await asyncio.sleep(0.01)
        assert set(pool._workers) == set(pool._dispatcher._ready_workers)
        assert server._model_capacity.snapshot()["host"].resident == 100
        assert server._model_capacity.snapshot()["host"].recovery == 0
        assert server._model_capacity.snapshot()["host"].worker == 2 * overhead
        assert (await a.predict(inference_request)).outputs[0].data.root == [6]


@pytest.mark.parametrize("transport", ["queue", "zmq"])
async def test_single_worker_recovery_retries_after_capacity_release(
    tmp_path, sum_model_settings, inference_request, caplog, transport
):
    async with _server(tmp_path, workers=1, budget=80, transport=transport) as server:
        registry = server._model_registry
        a = await registry.load(_memory(sum_model_settings, "a"))
        await registry.load(
            _memory(
                sum_model_settings, "other", resident=10, temporary=0, group="other"
            )
        )
        pool = server._inference_pool_registry._default_pool
        killed = next(iter(pool._workers.values()))
        await kill_between_response_writes(killed, pool._responses)
        async with asyncio.timeout(20):
            while "waiting for model memory capacity" not in caplog.text:
                await asyncio.sleep(0.01)
        assert not pool._workers
        await registry.unload("other")
        async with asyncio.timeout(20):
            while len(pool._workers) != 1 or set(pool._workers) != set(
                pool._dispatcher._ready_workers
            ):
                await asyncio.sleep(0.01)
        assert (await a.predict(inference_request)).outputs[0].data.root == [6]


@pytest.mark.parametrize("retirement_fails", [False, True])
@pytest.mark.parametrize("overhead", [0, 10])
async def test_failed_replay_keeps_recovery_memory_until_confirmed_retirement(
    tmp_path, sum_model_settings, monkeypatch, retirement_fails, overhead
):
    async with _server(
        tmp_path, budget=150 + 2 * overhead, overhead=overhead
    ) as server:
        await server._model_registry.load(_memory(sum_model_settings, "a"))
        pool = server._inference_pool_registry._default_pool
        replay = pool._replay_worker
        rollback = pool._rollback_worker
        entered, release = asyncio.Event(), asyncio.Event()
        replacements = []
        original_retire = []

        async def fail_replay(worker):
            raise RuntimeError("controlled replay failure")

        async def fail_retirement(_timeout):
            raise RuntimeError("controlled queue retirement failure")

        async def hold_rollback(worker):
            replacements.append(worker)
            original_retire.append(worker.retire_queues)
            if retirement_fails:
                monkeypatch.setattr(worker, "retire_queues", fail_retirement)
            entered.set()
            await release.wait()
            await rollback(worker)

        monkeypatch.setattr(pool, "_replay_worker", fail_replay)
        monkeypatch.setattr(pool, "_rollback_worker", hold_rollback)
        killed = next(iter(pool._workers.values()))
        try:
            await kill_between_response_writes(killed, pool._responses)
            await asyncio.wait_for(entered.wait(), 20)
            assert server._model_capacity.snapshot()["host"].recovery == 20 + overhead
            replacement = replacements[0]
            assert replacement.exitcode is None
            assert replacement.pid not in pool._dispatcher._ready_workers
            with pytest.raises(ModelLoadError, match="capacity exhausted"):
                await server._model_registry.load(
                    _memory(sum_model_settings, "b", group="b")
                )
            release.set()
            async with asyncio.timeout(10):
                while pool._restart_tasks:
                    await asyncio.sleep(0.01)
            assert replacement.exitcode is not None
            assert server._model_capacity.snapshot()["host"].recovery == (
                20 + overhead if retirement_fails else 0
            )
            if retirement_fails:
                assert replacement in pool._worker_reservations
                assert id(replacement) in pool._closing_workers
            else:
                assert replacement not in pool._worker_reservations
        finally:
            release.set()
            monkeypatch.setattr(pool, "_replay_worker", replay)
            monkeypatch.setattr(pool, "_rollback_worker", rollback)
            for worker, retire in zip(replacements, original_retire):
                monkeypatch.setattr(worker, "retire_queues", retire)
    assert server._model_capacity.snapshot()["host"].reserved == 0


async def test_worker_overhead_survives_empty_catalog_until_process_retirement(
    tmp_path, sum_model_settings
):
    async with _server(tmp_path, budget=200, overhead=20) as server:
        pools = server._inference_pool_registry
        await pools.start()
        assert server._model_capacity.snapshot()["host"].worker == 40
        registry = server._model_registry
        model = await registry.load(_memory(sum_model_settings, "a"))
        assert server._model_capacity.snapshot()["host"].reserved == 140
        await registry.unload(model.name)
        assert server._model_capacity.snapshot()["host"].resident == 0
        assert server._model_capacity.snapshot()["host"].worker == 40
    assert server._model_capacity.snapshot()["host"].reserved == 0


@pytest.mark.parametrize("transport", ["queue", "zmq"])
@pytest.mark.parametrize("underlying", [False, True])
async def test_reused_pool_candidate_does_not_retire_the_active_owner(
    tmp_path, sum_model_settings, inference_request, transport, underlying
):
    async with _server(tmp_path, workers=1, budget=100, transport=transport) as server:
        registry = server._model_registry
        model = await registry.load(_memory(sum_model_settings, "a"))
        pool = server._inference_pool_registry._default_pool
        candidate = model._model if underlying else model
        reservation = model._memory_reservation
        with pytest.raises(ModelValidationError, match="fresh candidate"):
            await pool.load_model(candidate)
        assert model not in pool._retired_models
        assert candidate not in pool._retired_models
        assert model._memory_reservation is reservation
        assert server._model_capacity.snapshot()["host"].resident == 50
        assert (await model.predict(inference_request)).outputs[0].data.root == [6]
        await registry.unload(model.name)
        assert not pool.has_model(model.settings)
        assert server._model_capacity.snapshot()["host"].reserved == 0
        with pytest.raises(WorkerError):
            await model._send("predict", inference_request)


@pytest.mark.parametrize("transport", ["queue", "zmq"])
@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_rejected_frontend_wrapper_preserves_confirmed_worker_model(
    tmp_path,
    sum_model_settings,
    inference_request,
    transport,
    cleanup_fails,
    monkeypatch,
):
    descriptors = []
    fail_cleanup = cleanup_fails
    try:
        async with _server(tmp_path, transport=transport) as server:
            registry = server._model_registry
            settings = _memory(sum_model_settings, "a")
            old = await registry.load(settings)
            pool = server._inference_pool_registry._default_pool
            entered, release = asyncio.Event(), asyncio.Event()
            dispatch_update = pool._dispatcher.dispatch_update

            async def hold_rollback(message):
                if message.update_type == ModelUpdateType.Unload and message.rollback:
                    entered.set()
                    await release.wait()
                return await dispatch_update(message)

            monkeypatch.setattr(pool._dispatcher, "dispatch_update", hold_rollback)

            async def wrap(model):
                wrapped = MLModel(model.settings.model_copy(deep=True))
                wrapped.settings.parameters.memory_requirements.clear()
                descriptor = os.open(os.devnull, os.O_RDONLY)
                descriptors.append(descriptor)

                async def unload():
                    if fail_cleanup:
                        raise RuntimeError("wrapper cleanup failed")
                    os.close(descriptor)
                    descriptors.remove(descriptor)
                    return True

                wrapped.unload = unload
                return wrapped

            registry._on_model_load.append(wrap)
            loading = asyncio.create_task(registry.load(settings))
            try:
                await wait_for_event_or_task(entered, loading)
                assert not loading.done()
                assert len(descriptors) == 1
                os.fstat(descriptors[0])
                assert server._model_capacity.snapshot()["host"].reserved == 240
                release.set()
                error_type = ModelLoadError if cleanup_fails else ModelValidationError
                with pytest.raises(error_type):
                    await loading
            finally:
                release.set()
                fail_cleanup = False
                await asyncio.gather(loading, return_exceptions=True)
            if cleanup_fails:
                assert len(descriptors) == 1
                os.fstat(descriptors[0])
                assert server._model_capacity.snapshot()["host"].reserved == 240
            else:
                assert not descriptors
            assert await registry.get_model(old.name) is old and old.ready
            assert pool.has_model(old.settings)
            assert not pool._staged and pool._recovery_task is None
            assert server._model_capacity.snapshot()["host"].resident == 100
            assert (await old.predict(inference_request)).outputs[0].data.root == [6]
            await registry.unload(old.name)
            assert not descriptors
            assert server._model_capacity.snapshot()["host"].reserved == 0
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


@pytest.mark.parametrize("transport", ["queue", "zmq"])
async def test_frontend_unload_hook_keeps_charge_after_native_cleanup(
    tmp_path, sum_model_settings, transport
):
    descriptors = []
    fail_cleanup = True
    try:
        async with _server(tmp_path, transport=transport) as server:
            registry = server._model_registry

            async def acquire(model):
                descriptors.append(os.open(os.devnull, os.O_RDONLY))
                return model

            async def cleanup(model):
                if fail_cleanup:
                    raise RuntimeError("frontend cleanup failed")
                for descriptor in descriptors:
                    os.close(descriptor)
                descriptors.clear()
                return model

            registry._on_model_load.append(acquire)
            registry._on_model_unload.append(cleanup)
            model = await registry.load(_memory(sum_model_settings, "a"))
            try:
                with pytest.raises(ModelUnloadError):
                    await registry.unload(model.name)
                pool = server._inference_pool_registry._default_pool
                assert not pool.has_model(model.settings)
                assert model in registry._models[model.name]._cleanup_tasks
                assert server._model_capacity.snapshot()["host"].reserved == 100
                os.fstat(descriptors[0])
            finally:
                fail_cleanup = False
                await registry.unload(model.name)
            assert not descriptors
            assert server._model_capacity.snapshot()["host"].reserved == 0
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


@pytest.mark.parametrize("transport", ["queue", "zmq"])
@pytest.mark.parametrize("foreign", [False, True])
async def test_unload_wrapper_preserves_the_native_cleanup_owner(
    tmp_path, sum_model_settings, inference_request, transport, foreign
):
    async with _server(tmp_path, transport=transport) as server:
        registry = server._model_registry
        model = await registry.load(_memory(sum_model_settings, "a"))
        other = (
            await registry.load(_memory(sum_model_settings, "b")) if foreign else None
        )
        pool = server._inference_pool_registry._default_pool

        async def wrap(unloading):
            if foreign:
                return other
            return MLModel(unloading.settings.model_copy(deep=True))

        registry._on_model_unload.insert(0, wrap)
        try:
            if foreign:
                with pytest.raises(ModelUnloadError):
                    await registry.unload(model.name)
                assert model in registry._models[model.name]._cleanup_tasks
                assert server._model_capacity.snapshot()["host"].resident == 200
                assert pool.has_model(other.settings)
                assert (await other.predict(inference_request)).outputs[
                    0
                ].data.root == [6]
            else:
                await registry.unload(model.name)
                assert server._model_capacity.snapshot()["host"].reserved == 0
            assert not pool.has_model(model.settings)
            with pytest.raises(WorkerError):
                await model._send("predict", inference_request)
        finally:
            registry._on_model_unload.remove(wrap)
            for name in list(registry._models):
                await registry.unload(name)
        assert server._model_capacity.snapshot()["host"].reserved == 0


@pytest.mark.parametrize("transport", ["queue", "zmq"])
async def test_unowned_pool_unload_preserves_the_active_model(
    tmp_path, sum_model_settings, inference_request, transport
):
    async with _server(tmp_path, transport=transport) as server:
        registry = server._model_registry
        model = await registry.load(_memory(sum_model_settings, "a"))
        pool = server._inference_pool_registry._default_pool
        unowned = MLModel(model.settings.model_copy(deep=True))
        with pytest.raises(ModelValidationError, match="reservation owner"):
            await pool.unload_model(unowned)
        assert pool.has_model(model.settings)
        assert server._model_capacity.snapshot()["host"].resident == 100
        assert (await model.predict(inference_request)).outputs[0].data.root == [6]
        await registry.unload(model.name)
        assert server._model_capacity.snapshot()["host"].reserved == 0


async def test_unfunded_worker_group_rejects_before_spawning(tmp_path, monkeypatch):
    from unittest.mock import Mock

    spawn = Mock(side_effect=AssertionError("Unfunded worker was spawned"))
    monkeypatch.setattr("mlserver.parallel.pool._spawn_worker", spawn)
    async with _server(tmp_path, budget=100, overhead=60) as server:
        with pytest.raises(ModelLoadError, match="capacity exhausted"):
            await server._inference_pool_registry.start()
        spawn.assert_not_called()
        assert server._model_capacity.snapshot()["host"].reserved == 0
