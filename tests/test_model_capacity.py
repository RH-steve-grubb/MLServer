"""Native model memory promises follow exact preparation and cleanup owners."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from collections import UserDict
import gc
import os
from threading import Barrier, Event, Lock
from unittest.mock import AsyncMock
import weakref

import pytest

from mlserver.errors import (
    ModelDraining,
    ModelLoadError,
    ModelUnloadError,
    ModelValidationError,
)
from mlserver.inference_lifetime import own_inference_task
from mlserver.model_capacity import ModelCapacity
from mlserver import preparation
from mlserver.registry import MultiModelRegistry
from mlserver.server import MLServer
from mlserver.settings import (
    ModelMemoryEstimate,
    ModelParameters,
    ModelSettings,
    Settings,
)

from .fixtures import SumModel
from .utils import make_native_settings, wait_for_event_or_task, wait_for_startup


def _settings(name="a", resident=40, preparation=20, execution=5, margin=5):
    return ModelSettings(
        name=name,
        implementation=SumModel,
        inputs=[
            {
                "name": "input-0",
                "datatype": "INT32",
                "shape": [-1, 3],
                "parameters": {"content_type": "np"},
            }
        ],
        parameters=ModelParameters(
            version="1",
            memory_requirements={
                "host": ModelMemoryEstimate(
                    resident_bytes=resident,
                    preparation_bytes=preparation,
                    execution_bytes=execution,
                    margin_bytes=margin,
                )
            },
        ),
    )


def _runtime_finalizing_model(settings, finalize):
    model = SumModel(settings)

    async def load():
        finalize(model.settings)
        return True

    model.load = load
    return model


@pytest.mark.parametrize("amount", [0, -1, True, 1.5, "100"])
def test_memory_budgets_require_positive_integer_bytes(amount):
    with pytest.raises(ValueError):
        Settings(model_memory_budgets={"host": amount})


@pytest.mark.parametrize(
    "field", ["resident_bytes", "preparation_bytes", "execution_bytes", "margin_bytes"]
)
def test_memory_estimates_reject_invalid_units(field):
    estimate = _settings().parameters.memory_requirements["host"].model_dump()
    estimate[field] = -1
    with pytest.raises(ValueError):
        ModelMemoryEstimate(**estimate)
    estimate[field] = True
    with pytest.raises(ValueError):
        ModelMemoryEstimate(**estimate)


@pytest.mark.parametrize(
    "field, value",
    [
        ("resident_bytes", -1),
        ("preparation_bytes", -1),
        ("execution_bytes", -1),
        ("margin_bytes", -1),
    ],
)
def test_capacity_rejects_programmatic_invalid_estimates(field, value):
    settings = _settings()
    estimate = settings.parameters.memory_requirements["host"]
    settings.parameters.memory_requirements["host"] = estimate.model_copy(
        update={field: value}
    )
    with pytest.raises(ModelValidationError, match="Invalid model memory estimate"):
        ModelCapacity({"host": 100}).reserve(settings)


@pytest.mark.parametrize(
    "field, value",
    [
        ("model_memory_budgets", UserDict({"host": True})),
        ("model_memory_budgets", UserDict({"host": "100"})),
        ("model_memory_worker_overhead", UserDict({"host": True})),
        ("model_memory_worker_overhead", UserDict({"host": "100"})),
    ],
)
def test_memory_settings_validate_mapping_values(field, value):
    with pytest.raises(ValueError):
        Settings(**{field: value})


def test_budget_environment_and_disabled_compatibility(monkeypatch):
    monkeypatch.setenv("MLSERVER_MODEL_MEMORY_BUDGETS", '{"host":100}')
    assert Settings().model_memory_budgets == {"host": 100}
    capacity = ModelCapacity({})
    assert (
        capacity.reserve(ModelSettings(name="legacy", implementation=SumModel)) is None
    )
    legacy = ModelSettings(
        name="legacy",
        implementation=SumModel,
        parameters=ModelParameters(memory_requirements="auto"),
    )
    assert legacy.parameters.memory_requirements == "auto"
    assert capacity.reserve(legacy) is None
    assert capacity.snapshot() == {}


def test_multi_resource_rejection_is_atomic_and_generation_release_is_idempotent():
    capacity = ModelCapacity({"host": 100, "gpu-allocation": 10})
    settings = _settings()
    settings.parameters.memory_requirements["gpu-allocation"] = ModelMemoryEstimate(
        resident_bytes=11, preparation_bytes=0, execution_bytes=0, margin_bytes=0
    )
    with pytest.raises(ModelLoadError, match="gpu-allocation"):
        capacity.reserve(settings)
    assert all(usage.reserved == 0 for usage in capacity.snapshot().values())
    old = capacity.reserve(_settings())
    old.activate()
    assert capacity.snapshot()["host"].resident == 50
    old.release()
    new = capacity.reserve(_settings())
    old.release()
    old.activate()
    assert capacity.snapshot()["host"].preparing == 70
    new.activate()
    new.activate()
    assert capacity.snapshot()["host"].resident == 50
    new.release()
    assert capacity.snapshot()["host"].reserved == 0


def test_competing_pools_cannot_spend_one_allocation_twice():
    capacity = ModelCapacity({"host": 100})
    gate = Barrier(2, timeout=5)

    def reserve(pool):
        gate.wait()
        try:
            return capacity.reserve(_settings(pool), pool=pool)
        except ModelLoadError:
            return None

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(reserve, ("pool-a", "pool-b")))
    try:
        assert sum(result is not None for result in results) == 1
        assert capacity.snapshot()["host"].reserved == 70
    finally:
        for result in results:
            if result is not None:
                result.release()


def test_host_and_device_charges_change_phase_together():
    capacity = ModelCapacity({"host": 140, "gpu-uuid": 140})
    settings = _settings()
    settings.parameters.memory_requirements["gpu-uuid"] = (
        settings.parameters.memory_requirements["host"]
    )
    lease = capacity.reserve(settings, replicas=2)
    try:
        assert {usage.preparing for usage in capacity.snapshot().values()} == {140}
        lease.activate()
        assert {usage.resident for usage in capacity.snapshot().values()} == {100}
    finally:
        lease.release()
    assert {usage.reserved for usage in capacity.snapshot().values()} == {0}


def test_abandoned_reservation_stays_charged_until_explicit_release():
    capacity = ModelCapacity({"host": 100})

    def abandon():
        lease = capacity.reserve(_settings())
        return weakref.ref(lease)

    reference = abandon()
    gc.collect()
    try:
        assert reference() is not None
        with pytest.raises(ModelLoadError, match="capacity exhausted"):
            capacity.reserve(_settings("b"))
        assert capacity.snapshot()["host"].preparing == 70
    finally:
        if reference() is not None:
            reference().release()
    assert capacity.snapshot()["host"].reserved == 0


def test_worker_overhead_and_replay_are_atomically_reserved_and_settle_separately():
    capacity = ModelCapacity({"host": 200})
    workers = capacity.reserve_workers({"host": 10}, 1, "pool")
    model = capacity.reserve(_settings(), replicas=2)
    model.activate()
    recovery = capacity.reserve_recovery([_settings()], "pool", {"host": 10})
    try:
        usage = capacity.snapshot()["host"]
        assert (usage.worker, usage.resident, usage.recovery) == (10, 100, 30)
        recovery.finish_recovery()
        recovery.finish_recovery()
        assert capacity.snapshot()["host"].worker == 20
        assert capacity.snapshot()["host"].recovery == 0
        model.release()
        assert capacity.snapshot()["host"].reserved == 20
    finally:
        model.release()
        recovery.release()
        for worker in workers:
            worker.release()
    assert capacity.snapshot()["host"].reserved == 0


def test_worker_group_failure_cannot_leave_partial_memory_promises():
    capacity = ModelCapacity({"host": 100, "device": 10})
    with pytest.raises(ModelLoadError):
        capacity.reserve_workers({"host": 20, "device": 6}, 2, "pool")
    assert all(usage.reserved == 0 for usage in capacity.snapshot().values())


@pytest.mark.parametrize("registry_owned", [False, True])
def test_pool_claim_checks_scope_and_rejects_a_second_consumer(registry_owned):
    capacity = ModelCapacity({"host": 200})
    reservation = capacity.reserve(
        _settings(), replicas=2, registry_owned=registry_owned
    )
    owner = object()
    try:
        with pytest.raises(ModelValidationError, match="allocation scope"):
            reservation.claim_for_pool(ModelCapacity({"host": 200}), 2, owner)
        with pytest.raises(ModelValidationError, match="allocation scope"):
            reservation.claim_for_pool(capacity, 1, owner)
        reservation.claim_for_pool(capacity, 2, owner)
        with pytest.raises(ModelValidationError, match="fresh candidate"):
            reservation.claim_for_pool(capacity, 2, object())
        assert reservation._pool_owner is owner
        assert capacity.snapshot()["host"].preparing == 140
        reservation.release_from_pool(object())
        assert capacity.snapshot()["host"].preparing == 140
        reservation.release_from_pool(owner)
        assert reservation._pool_owner is None
        assert capacity.snapshot()["host"].preparing == (140 if registry_owned else 0)
        with pytest.raises(ModelValidationError, match="fresh candidate"):
            reservation.claim_for_pool(capacity, 2, owner)
    finally:
        reservation.release()
    assert capacity.snapshot()["host"].reserved == 0
    assert reservation._pool_owner is None


@pytest.mark.parametrize("cleanup_pending", [False, True])
def test_pool_retirement_respects_pending_registry_cleanup(cleanup_pending):
    capacity = ModelCapacity({"host": 200})
    reservation = capacity.reserve(_settings(), registry_owned=True)
    owner = object()
    try:
        reservation.claim_for_pool(capacity, 1, owner)
        reservation.activate()
        if cleanup_pending:
            reservation.retain_for_registry_cleanup()
        reservation.release_from_pool(owner)
        assert capacity.snapshot()["host"].resident == (50 if cleanup_pending else 0)
        assert reservation._pool_owner is None
    finally:
        reservation.release()
    assert capacity.snapshot()["host"].reserved == 0


@pytest.mark.parametrize(
    "overhead", [{"host": -1}, {"host": True}, {"host": "1"}, {"unknown": 1}]
)
def test_worker_overhead_configuration_is_explicit_and_validated(overhead):
    with pytest.raises(ValueError):
        Settings(
            model_memory_budgets={"host": 100}, model_memory_worker_overhead=overhead
        )


@pytest.mark.parametrize("cancelled", [False, True])
async def test_constructor_failure_returns_unspent_memory(cancelled):
    capacity = ModelCapacity({"host": 100})
    error = asyncio.CancelledError() if cancelled else ValueError("constructor failed")

    def initialise(settings):
        assert capacity.snapshot()["host"].preparing == 70
        raise error

    registry = MultiModelRegistry(model_capacity=capacity, model_initialiser=initialise)
    with pytest.raises(type(error)):
        await registry.load(_settings())
    assert capacity.snapshot()["host"].reserved == 0


async def test_hook_cannot_change_reserved_costs_or_displace_ready_model():
    capacity = ModelCapacity({"host": 200})
    hooks = []
    registry = MultiModelRegistry(model_capacity=capacity, on_model_load=hooks)
    old = await registry.load(_settings())

    async def change_costs(model):
        estimate = model.settings.parameters.memory_requirements["host"]
        model.settings.parameters.memory_requirements["host"] = estimate.model_copy(
            update={"resident_bytes": 41}
        )
        return model

    hooks.append(change_costs)
    try:
        with pytest.raises(ModelValidationError, match="cannot change reserved"):
            await registry.load(_settings())
        assert await registry.get_model(old.name) is old and old.ready
        assert old.settings.parameters.memory_requirements["host"].resident_bytes == 40
        assert capacity.snapshot()["host"].resident == 50
    finally:
        await registry.unload(old.name)


@pytest.mark.parametrize("invalid", ["missing", "changed"])
@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_rejected_hook_wrapper_retains_cleanup_and_memory(
    inference_request, invalid, cleanup_fails
):
    capacity = ModelCapacity({"host": 200})
    hooks = []
    registry = MultiModelRegistry(model_capacity=capacity, on_model_load=hooks)
    old = await registry.load(_settings())
    descriptors = []
    references = []
    fail_cleanup = cleanup_fails

    async def wrap(model):
        settings = model.settings.model_copy(deep=True)
        if invalid == "missing":
            settings.parameters.memory_requirements.clear()
        else:
            settings.parameters.memory_requirements["host"] = (
                settings.parameters.memory_requirements["host"].model_copy(
                    update={"resident_bytes": 41}
                )
            )
        wrapped = SumModel(settings)
        descriptor = os.open(os.devnull, os.O_RDONLY)
        descriptors.append(descriptor)

        async def unload():
            if fail_cleanup:
                raise RuntimeError("wrapper cleanup failed")
            os.close(descriptor)
            descriptors.remove(descriptor)
            return True

        wrapped.unload = unload
        references.append(weakref.ref(wrapped))
        return wrapped

    hooks.append(wrap)
    try:
        error_type = ModelLoadError if cleanup_fails else ModelValidationError
        with pytest.raises(error_type):
            await registry.load(_settings())
        assert await registry.get_model(old.name) is old and old.ready
        if cleanup_fails:
            assert references[0]() in registry._models[old.name]._cleanup_tasks
            assert capacity.snapshot()["host"].reserved == 120
            os.fstat(descriptors[0])
            fail_cleanup = False
        else:
            assert not descriptors
            assert capacity.snapshot()["host"].reserved == 50
            assert (await old.predict(inference_request)).outputs[0].data.root == [6]
        await registry.unload(old.name)
        assert not descriptors
        assert capacity.snapshot()["host"].reserved == 0
    finally:
        fail_cleanup = False
        try:
            for name in list(registry._models):
                await registry.unload(name)
        finally:
            for descriptor in descriptors:
                os.close(descriptor)


@pytest.mark.parametrize("invalid", ["missing", "unknown"])
async def test_invalid_requirements_reject_before_model_construction(invalid):
    settings = _settings()
    if invalid == "missing":
        settings.parameters.memory_requirements.clear()
    capacity = ModelCapacity({"other" if invalid == "unknown" else "host": 100})
    constructed = []

    def initialise(settings):
        constructed.append(settings)
        return SumModel(settings)

    registry = MultiModelRegistry(model_initialiser=initialise, model_capacity=capacity)
    with pytest.raises(ModelValidationError):
        await registry.load(settings)
    assert not constructed
    assert not any(usage.reserved for usage in capacity.snapshot().values())


@pytest.mark.parametrize("interruption", ["cancel", "timeout"])
@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_interrupted_load_retains_exact_native_resources_and_capacity(
    monkeypatch, interruption, cleanup_fails
):
    capacity = ModelCapacity({"host": 100})
    entered, release, cleaning, finish = (asyncio.Event() for _ in range(4))
    descriptors = []
    candidate = SumModel(_settings())

    async def prepare():
        descriptors.append(os.open(os.devnull, os.O_RDONLY))
        entered.set()
        await release.wait()
        return True

    async def unload():
        cleaning.set()
        await finish.wait()
        if cleanup_fails:
            raise RuntimeError("native cleanup failed")
        os.close(descriptors.pop())
        return True

    monkeypatch.setattr(candidate, "load", prepare)
    monkeypatch.setattr(candidate, "unload", unload)
    registry = MultiModelRegistry(
        model_initialiser=lambda _: candidate,
        model_capacity=capacity,
        model_operation_timeout=60,
    )
    load = asyncio.create_task(registry.load(candidate.settings))
    try:
        await wait_for_event_or_task(entered, load)
        # Management callers defer cancellation; cancel the tracked load
        # operation, as shutdown does, without cancelling native preparation.
        next(iter(registry._load_tasks)).cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(load, 5)
        if interruption == "timeout":
            # Native allocation is already held. A retry's short deadline now
            # targets joining its retained cleanup, never incidental setup.
            registry._model_operation_timeout = 0.01
            with pytest.raises(TimeoutError):
                await registry.load(candidate.settings)
            registry._model_operation_timeout = 60
        assert capacity.snapshot()["host"].preparing == 70
        with pytest.raises(ModelLoadError, match="capacity exhausted"):
            await registry.load(_settings("b"))
        os.fstat(descriptors[0])
        release.set()
        await asyncio.wait_for(cleaning.wait(), 5)
        assert capacity.snapshot()["host"].reserved == 70
        finish.set()
        if cleanup_fails:
            with pytest.raises(RuntimeError, match="native cleanup failed"):
                await registry.wait_for_load_cleanup()
            assert capacity.snapshot()["host"].reserved == 70
            os.fstat(descriptors[0])

            async def retry():
                os.close(descriptors.pop())
                return True

            monkeypatch.setattr(candidate, "unload", retry)
            await registry.unload(candidate.name)
        else:
            await registry.wait_for_load_cleanup()
        assert capacity.snapshot()["host"].reserved == 0
        assert not descriptors
    finally:
        registry._model_operation_timeout = 60
        release.set()
        finish.set()
        await asyncio.gather(load, return_exceptions=True)
        monkeypatch.setattr(candidate, "unload", AsyncMock(return_value=True))
        for name in list(registry._models):
            await registry.unload(name)
        for descriptor in descriptors:
            os.close(descriptor)


async def test_replacement_charges_both_generations_until_old_cleanup_finishes(
    monkeypatch,
):
    capacity = ModelCapacity({"host": 150})
    registry = MultiModelRegistry(model_capacity=capacity)
    old = await registry.load(_settings())
    cleaning, finish = asyncio.Event(), asyncio.Event()

    async def old_unload():
        cleaning.set()
        await finish.wait()
        raise RuntimeError("old cleanup failed")

    monkeypatch.setattr(old, "unload", old_unload)
    replacement = asyncio.create_task(registry.load(_settings()))
    try:
        await wait_for_event_or_task(cleaning, replacement)
        new = await registry.get_model(old.name)
        assert new is not old and new.ready
        assert capacity.snapshot()["host"].resident == 100
        with pytest.raises(ModelLoadError, match="capacity exhausted"):
            await registry.load(_settings("b"))
        finish.set()
        with pytest.raises(RuntimeError, match="old cleanup failed"):
            await replacement
        assert capacity.snapshot()["host"].reserved == 100
        monkeypatch.setattr(old, "unload", AsyncMock(return_value=True))
        await registry.unload(old.name)
        assert capacity.snapshot()["host"].reserved == 0
    finally:
        finish.set()
        await asyncio.gather(replacement, return_exceptions=True)
        monkeypatch.setattr(old, "unload", AsyncMock(return_value=True))
        for name in list(registry._models):
            await registry.unload(name)


async def test_rejected_replacement_preserves_old_model_and_charge(inference_request):
    capacity = ModelCapacity({"host": 100})
    registry = MultiModelRegistry(model_capacity=capacity)
    old = await registry.load(_settings())
    try:
        expected = await old.predict(inference_request)
        with pytest.raises(ModelLoadError, match="capacity exhausted"):
            await registry.load(_settings())
        assert await registry.get_model(old.name) is old and old.ready
        assert (
            await old.predict(inference_request)
        ).model_dump() == expected.model_dump()
        assert capacity.snapshot()["host"].reserved == 50
    finally:
        await registry.unload(old.name)


async def test_unload_keeps_reservation_for_detached_inference(monkeypatch):
    capacity = ModelCapacity({"host": 100})
    registry = MultiModelRegistry(model_capacity=capacity)
    model = await registry.load(_settings())
    entered, release = asyncio.Event(), asyncio.Event()
    unloaded = asyncio.Event()

    async def work():
        entered.set()
        await release.wait()

    async def unload():
        unloaded.set()
        return True

    drain_reached = asyncio.Event()
    original_wait = registry._admission._wait

    async def wait(models):
        drain_reached.set()
        await original_wait(models)

    monkeypatch.setattr(registry._admission, "_wait", wait)
    monkeypatch.setattr(model, "unload", unload)
    with registry._admission.accept(model, model.name):
        owned = asyncio.create_task(work())
        own_inference_task(owned)
    operation = None
    try:
        await wait_for_event_or_task(entered, owned)
        operation = asyncio.create_task(registry.unload(model.name))
        await asyncio.wait_for(drain_reached.wait(), 5)
        assert not unloaded.is_set()
        assert capacity.snapshot()["host"].resident == 50
        release.set()
        await asyncio.wait_for(operation, 5)
        assert unloaded.is_set()
        assert capacity.snapshot()["host"].reserved == 0
    finally:
        release.set()
        await asyncio.gather(
            owned, *([operation] if operation else []), return_exceptions=True
        )
        for name in list(registry._models):
            await registry.unload(name)


@pytest.mark.parametrize("runtime", ["sklearn", "xgboost", "lightgbm", "onnx"])
@pytest.mark.parametrize("threaded", [False, True])
async def test_budgeted_native_runtime_load_predict_unload(tmp_path, runtime, threaded):
    from mlserver.types import InferenceRequest

    settings = make_native_settings(runtime, tmp_path / runtime)
    settings.parameters.preparation_thread = threaded
    settings.parameters.memory_requirements = _settings().parameters.memory_requirements
    capacity = ModelCapacity({"host": 100})
    registry = MultiModelRegistry(model_capacity=capacity)
    model = await registry.load(settings)
    try:
        request = InferenceRequest.model_validate(
            {
                "inputs": [
                    {"name": "x", "shape": [1, 1], "datatype": "FP64", "data": [0.0]}
                ]
            }
        )
        response = await model.predict(request)
        assert response.outputs[0].data.root == [2.0]
        assert capacity.snapshot()["host"].resident == 50
    finally:
        await registry.unload(model.name)
    assert capacity.snapshot()["host"].reserved == 0


async def test_server_shares_one_ledger_without_parallel_replica_double_charge(
    monkeypatch, prometheus_registry
):
    server = MLServer(
        Settings(
            parallel_workers=0,
            metrics_endpoint=None,
            model_memory_budgets={"host": 100},
        )
    )
    model = await server._model_registry.load(_settings())
    try:
        assert server._model_registry._model_capacity is server._model_capacity
        assert server._model_capacity.snapshot()["host"].resident == 50
    finally:
        await server._model_registry.unload(model.name)
        await server.stop()


async def test_unload_wrapper_cannot_lose_the_exact_reservation():
    capacity = ModelCapacity({"host": 100})

    async def wrap(model):
        return SumModel(model.settings)

    registry = MultiModelRegistry(model_capacity=capacity, on_model_unload=[wrap])
    model = await registry.load(_settings())
    try:
        await registry.unload(model.name)
    finally:
        if model.name in registry._models:
            await registry.unload(model.name)
    assert capacity.snapshot()["host"].reserved == 0


async def test_unload_hook_cannot_substitute_model_identity():
    capacity = ModelCapacity({"host": 100})

    async def wrap(model):
        settings = model.settings.model_copy(deep=True)
        settings.name = "other"
        return SumModel(settings)

    registry = MultiModelRegistry(model_capacity=capacity, on_model_unload=[wrap])
    model = await registry.load(_settings())
    try:
        with pytest.raises(ModelUnloadError, match="Failed to unload"):
            await registry.unload(model.name)
        assert capacity.snapshot()["host"].reserved == 50
        registry._on_model_unload.clear()
        await registry.unload(model.name)
    finally:
        registry._on_model_unload.clear()
        if model.name in registry._models:
            await registry.unload(model.name)
    assert capacity.snapshot()["host"].reserved == 0


async def test_failed_preparation_disposal_does_not_block_unrelated_unload():
    capacity = ModelCapacity({"host": 200})
    registry = MultiModelRegistry(model_capacity=capacity)
    await registry.load(_settings("first"))
    second = await registry.load(_settings("second"))
    owner = preparation._FailedDisposal(
        object(),
        lambda result: None,
        RuntimeError("cleanup failed"),
        asyncio.CancelledError(),
    )
    preparation._failed_disposals.append(owner)
    try:
        await registry.unload(second.name)
        assert capacity.snapshot()["host"].resident == 50
    finally:
        preparation._failed_disposals.remove(owner)
        for name in list(registry._models):
            await registry.unload(name)
    assert capacity.snapshot()["host"].reserved == 0


@pytest.mark.parametrize("wrap", [False, True])
async def test_load_hook_keeps_the_candidates_exact_reservation(wrap):
    capacity = ModelCapacity({"host": 200})
    old = None

    async def hook(model):
        if old is None:
            return model
        return SumModel(model.settings) if wrap else old

    registry = MultiModelRegistry(model_capacity=capacity, on_model_load=[hook])
    old = await registry.load(_settings())
    lease = old._memory_reservation
    try:
        if wrap:
            new = await registry.load(_settings())
            assert new is not old
            assert new._memory_reservation is not lease
            assert lease._released
            assert await registry.get_model(old.name) is new and new.ready
        else:
            with pytest.raises(ModelValidationError, match="another model"):
                await registry.load(_settings())
            assert old._memory_reservation is lease
            assert await registry.get_model(old.name) is old and old.ready
        assert capacity.snapshot()["host"].resident == 50
        assert capacity.snapshot()["host"].preparing == 0
    finally:
        await registry.unload(old.name)
    assert capacity.snapshot()["host"].reserved == 0


async def test_reused_candidate_rejected_without_erasing_active_generation():
    capacity = ModelCapacity({"host": 200})
    candidate = SumModel(_settings())
    registry = MultiModelRegistry(
        model_capacity=capacity, model_initialiser=lambda _: candidate
    )
    await registry.load(candidate.settings)
    lease = candidate._memory_reservation
    try:
        with pytest.raises(ModelValidationError, match="fresh candidate"):
            await registry.load(candidate.settings)
        assert candidate._memory_reservation is lease
        assert await registry.get_model(candidate.name) is candidate and candidate.ready
        assert capacity.snapshot()["host"].resident == 50
    finally:
        await registry.unload(candidate.name)


@pytest.mark.parametrize(
    ("change", "message"),
    [("missing", "memory_requirements"), ("increased", "reserved model memory")],
)
async def test_runtime_cost_changes_are_rejected_before_fresh_publication(
    change, message
):
    capacity = ModelCapacity({"host": 200})

    def initialize(settings):
        def finalize(current):
            if current.parameters is None:
                return
            if change == "missing":
                current.parameters.memory_requirements = {}
            else:
                estimate = current.parameters.memory_requirements["host"]
                current.parameters.memory_requirements["host"] = estimate.model_copy(
                    update={"resident_bytes": 300}
                )

        return _runtime_finalizing_model(settings, finalize)

    registry = MultiModelRegistry(model_capacity=capacity, model_initialiser=initialize)
    try:
        with pytest.raises(ModelValidationError, match=message):
            await registry.load(_settings())
    finally:
        if "a" in registry._models:
            await registry.unload("a")
    assert "a" not in registry._models
    assert capacity.snapshot()["host"].reserved == 0


@pytest.mark.parametrize("change", ["missing", "increased"])
async def test_runtime_cost_change_preserves_previous_generation(change):
    capacity = ModelCapacity({"host": 200})
    calls = 0

    def initialize(settings):
        nonlocal calls
        calls += 1

        def finalize(current):
            if calls > 1 and current.parameters is not None:
                if change == "missing":
                    current.parameters.memory_requirements = {}
                else:
                    estimate = current.parameters.memory_requirements["host"]
                    current.parameters.memory_requirements["host"] = (
                        estimate.model_copy(update={"resident_bytes": 300})
                    )

        return _runtime_finalizing_model(settings, finalize)

    registry = MultiModelRegistry(model_capacity=capacity, model_initialiser=initialize)
    old = await registry.load(_settings())
    try:
        with pytest.raises(ModelValidationError, match="memory_requirements|reserved"):
            await registry.load(_settings())
        assert await registry.get_model(old.name, old.version) is old
        assert old.ready
        assert capacity.snapshot()["host"].resident == 50
        assert capacity.snapshot()["host"].preparing == 0
    finally:
        await registry.unload(old.name)
    assert capacity.snapshot()["host"].reserved == 0


async def test_runtime_cost_mismatch_retains_candidate_if_cleanup_fails():
    capacity = ModelCapacity({"host": 200})
    calls = 0
    cleanup_fails = True

    def initialize(settings):
        nonlocal calls
        calls += 1

        def finalize(current):
            if calls > 1 and current.parameters is not None:
                current.parameters.memory_requirements = {}

        model = _runtime_finalizing_model(settings, finalize)
        if calls > 1:

            async def unload():
                if cleanup_fails:
                    raise RuntimeError("candidate cleanup failed")
                return True

            model.unload = unload
        return model

    registry = MultiModelRegistry(model_capacity=capacity, model_initialiser=initialize)
    old = await registry.load(_settings())
    try:
        with pytest.raises(ModelLoadError, match="load and cleanup failed"):
            await registry.load(_settings())
        assert await registry.get_model(old.name, old.version) is old
        assert old.ready
        assert capacity.snapshot()["host"].reserved == 120
        assert registry._models[old.name]._cleanup_tasks
        cleanup_fails = False
        await registry.unload(old.name)
    finally:
        if old.name in registry._models:
            cleanup_fails = False
            await registry.unload(old.name)
    assert capacity.snapshot()["host"].reserved == 0


async def test_unchanged_runtime_costs_allow_metadata_version_change():
    capacity = ModelCapacity({"host": 200})

    def initialize(settings):
        def finalize(current):
            if current.parameters is not None:
                current.parameters.version = "2"

        return _runtime_finalizing_model(settings, finalize)

    registry = MultiModelRegistry(model_capacity=capacity, model_initialiser=initialize)
    model = await registry.load(_settings())
    try:
        assert model.version == "2"
        assert model.ready
        assert capacity.snapshot()["host"].resident == 50
    finally:
        await registry.unload(model.name)
    assert capacity.snapshot()["host"].reserved == 0


async def test_cleanup_identity_uses_version_after_preparation_settles():
    capacity = ModelCapacity({"host": 200})
    entered, release = asyncio.Event(), asyncio.Event()
    candidate = SumModel(_settings())

    async def load():
        entered.set()
        await release.wait()
        candidate.settings.parameters.version = "2"
        return True

    async def preserve_identity(model):
        return model

    candidate.load = load
    registry = MultiModelRegistry(
        model_capacity=capacity,
        model_initialiser=lambda _: candidate,
        on_model_unload=[preserve_identity],
    )
    operation = asyncio.create_task(registry.load(candidate.settings))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        registry.stop_loading()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(operation, 5)
        await asyncio.wait_for(registry.wait_for_load_cleanup(), 5)
        assert capacity.snapshot()["host"].reserved == 0
    finally:
        release.set()
        await asyncio.gather(operation, return_exceptions=True)
        if candidate.name in registry._models:
            registry._on_model_unload.clear()
            await registry.unload(candidate.name)


@pytest.mark.parametrize("parallel_workers", [0, 1])
async def test_model_memory_metrics_report_promises_by_allocation_and_phase(
    prometheus_registry, parallel_workers, tmp_path
):
    server = MLServer(
        Settings(
            parallel_workers=parallel_workers,
            model_memory_budgets={"host": 100},
            metrics_dir=str(tmp_path / "metrics"),
        )
    )
    lease = server._model_capacity.reserve(_settings())
    try:
        endpoint = server._metrics_server._endpoint
        before = endpoint.handle_metrics(None).body
        assert b'mlserver_model_memory_budget_bytes{allocation="host"} 100.0' in before
        assert (
            b'mlserver_model_memory_reserved_bytes{allocation="host",'
            b'phase="preparing"} 70.0' in before
        )
        lease.activate()
        after = endpoint.handle_metrics(None).body
        assert (
            b'mlserver_model_memory_reserved_bytes{allocation="host",'
            b'phase="resident"} 50.0' in after
        )
        assert (
            b'mlserver_model_memory_reserved_bytes{allocation="host",'
            b'phase="preparing"} 0.0' in after
        )
    finally:
        lease.release()
        await server.stop()


@pytest.mark.parametrize("disposal_fails", [False, True])
@pytest.mark.parametrize(
    ("child_task", "translate_child_failure"),
    [(False, False), (True, False), (True, True)],
)
async def test_helper_disposal_must_confirm_release_before_returning_memory(
    monkeypatch, disposal_fails, child_task, translate_child_failure
):
    from mlserver import preparation

    # Isolate the intentionally unrecoverable helper state from other tests.
    monkeypatch.setattr(preparation, "_slot", Lock())
    monkeypatch.setattr(preparation, "_failed_disposals", [])
    capacity = ModelCapacity({"host": 100})
    candidate = SumModel(_settings())
    candidate.settings.parameters.preparation_thread = True
    entered, release = Event(), Event()
    descriptors = []

    def construct():
        descriptor = os.open(os.devnull, os.O_RDONLY)
        descriptors.append(descriptor)
        entered.set()
        assert release.wait(5)
        return descriptor

    def discard(descriptor):
        if disposal_fails:
            raise RuntimeError("descriptor disposal failed")
        os.close(descriptor)
        descriptors.remove(descriptor)

    async def load():
        if child_task:
            try:
                await asyncio.create_task(
                    preparation.prepare_model(construct, candidate.settings, discard)
                )
            except asyncio.CancelledError:
                if translate_child_failure:
                    raise RuntimeError("translated child preparation failure")
                raise
        else:
            # Keep the direct case as a control for the nested-task ownership
            # path above.
            await preparation.prepare_model(construct, candidate.settings, discard)
        return True

    monkeypatch.setattr(candidate, "load", load)
    registry = MultiModelRegistry(
        model_capacity=capacity, model_initialiser=lambda _: candidate
    )
    operation = asyncio.create_task(registry.load(candidate.settings))
    try:
        async with asyncio.timeout(5):
            while not entered.is_set():
                if operation.done():
                    await operation
                    pytest.fail("Preparation did not reach its barrier")
                await asyncio.sleep(0.001)
        registry.stop_loading()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(operation, 5)
        assert capacity.snapshot()["host"].preparing == 70
        release.set()
        if disposal_fails:
            with pytest.raises(ModelLoadError, match="cleanup failed"):
                await asyncio.wait_for(registry.wait_for_load_cleanup(), 5)
            assert capacity.snapshot()["host"].reserved == 70
            os.fstat(descriptors[0])
            assert preparation._failed_disposals[0].result == descriptors[0]
        else:
            await asyncio.wait_for(registry.wait_for_load_cleanup(), 5)
            assert capacity.snapshot()["host"].reserved == 0 and not descriptors
    finally:
        release.set()
        await asyncio.gather(operation, return_exceptions=True)
        for descriptor in descriptors:
            os.close(descriptor)
        descriptors.clear()
        preparation._failed_disposals.clear()
        for name in list(registry._models):
            await registry.unload(name)


@pytest.mark.parametrize("disposal_fails", [False, True])
async def test_successful_load_cannot_hide_child_disposal_failure(
    monkeypatch, disposal_fails
):
    from mlserver import preparation

    monkeypatch.setattr(preparation, "_slot", Lock())
    monkeypatch.setattr(preparation, "_failed_disposals", [])
    capacity = ModelCapacity({"host": 100})
    candidate = SumModel(_settings())
    candidate.settings.parameters.preparation_thread = True
    entered = asyncio.Event()
    release = Event()
    loop = asyncio.get_running_loop()
    descriptors = []

    def construct():
        descriptor = os.open(os.devnull, os.O_RDONLY)
        descriptors.append(descriptor)
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(5)
        return descriptor

    def discard(descriptor):
        if disposal_fails:
            raise RuntimeError("descriptor disposal failed")
        os.close(descriptor)
        descriptors.remove(descriptor)

    async def load():
        child = asyncio.create_task(
            preparation.prepare_model(construct, candidate.settings, discard)
        )
        await entered.wait()
        child.cancel()
        release.set()
        try:
            await child
        except asyncio.CancelledError:
            # A custom runtime can swallow the child interruption and report
            # a successful model load; the registry must still inspect owners.
            pass
        return True

    monkeypatch.setattr(candidate, "load", load)
    registry = MultiModelRegistry(
        model_capacity=capacity, model_initialiser=lambda _: candidate
    )
    try:
        if disposal_fails:
            with pytest.raises(ModelLoadError, match="load and cleanup failed"):
                await asyncio.wait_for(registry.load(candidate.settings), 5)
            assert capacity.snapshot()["host"].reserved == 70
            assert preparation._failed_disposals
            os.fstat(descriptors[0])
        else:
            loaded = await asyncio.wait_for(registry.load(candidate.settings), 5)
            assert loaded.ready
            await asyncio.wait_for(registry.unload(loaded.name), 5)
            assert capacity.snapshot()["host"].reserved == 0
            assert not descriptors
    finally:
        release.set()
        for descriptor in descriptors:
            os.close(descriptor)
        descriptors.clear()
        preparation._failed_disposals.clear()
        for name in list(registry._models):
            try:
                await registry.unload(name)
            except Exception:
                pass


@pytest.mark.parametrize("disposal_fails", [False, True])
async def test_load_hook_preparation_disposal_keeps_candidate_charge(
    monkeypatch, disposal_fails
):
    monkeypatch.setattr(preparation, "_slot", Lock())
    monkeypatch.setattr(preparation, "_failed_disposals", [])
    capacity = ModelCapacity({"host": 100})
    descriptors = []
    registry = None

    def construct():
        descriptor = os.open(os.devnull, os.O_RDONLY)
        descriptors.append(descriptor)
        registry.stop_loading()
        return descriptor

    def discard(descriptor):
        if disposal_fails:
            raise RuntimeError("descriptor disposal failed")
        os.close(descriptor)
        descriptors.remove(descriptor)

    async def hook(model):
        await preparation.prepare_model(construct, model.settings, discard)
        return model

    registry = MultiModelRegistry(
        model_capacity=capacity,
        on_model_load=[hook],
    )
    try:
        if disposal_fails:
            with pytest.raises(ModelLoadError, match="load and cleanup failed"):
                await asyncio.wait_for(registry.load(_settings()), 5)
            assert capacity.snapshot()["host"].reserved == 70
            assert preparation._failed_disposals
            os.fstat(descriptors[0])
        else:
            with pytest.raises(ModelDraining):
                await asyncio.wait_for(registry.load(_settings()), 5)
            assert capacity.snapshot()["host"].reserved == 0
            assert not descriptors
    finally:
        for descriptor in descriptors:
            os.close(descriptor)
        descriptors.clear()
        preparation._failed_disposals.clear()
        if registry is not None:
            for name in list(registry._models):
                try:
                    await registry.unload(name)
                except Exception:
                    pass


async def test_load_hook_cleanup_owners_are_deduplicated(monkeypatch):
    monkeypatch.setattr(preparation, "_slot", Lock())
    monkeypatch.setattr(preparation, "_failed_disposals", [])
    capacity = ModelCapacity({"host": 100})
    candidate = SumModel(_settings("candidate"))
    candidate.settings.parameters.preparation_thread = True
    entered = Event()
    release = Event()
    descriptors = []

    def construct():
        descriptor = os.open(os.devnull, os.O_RDONLY)
        descriptors.append(descriptor)
        entered.set()
        assert release.wait(5)
        return descriptor

    def discard(descriptor):
        raise RuntimeError("descriptor disposal failed")

    async def first_hook(model):
        child = asyncio.create_task(
            preparation.prepare_model(construct, model.settings, discard)
        )
        async with asyncio.timeout(5):
            while not entered.is_set():
                await asyncio.sleep(0)
        child.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await child
        return model

    async def repeated_hook(model):
        return model

    registry = MultiModelRegistry(
        model_capacity=capacity,
        model_initialiser=lambda _: candidate,
        on_model_load=[first_hook, repeated_hook, repeated_hook, repeated_hook],
    )
    try:
        with pytest.raises(ModelLoadError, match="load and cleanup failed"):
            await asyncio.wait_for(registry.load(candidate.settings), 5)
        assert len(candidate._preparation_cleanup_owners) == 1
        assert len(preparation._failed_disposals) == 1
        assert capacity.snapshot()["host"].reserved == 70
    finally:
        release.set()
        for descriptor in descriptors:
            os.close(descriptor)
        descriptors.clear()
        preparation._failed_disposals.clear()
        for name in list(registry._models):
            try:
                await registry.unload(name)
            except Exception:
                pass


@pytest.mark.parametrize(
    ("mode", "translate_child_failure"),
    [("child", False), ("child", True), ("taskgroup", False)],
)
@pytest.mark.parametrize("replacement", [False, True])
@pytest.mark.parametrize("disposal_fails", [False, True])
async def test_handled_hook_child_disposal_cannot_publish_or_lose_charge(
    monkeypatch, mode, translate_child_failure, replacement, disposal_fails
):
    monkeypatch.setattr(preparation, "_slot", Lock())
    monkeypatch.setattr(preparation, "_failed_disposals", [])
    capacity = ModelCapacity({"host": 300})
    registry = MultiModelRegistry(model_capacity=capacity)
    unrelated = await registry.load(_settings("unrelated"))
    old = await registry.load(_settings("candidate")) if replacement else None
    entered = Event()
    release = Event()
    descriptors = []
    hook_added = False

    def construct():
        descriptor = os.open(os.devnull, os.O_RDONLY)
        descriptors.append(descriptor)
        entered.set()
        assert release.wait(5)
        return descriptor

    def discard(descriptor):
        if disposal_fails:
            raise RuntimeError("descriptor disposal failed")
        os.close(descriptor)
        descriptors.remove(descriptor)

    async def hook(model):
        model.settings.parameters.preparation_thread = True

        async def prepare_child():
            return await preparation.prepare_model(construct, model.settings, discard)

        if mode == "child":
            child = asyncio.create_task(prepare_child())
            async with asyncio.timeout(5):
                while not entered.is_set():
                    await asyncio.sleep(0)
            child.cancel()
            release.set()
            try:
                await child
            except asyncio.CancelledError:
                pass
        else:
            async with asyncio.TaskGroup() as group:
                child = group.create_task(prepare_child())
                async with asyncio.timeout(5):
                    while not entered.is_set():
                        await asyncio.sleep(0)
                child.cancel()
                release.set()
        if translate_child_failure:
            raise RuntimeError("translated hook child failure")
        return model

    registry._on_model_load.append(hook)
    hook_added = True
    try:
        if translate_child_failure:
            expected = ModelLoadError if disposal_fails else RuntimeError
            with pytest.raises(expected):
                await asyncio.wait_for(registry.load(_settings("candidate")), 5)
            if disposal_fails:
                assert capacity.snapshot()["host"].reserved == (
                    170 if replacement else 120
                )
                assert preparation._failed_disposals
                os.fstat(descriptors[0])
                if replacement:
                    assert await registry.get_model("candidate") is old
            else:
                assert capacity.snapshot()["host"].reserved == (
                    100 if replacement else 50
                )
            await registry.unload(unrelated.name)
            expected_after_unrelated = (
                (120 if replacement else 70)
                if disposal_fails
                else (50 if replacement else 0)
            )
            assert capacity.snapshot()["host"].reserved == expected_after_unrelated
        elif disposal_fails:
            with pytest.raises(ModelLoadError, match="load and cleanup failed"):
                await asyncio.wait_for(registry.load(_settings("candidate")), 5)
            assert capacity.snapshot()["host"].reserved == (170 if replacement else 120)
            assert preparation._failed_disposals
            os.fstat(descriptors[0])
            if replacement:
                assert await registry.get_model("candidate") is old
            await registry.unload(unrelated.name)
            assert capacity.snapshot()["host"].reserved == (120 if replacement else 70)
        else:
            loaded = await asyncio.wait_for(registry.load(_settings("candidate")), 5)
            assert loaded.ready
            assert not descriptors
            await registry.unload(unrelated.name)
            assert capacity.snapshot()["host"].reserved == 50
            await registry.unload(loaded.name)
            assert capacity.snapshot()["host"].reserved == 0
    finally:
        if hook_added:
            registry._on_model_load.remove(hook)
        release.set()
        for descriptor in descriptors:
            os.close(descriptor)
        descriptors.clear()
        preparation._failed_disposals.clear()
        for name in list(registry._models):
            try:
                await registry.unload(name)
            except Exception:
                pass


async def test_rejected_hook_result_does_not_inherit_candidate_cleanup_owner(
    monkeypatch,
):
    monkeypatch.setattr(preparation, "_slot", Lock())
    monkeypatch.setattr(preparation, "_failed_disposals", [])
    capacity = ModelCapacity({"host": 300})
    registry = MultiModelRegistry(model_capacity=capacity)
    unrelated = await registry.load(_settings("unrelated"))
    entered = Event()
    release = Event()
    descriptors = []

    def construct():
        descriptor = os.open(os.devnull, os.O_RDONLY)
        descriptors.append(descriptor)
        entered.set()
        assert release.wait(5)
        return descriptor

    def discard(descriptor):
        raise RuntimeError("descriptor disposal failed")

    async def hook(model):
        model.settings.parameters.preparation_thread = True
        child = asyncio.create_task(
            preparation.prepare_model(construct, model.settings, discard)
        )
        async with asyncio.timeout(5):
            while not entered.is_set():
                await asyncio.sleep(0)
        child.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await child
        return unrelated

    registry._on_model_load.append(hook)
    try:
        with pytest.raises(ModelLoadError, match="load and cleanup failed"):
            await asyncio.wait_for(registry.load(_settings("candidate")), 5)
        assert capacity.snapshot()["host"].reserved == 120
        assert preparation._failed_disposals
        os.fstat(descriptors[0])

        await registry.unload(unrelated.name)
        assert capacity.snapshot()["host"].reserved == 70
    finally:
        registry._on_model_load.remove(hook)
        release.set()
        for descriptor in descriptors:
            os.close(descriptor)
        descriptors.clear()
        preparation._failed_disposals.clear()
        for name in list(registry._models):
            try:
                await registry.unload(name)
            except Exception:
                pass


@pytest.mark.usefixtures("prometheus_registry")
@pytest.mark.parametrize("workers", [0, 1])
@pytest.mark.parametrize("protocol", ["rest", "grpc"])
async def test_live_budget_rejection_and_release_preserve_inference(
    _mlserver_settings, tmp_path, monkeypatch, inference_request, workers, protocol
):
    from unittest.mock import Mock

    from grpc import aio, StatusCode
    from httpx import AsyncClient

    from mlserver.grpc.converters import (
        ModelInferRequestConverter,
        ModelInferResponseConverter,
    )
    from mlserver.grpc.dataplane_pb2 import (
        RepositoryModelLoadRequest,
        RepositoryModelUnloadRequest,
    )
    from mlserver.grpc.dataplane_pb2_grpc import GRPCInferenceServiceStub

    settings = _mlserver_settings
    settings.parallel_workers = workers
    settings.parallel_inference_transport = "zmq" if workers else "queue"
    settings.rest_worker_json = bool(workers)
    settings.grpc_raw_input_buffers = True
    settings.model_memory_budgets = {"host": 100}
    settings.inference_max_outstanding_per_pool = 2
    settings.inference_input_budget_bytes = 2 * 1048576
    settings.inference_max_input_bytes = 1048576
    settings.model_repository_root = str(tmp_path)
    settings.load_models_at_startup = False
    settings.metrics_endpoint = None
    a, b = _settings("a"), _settings("b")
    directory = tmp_path / b.name
    directory.mkdir()
    (directory / "model-settings.json").write_text(b.model_dump_json(by_alias=True))
    request = inference_request.model_copy(deep=True)
    request.inputs[0].datatype = "FP32"
    request.inputs[0].data.root = [1.0, 2.0, 3.0]
    server = MLServer(settings)
    registry = server._model_registry
    startup = asyncio.create_task(server.start([a]))
    try:
        await wait_for_startup(server, startup, wait_for_grpc=True)
        initialiser = Mock(wraps=registry._model_initialiser)
        monkeypatch.setattr(registry, "_model_initialiser", initialiser)
        async with AsyncClient(
            base_url=f"http://127.0.0.1:{settings.http_port}",
            trust_env=False,
            timeout=5,
        ) as http, aio.insecure_channel(f"127.0.0.1:{settings.grpc_port}") as channel:
            stub = GRPCInferenceServiceStub(channel)

            async def predict(name):
                if protocol == "rest":
                    response = await http.post(
                        f"/v2/models/{name}/infer", json=request.model_dump(mode="json")
                    )
                    assert response.status_code == 200
                    assert response.json()["outputs"][0]["data"] == [6.0]
                else:
                    response = await stub.ModelInfer(
                        ModelInferRequestConverter.from_types(
                            request, name, use_raw=True
                        ),
                        timeout=5,
                    )
                    assert ModelInferResponseConverter.to_types(response).outputs[
                        0
                    ].data.root == [6.0]

            if protocol == "rest":
                rejected = await http.post("/v2/repository/models/b/load", json={})
                assert rejected.status_code == 422
                assert "capacity exhausted" in rejected.text
            else:
                with pytest.raises(aio.AioRpcError) as rejected:
                    await stub.RepositoryModelLoad(
                        RepositoryModelLoadRequest(model_name="b"), timeout=5
                    )
                assert rejected.value.code() == StatusCode.FAILED_PRECONDITION
                assert "capacity exhausted" in rejected.value.details()
            initialiser.assert_not_called()
            await predict("a")
            assert server._model_capacity.snapshot()["host"].resident == 50
            if protocol == "rest":
                assert (
                    await http.post("/v2/repository/models/a/unload", json={})
                ).status_code == 200
                assert server._model_capacity.snapshot()["host"].reserved == 0
                assert (
                    await http.post("/v2/repository/models/b/load", json={})
                ).status_code == 200
            else:
                await stub.RepositoryModelUnload(
                    RepositoryModelUnloadRequest(model_name="a"), timeout=5
                )
                assert server._model_capacity.snapshot()["host"].reserved == 0
                await stub.RepositoryModelLoad(
                    RepositoryModelLoadRequest(model_name="b"), timeout=5
                )
            await predict("b")
            assert server._model_capacity.snapshot()["host"].resident == 50
            assert registry._admission.capacity.snapshot()[0] == 0
            _, _, admitted, completed = registry._admission.capacity.snapshot()
            assert admitted == completed == 2
    finally:
        try:
            for name in list(registry._models):
                await registry.unload(name)
        finally:
            await server.stop()
            await asyncio.gather(startup, return_exceptions=True)
