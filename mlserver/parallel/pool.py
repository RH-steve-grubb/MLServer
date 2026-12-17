import asyncio
import random

from contextlib import nullcontext
from weakref import WeakSet
from multiprocessing import Queue
from pathlib import Path
from tempfile import TemporaryDirectory
from collections.abc import Awaitable, Callable, Iterable, Sequence
from prometheus_client import Counter

from ..model import MLModel
from ..model_capacity import (
    ModelCapacity,
    ModelCapacityExhausted,
    MemoryReservation,
)
from ..errors import ModelValidationError
from ..registry import _LoadObserver, _LoadOutcome, _model_load_hook
from ..utils import defer_cancellation, with_operation_lock, create_task_independent
from ..types import InferenceRequest, InferenceResponse
from ..settings import Settings, ModelSettings
from ..env import Environment

from .model import ParallelModel
from .errors import InferencePoolUnavailable, WorkerStop
from .worker import Worker, WorkerModelHook
from .logging import logger
from .utils import configure_inference_pool, terminate_queue
from .messages import (
    ModelResponseMessage,
    ModelUpdateMessage,
    ModelUpdateType,
)
from .dispatcher import DispatchUpdateSettlement, Dispatcher


PredictMethod = Callable[[InferenceRequest], Awaitable[InferenceResponse]]


def _merge_load_outcomes(
    current: _LoadOutcome | None, later: _LoadOutcome | None
) -> _LoadOutcome | None:
    """Prefer any confirmed failure over an interrupted or successful outcome."""
    if current is not None and current.error is not None and not current.interrupted:
        return current
    if later is not None and later.error is not None and not later.interrupted:
        return later
    return later or current


class _RecoveryObservers(list[_LoadObserver]):
    """Load observers that can receive confirmed failures before rollback settles."""

    def __init__(self) -> None:
        super().__init__()
        self.settled = False
        self.outcome: _LoadOutcome | None = None
        self.deferred_loads = 0
        self.late_outcome: _LoadOutcome | None = None

    def settle_late(self, outcome: _LoadOutcome) -> None:
        self.late_outcome = _merge_load_outcomes(self.outcome, outcome)
        if self.settled or (
            self.late_outcome is not None
            and self.late_outcome.error is not None
            and not self.late_outcome.interrupted
        ):
            for observer in list(self):
                observer(self.late_outcome)
            self.clear()


InferencePoolHook = Callable[[Worker], Awaitable[None]]


def _spawn_worker(
    pool: "InferencePool", reservation: MemoryReservation | None = None
) -> Worker:
    try:
        worker = Worker(
            pool._settings,
            pool._responses,
            pool._env,
            pool._on_worker_load,
            pool._on_worker_unload,
        )
    except BaseException:
        if reservation is not None:
            reservation.release()
        raise
    if reservation is not None:
        pool._worker_reservations[worker] = reservation
        pool._unassigned_worker_reservations.discard(reservation)
    # Worker construction is lightweight. Own it before queue acquisition and
    # start(), which can raise even after exposing a native child.
    pool._unstarted_workers.add(worker)
    with pool._env or nullcontext():
        worker.start()
    assert worker.pid is not None
    pool._starting_workers[worker.pid] = worker
    pool._unstarted_workers.discard(worker)
    return worker


class WorkerRegistry:
    """
    Simple registry to keep track of which models have been loaded.
    This can be used to re-load all models when a worker stops unexpectedly.
    """

    def __init__(self) -> None:
        self._models: dict[tuple[str, str], ModelSettings] = {}

    def _key(self, model_settings: ModelSettings) -> tuple[str, str]:
        return (model_settings.name, model_settings.version or "")

    def add(self, model_settings: ModelSettings):
        model_key = self._key(model_settings)
        self._models[model_key] = model_settings.model_copy(deep=True)

    def remove(self, model_settings: ModelSettings):
        model_key = self._key(model_settings)
        if model_key in self._models:
            del self._models[model_key]

    def has_model(self, model_settings: ModelSettings) -> bool:
        return self._key(model_settings) in self._models

    def clear(self) -> None:
        self._models.clear()

    def __len__(self) -> int:
        return len(self._models)

    @property
    def models(self) -> Iterable[ModelSettings]:
        return self._models.values()


class InferencePool:
    """
    Manage worker processes that each load the models assigned to this pool.

    The pool copies the server settings at construction and uses that copy
    for initial and replacement workers.
    """

    # Shared counter across all instances - created on first use (lazy init
    # required because PROMETHEUS_MULTIPROC_DIR must be set before any metric
    # objects are created, and that happens at server start, not import time)
    _PoolCleanupFailuresTotal = None

    @classmethod
    def _increment_cleanup_failure_metric(cls, pool_id: str | None):
        if cls._PoolCleanupFailuresTotal is None:
            cls._PoolCleanupFailuresTotal = Counter(
                "pool_cleanup_failures_total",
                "Total number of inference pool cleanup failures",
                ["pool_id"],
            )
        cls._PoolCleanupFailuresTotal.labels(pool_id=pool_id or "").inc()

    def __init__(
        self,
        settings: Settings,
        env: Environment | None = None,
        pool_gid: str | None = None,
        on_worker_stop: Sequence[InferencePoolHook] = [],
        on_worker_load: Sequence[WorkerModelHook] = [],
        on_worker_unload: Sequence[WorkerModelHook] = [],
        model_capacity: ModelCapacity | None = None,
    ):
        self._on_worker_stop = on_worker_stop
        self._on_worker_load = on_worker_load
        self._on_worker_unload = on_worker_unload
        self._env = env
        self._pool_gid = pool_gid
        self._workers: dict[int, Worker] = {}
        # Acquisition owners are distinct from registered/routable workers.
        # Close and SIGCHLD must see them before dispatch can safely use them.
        self._starting_workers: dict[int, Worker] = {}
        self._unstarted_workers: set[Worker] = set()
        self._start_task: asyncio.Task | None = None
        self._started = False
        self._initialization_error: BaseException | None = None
        self._cleanup_error: BaseException | None = None
        # Replay holds committed configuration. Staged/pending replacements
        # also own resources, so this inventory alone cannot decide pool lifetime.
        self._worker_registry = WorkerRegistry()
        self._pending_reload: dict[tuple[str, str], MLModel] = {}
        self._closing = False
        self._close_task: asyncio.Task | None = None
        # Confirmed-exit workers can still own unretired queues while a later
        # incarnation reuses their PID. Keep both resource owners by identity.
        self._closing_workers: dict[int, Worker] = {}
        self._restart_tasks: set[asyncio.Task] = set()
        self._restart_lock = asyncio.Lock()
        self._recovery_task: asyncio.Task | None = None
        self._staged: dict[ParallelModel, asyncio.Future] = {}
        self._quarantined_workers: dict[int, Worker] = {}
        self._retired_models: WeakSet[MLModel] = WeakSet()
        self._operation_lock = asyncio.Lock()
        self._settings = settings.model_copy(deep=True)
        self._model_capacity = (
            model_capacity
            if model_capacity is not None
            else ModelCapacity(settings.model_memory_budgets)
        )
        self._memory_reservations: set[MemoryReservation] = set()
        self._load_reservations: dict[str, MemoryReservation] = {}
        self._worker_reservations: dict[Worker, MemoryReservation] = {}
        self._unassigned_worker_reservations: set[MemoryReservation] = set()
        self._response_queue: Queue[ModelResponseMessage] | None = None
        self._owned_dispatcher: Dispatcher | None = None
        self._transport_directory: TemporaryDirectory[str] | None = None

    @property
    def _responses(self) -> "Queue[ModelResponseMessage]":
        assert self._response_queue is not None
        return self._response_queue

    @property
    def _dispatcher(self) -> Dispatcher:
        assert self._owned_dispatcher is not None
        return self._owned_dispatcher

    @defer_cancellation(lambda self: self._settings.model_operation_timeout)
    async def start(self) -> None:
        """Activate only after a manager has retained this lightweight owner."""
        if self._closing:
            raise InferencePoolUnavailable(self.name)
        if self._start_task is None:
            self._start_task = create_task_independent(self._start())
        try:
            await asyncio.shield(self._start_task)
        except (Exception, asyncio.CancelledError) as primary:
            self._initialization_error = primary
            try:
                await self.close()
            except (Exception, asyncio.CancelledError) as cleanup:
                self._cleanup_error = cleanup
                setattr(primary, "cleanup_error", cleanup)
            raise

    @with_operation_lock(lambda self: self._operation_lock)
    @defer_cancellation(lambda self: self._settings.model_operation_timeout)
    async def _start(self) -> None:
        await self._activate()
        if self._closing:
            raise InferencePoolUnavailable(self.name)
        self._started = True

    async def _activate(self) -> None:
        if self._closing:
            raise InferencePoolUnavailable(self.name)
        reservations = self._model_capacity.reserve_workers(
            self._settings.model_memory_worker_overhead,
            self._settings.parallel_workers,
            self.name,
        )
        self._unassigned_worker_reservations.update(
            reservation for reservation in reservations if reservation is not None
        )
        configure_inference_pool(self._settings)
        self._response_queue = Queue()
        if self._settings.parallel_inference_transport == "zmq":
            from .zmq import create_endpoint

            # Only endpoint strings cross spawn. The parent owns the private
            # directory until workers and the response transport have stopped.
            self._transport_directory = TemporaryDirectory(prefix="mlserver-ipc-")
            reply = create_endpoint(Path(self._transport_directory.name), "r")
            setattr(self._responses, "_zmq_reply_endpoint", reply)
        self._owned_dispatcher = Dispatcher(
            self._workers,
            self._responses,
            model_operation_timeout=self._settings.model_operation_timeout,
            worker_start_timeout=self._settings.worker_start_timeout,
        )
        self._dispatcher.start()
        for reservation in reservations:
            if self._closing:
                raise InferencePoolUnavailable(self.name)
            worker = (
                _spawn_worker(self, reservation)
                if reservation is not None
                else _spawn_worker(self)
            )
            assert worker.pid is not None
            self._workers[worker.pid] = worker
            self._starting_workers.pop(worker.pid, None)
            self._dispatcher.on_worker_ready(worker)

    @property
    def env_hash(self) -> str | None:
        if not self._env:
            return None

        return self._env.env_hash

    @property
    def pool_gid(self) -> str | None:
        return self._pool_gid

    @property
    def name(self) -> str:
        if self.env_hash:
            return f"inference pool with hash '{self.env_hash}'"

        if self._pool_gid:
            return f"inference pool with GID '{self._pool_gid}'"

        return "default inference pool"

    async def on_worker_stop(self, pid: int, exit_code: int):
        # If the inference pool is closing, or the current worker
        # is not in this inference pool, worker stop handling
        # should be skipped
        for closing in self._closing_workers.values():
            if closing.pid == pid and closing.exitcode is None:
                closing.record_exit(exit_code)
                return
        if pid not in self._workers:
            # Registration may be waiting for the dispatcher lock. Its startup
            # task still owns this child, including waitpid's confirmed status.
            starting = self._starting_workers.get(pid)
            if starting is not None:
                starting.record_exit(exit_code)
            for worker in self._unstarted_workers:
                if worker.pid == pid:
                    worker.record_exit(exit_code)
            return

        worker = self._workers[pid]
        worker.record_exit(exit_code)
        logger.warning(
            f"Worker with PID {worker.pid} on {self.name} stopped "
            f"unexpectedly with exit code {exit_code}. "
            "Triggering worker restart..."
        )

        # Dispatcher revocation removes active ownership and can then raise
        # during socket cleanup. Retain retirement before that fallible step.
        self._closing_workers[id(worker)] = worker
        failures: list[BaseException] = []
        try:
            try:
                self._dispatcher.on_worker_stop(worker, exit_code)
            except (Exception, asyncio.CancelledError) as error:
                failures.append(error)
            if self._workers.get(pid) is worker:
                del self._workers[pid]
            # Best effort execution of on worker stop hooks
            try:
                results = await asyncio.gather(
                    *[callback(worker) for callback in self._on_worker_stop],
                    return_exceptions=True,
                )
                failures.extend(r for r in results if isinstance(r, BaseException))
            except (Exception, asyncio.CancelledError) as error:
                failures.append(error)
        finally:
            # The child has already been reaped by the SIGCHLD handler. Clean
            # up the parent-side queue resources before discarding the worker.
            try:
                await worker.retire_queues(self._settings.parallel_workers_timeout)
            except (Exception, asyncio.CancelledError) as error:
                # Keep the existing logged/retained result for an ordinary
                # queue-only failure. Revocation/hook failure still exposes
                # this secondary error; genuine cancellation must propagate.
                if failures or isinstance(error, asyncio.CancelledError):
                    failures.append(error)
                else:
                    self._cleanup_error = error
                logger.error(
                    f"Queue cleanup for worker {pid} remains owned until close",
                    exc_info=True,
                )
            else:
                self._closing_workers.pop(id(worker), None)
                self._release_worker_reservation(worker)

            # Restart independently of the signal handler and its inherited
            # timeout context. Keep each owner until its result is observed.
            if not self._closing:
                task = create_task_independent(self._safe_start_worker())
                self._restart_tasks.add(task)
                task.add_done_callback(self._restart_tasks.discard)
        if failures:
            self._cleanup_error = failures[0]
            if len(failures) > 1:
                setattr(failures[0], "cleanup_error", failures[1])
            self._increment_cleanup_failure_metric(self.env_hash or self._pool_gid)
            raise failures[0]

    async def _safe_start_worker(self):
        """
        Fire-and-forget worker restart for use with asyncio.create_task.
        Logs failures rather than raising.
        """
        # Jitter before spawning: rate-limits rapid fork cycles and guarantees
        # a lock-free window so operator unloads can break a crash loop
        await asyncio.sleep(random.uniform(0.5, 2.0))
        if self._closing:
            return
        if self._staged or self._recovery_task is not None:
            # The dependency may outlast worker initialization's deadline.
            # Transfer the obligation to another retained owner; do not turn
            # dependency expiry into a dropped replacement or a busy retry.
            task = create_task_independent(self._finish_restart())
            self._restart_tasks.add(task)
            task.add_done_callback(self._restart_tasks.discard)
            return
        await self._finish_restart()

    async def _finish_restart(self) -> None:
        # Serialize replacement owners and retain one cancellable owner while
        # temporary capacity exhaustion is resolved. This is a single retry
        # obligation per pool with capped exponential backoff, not a queue of
        # restart attempts.
        async with self._restart_lock:
            delay = 0.5
            while not self._closing:
                if self._live_worker_count() >= self._settings.parallel_workers:
                    return
                try:
                    await self._start_worker()
                    return
                except ModelCapacityExhausted:
                    logger.warning(
                        "Replacement worker for %s is waiting for model memory "
                        "capacity; retrying with backoff",
                        self.name,
                        exc_info=True,
                    )
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, 5.0)
                except Exception:
                    logger.error(
                        f"Failed to start replacement worker on {self.name}",
                        exc_info=True,
                    )
                    return

    def _live_worker_count(self) -> int:
        owners = {
            *self._workers.values(),
            *self._starting_workers.values(),
            *self._closing_workers.values(),
            *self._unstarted_workers,
        }
        return sum(
            worker.pid is not None and worker.exitcode is None for worker in owners
        )

    async def _start_worker(self) -> Worker | None:
        # Wait without the pool lock: lifecycle completion may need that lock.
        # Recheck after acquisition because new preparation can arrive meanwhile.
        while not self._closing:
            if self._staged:
                await asyncio.gather(
                    *[asyncio.shield(f) for f in self._staged.values()]
                )
            await self._settle_recovery()
            async with self._operation_lock:
                if self._closing:
                    return None
                if self._staged or self._recovery_task is not None:
                    continue
                return await self._initialize_worker()
        return None

    @defer_cancellation(
        lambda self, *args, **kwargs: self._settings.worker_start_timeout
    )
    async def _initialize_worker(self) -> Worker | None:
        if self._closing:
            return None
        if self._model_capacity.enabled:
            if self._live_worker_count() >= self._settings.parallel_workers:
                raise ModelCapacityExhausted("No unused worker memory reservation slot")
        reservation = self._model_capacity.reserve_recovery(
            [
                *self._worker_registry.models,
                *[model.settings for model in self._pending_reload.values()],
            ],
            self.name,
            self._settings.model_memory_worker_overhead,
        )
        # Spawn may acquire queues or expose a child before returning. The
        # operation lock serializes attempts; select only this attempt's new
        # owner, leaving older failed cleanup and healthy siblings untouched.
        unstarted = self._unstarted_workers.copy()
        try:
            worker = (
                _spawn_worker(self, reservation)
                if reservation is not None
                else _spawn_worker(self)
            )
        except (Exception, asyncio.CancelledError) as primary:
            for candidate in self._unstarted_workers - unstarted:
                if reservation is not None:
                    self._worker_reservations[candidate] = reservation
                try:
                    await self._rollback_worker(candidate)
                except (Exception, asyncio.CancelledError) as cleanup:
                    setattr(primary, "cleanup_error", cleanup)
                    logger.error(
                        "Replacement acquisition rollback failed; owner retained",
                        exc_info=True,
                    )
            if (
                reservation is not None
                and reservation not in self._worker_reservations.values()
            ):
                reservation.release()
            raise
        assert worker.pid is not None
        if reservation is not None:
            self._worker_reservations[worker] = reservation
        # Own the PID before registration can suspend, without making this
        # child routable or eligible for lifecycle update broadcasts.
        self._starting_workers[worker.pid] = worker
        logger.info(f"Starting new worker with PID {worker.pid} on {self.name}...")

        # Phase 1/2 replay runs inside the dispatcher lock via on_worker_start
        # to ensure no concurrent dispatch_update can reach the replacement
        # worker in an inconsistent state during initialization
        replay = self._replay_worker(worker)
        try:
            await self._dispatcher.on_worker_start(worker, replay)
            if not self._closing:
                exit_code = worker.exitcode
                if exit_code is not None:
                    # Empty replay can complete without receiving a response.
                    # Observe a dead child instead of publishing it as ready;
                    # this also handles an exit polled before the SIGCHLD task.
                    await self.on_worker_stop(worker.pid, exit_code)
                    raise WorkerStop(exit_code)
        except (Exception, asyncio.CancelledError) as primary:
            # Replay can fail through an operation error, timeout, or
            # cancellation. In every case the replacement worker is not safe
            # to publish as ready.
            try:
                await self._rollback_worker(worker)
            except (Exception, asyncio.CancelledError) as cleanup:
                setattr(primary, "cleanup_error", cleanup)
                logger.error(
                    "Replacement rollback failed; owner retained", exc_info=True
                )
            raise
        finally:
            # A deadline while waiting for dispatcher registration may leave
            # replay unawaited. Startup has settled, so it cannot run later.
            replay.close()
            if self._starting_workers.get(worker.pid) is worker:
                self._starting_workers.pop(worker.pid, None)

        if not self._closing:
            owned = self._worker_reservations.get(worker)
            if owned is not None and not owned.finish_recovery():
                self._worker_reservations.pop(worker, None)
            self._dispatcher.on_worker_ready(worker)
            logger.info(
                f"New worker with PID {worker.pid} on {self.name} is now ready."
            )
        else:
            assert worker.pid is not None
            if not worker.queues_retired:
                self._closing_workers[id(worker)] = worker
            self._dispatcher.revoke_worker(worker, -1)
            return None
        return worker

    def _release_worker_reservation(self, worker: Worker) -> None:
        reservation = self._worker_reservations.pop(worker, None)
        if reservation is not None:
            reservation.release()

    async def _rollback_worker(self, worker: Worker) -> None:
        # Transfer before revocation: it can remove the active entry and fail.
        # An unresolved socket remains owned by the transport independently.
        if not worker.queues_retired:
            self._closing_workers[id(worker)] = worker
        # Acquisition can fail before a PID exists. Drop its earlier slot only
        # after the retirement owner above can manage those partial resources.
        self._unstarted_workers.discard(worker)
        failures: list[BaseException] = []
        try:
            self._dispatcher.revoke_worker(worker, -1)
        except (Exception, asyncio.CancelledError) as error:
            failures.append(error)
        # Close joins accepted startup and sweeps these retained workers. If it
        # already took ownership, do not start a competing native retirement.
        if not self._closing and not worker.queues_retired:
            try:
                # Partial queue allocation has no PID. It still needs parent
                # resource cleanup, without claiming a child ever existed.
                if worker.pid is not None and worker.exitcode is None:
                    worker.kill()
                    await asyncio.to_thread(
                        worker.join, self._settings.parallel_workers_timeout
                    )
                if worker.pid is not None and worker.exitcode is None:
                    raise RuntimeError(f"Worker {worker.pid} has not confirmed exit")
                if worker.pid is not None:
                    try:
                        self._dispatcher.retire_worker_load_settlements(worker.pid)
                    except (Exception, asyncio.CancelledError) as error:
                        failures.append(error)
                await worker.retire_queues(self._settings.parallel_workers_timeout)
                self._release_worker_reservation(worker)
            except (Exception, asyncio.CancelledError) as error:
                failures.append(error)
            else:
                self._closing_workers.pop(id(worker), None)
        if failures:
            self._cleanup_error = failures[0]
            if len(failures) > 1:
                setattr(failures[0], "cleanup_error", failures[1])
            raise failures[0]

    async def _replay_worker(self, worker: Worker):
        """
        Replay all model state to a replacement worker. Runs inside the
        dispatcher lock (via on_worker_start) so no concurrent dispatch_update
        can interleave with initialization.
        """
        # If the pool started closing while waiting for the lock, skip replay.
        if self._closing:
            return

        # Replay committed state before staged reloads. A preparation helper
        # admits one job with no queue, so await each load before submitting
        # another to this worker. Keep failures within their replay phase.
        phases = (
            list(self._worker_registry.models),
            [model.settings for model in self._pending_reload.values()],
        )
        for models in phases:
            failures: list[Exception] = []
            for model_settings in models:
                if self._closing:
                    return
                try:
                    await self._dispatcher.dispatch_update_to_worker(
                        worker,
                        ModelUpdateMessage.model_validate(
                            {
                                "update_type": ModelUpdateType.Load,
                                "model_settings": model_settings,
                            }
                        ),
                    )
                except Exception as error:
                    failures.append(error)
            if failures:
                raise failures[0]

    def _model_key(self, model_settings: ModelSettings) -> tuple[str, str]:
        return (model_settings.name, model_settings.version or "")

    @with_operation_lock(lambda self, *args, **kwargs: self._operation_lock)
    @defer_cancellation(
        lambda self, *args, **kwargs: self._settings.model_operation_timeout
    )
    async def load_model(self, model: MLModel) -> MLModel:
        if self._closing:
            raise InferencePoolUnavailable(self.name)
        await self._settle_recovery()
        reload = self.has_model(model.settings)
        # Replay only committed fresh loads. Reloads are staged only after
        # every live worker acknowledges preparation.
        prepared: ModelUpdateMessage | None = None
        parallel_model: ParallelModel | None = None
        reservation = model._memory_reservation
        if reservation is not None:
            # Rejection of an existing owner must not retire it. Claiming also
            # excludes another pool using this candidate while still preparing.
            reservation.claim_for_pool(
                self._model_capacity, self._settings.parallel_workers, self
            )
        try:
            load_message = ModelUpdateMessage(
                update_type=ModelUpdateType.Load,
                model_settings=model.settings,  # type: ignore
                rollback=reload,
            )
            if reservation is None:
                reservation = self._model_capacity.reserve(
                    model.settings, self._settings.parallel_workers, pool=self.name
                )
                if reservation is not None:
                    reservation.claim_for_pool(
                        self._model_capacity, self._settings.parallel_workers, self
                    )
            if reservation is not None:
                model._memory_reservation = reservation
                self._memory_reservations.add(reservation)
                self._load_reservations[load_message.id] = reservation
                reservation.check_settings(model.settings)
            await self._dispatch_owned(load_message, model)
            prepared = load_message
            if self._closing:
                raise InferencePoolUnavailable(self.name)
            self._retired_models.discard(model)
            parallel_model = self._wrap(model)
            hook = _model_load_hook.get()
            if hook is not None:
                # The pool hook is preparation, not frontend publication. Replay
                # waits for the registry to finish every subsequent hook as well.
                self._staged[parallel_model] = (
                    asyncio.get_running_loop().create_future()
                )
                if reload and hook.load_owner is not None:
                    # Workers keep selecting the old version until their unload
                    # update promotes the prepared replacement.
                    parallel_model._confirm_worker_swap = (
                        hook.load_owner.require_worker_swap()
                    )
                parallel_model._on_load_complete = lambda: self._commit_model(
                    parallel_model, reload
                )
                parallel_model._on_load_failed = lambda: self._abandon_model(
                    parallel_model, load_message
                )
            else:
                self._commit_model(parallel_model, reload)
            return parallel_model
        except (Exception, asyncio.CancelledError):
            self._retire(model)
            if prepared is not None and not self._closing:
                # Worker preparation succeeded, but wrapper construction or
                # frontend staging did not transfer ownership. Ordinary unload
                # could publish that abandoned worker replacement. Quarantine
                # and acknowledge rollback before any later mutation/replay.
                self._recover_prepared(prepared)
            if parallel_model is not None:
                self._release_stage(parallel_model)
            raise

    def _release_stage(self, model: ParallelModel) -> None:
        future = self._staged.pop(model, None)
        if future is not None and not future.done():
            future.set_result(None)

    def _commit_model(self, model: ParallelModel, reload: bool) -> None:
        if self._closing:
            raise InferencePoolUnavailable(self.name)
        if model._memory_reservation is not None:
            model._memory_reservation.activate()
        if reload:
            self._pending_reload[self._model_key(model.settings)] = model
            if model in self._staged:
                model.ready = True
        else:
            self._worker_registry.add(model.settings)
        self._release_stage(model)

    def _abandon_model(self, model: ParallelModel, message: ModelUpdateMessage) -> None:
        if model not in self._staged:
            return
        self._retire(model)
        self._recover_prepared(message)
        self._release_stage(model)

    def _recover_prepared(self, message: ModelUpdateMessage) -> None:
        dispatch: asyncio.Future[DispatchUpdateSettlement] = (
            asyncio.get_running_loop().create_future()
        )
        dispatch.set_result(DispatchUpdateSettlement([]))
        self._begin_recovery(dispatch, message)

    @with_operation_lock(lambda self, *args, **kwargs: self._operation_lock)
    @defer_cancellation(
        lambda self, *args, **kwargs: self._settings.model_operation_timeout
    )
    async def unload_model(self, model: MLModel) -> MLModel:
        if self._closing:
            raise InferencePoolUnavailable(self.name)
        await self._settle_recovery()
        reservation = model._memory_reservation
        if reservation is None and self._model_capacity.enabled:
            raise ModelValidationError(
                "Budgeted model unloads require the model's reservation owner"
            )
        if reservation is not None and reservation._pool_owner is not self:
            # No native work belongs to this pool, or rollback already settled
            # for this candidate. Another wrapper must not unload the old model
            # by name, nor release another owner's reservation.
            return model
        if model in self._retired_models:
            self._release_model_reservation(model._memory_reservation)
            return self._wrap(model)
        key = self._model_key(model.settings)
        pending_model = self._pending_reload.pop(key, None)
        rollback = pending_model is not None and not pending_model.ready
        if pending_model is not None and not rollback:
            # This is the publication point for replay. A later failure while
            # releasing the old instance must preserve the new settings.
            self._worker_registry.add(pending_model.settings)
        elif pending_model is None:
            self._worker_registry.remove(model.settings)
        self._retire(model)
        unload_message = ModelUpdateMessage(
            update_type=ModelUpdateType.Unload,
            model_settings=model.settings,  # type: ignore
            rollback=rollback,
        )
        await self._dispatch_owned(
            unload_message,
            on_confirmed=(
                pending_model._confirm_worker_swap
                if isinstance(pending_model, ParallelModel) and not rollback
                else None
            ),
        )
        self._release_model_reservation(model._memory_reservation)

        # Wrap the model in the ParallelModel class so that the main process
        # does not load/unload the model (only done on workers)
        if isinstance(model, ParallelModel):
            return model
        return ParallelModel(model, self._dispatcher)

    def _wrap(self, model: MLModel) -> ParallelModel:
        wrapped = (
            model
            if isinstance(model, ParallelModel)
            else ParallelModel(model, self._dispatcher)
        )
        wrapped._memory_reservation = model._memory_reservation
        return wrapped

    def _release_model_reservation(self, reservation: MemoryReservation | None) -> None:
        if reservation is not None:
            reservation.release_from_pool(self)
            self._memory_reservations.discard(reservation)
            for message_id, owned in list(self._load_reservations.items()):
                if owned is reservation:
                    del self._load_reservations[message_id]

    def _retire(self, model: MLModel) -> None:
        self._retired_models.add(model)
        if isinstance(model, ParallelModel):
            self._retired_models.add(model._model)

    async def _settle_recovery(self) -> None:
        while self._recovery_task is not None:
            task = self._recovery_task
            await asyncio.shield(task)
            if self._recovery_task is task:
                self._recovery_task = None

    async def _dispatch_owned(
        self,
        message: ModelUpdateMessage,
        candidate: MLModel | None = None,
        *,
        on_confirmed: Callable[[], None] | None = None,
    ) -> None:
        # A frontend deadline cannot cancel an update already delivered to an
        # independent process. Keep the response waiter until it settles.
        observers = _RecoveryObservers()

        def late_settled(outcome: _LoadOutcome) -> None:
            observers.settle_late(outcome)

        def register_observer(on_settled: _LoadObserver) -> None:
            # Diagnostic notification does not release recovery ownership.
            # A late frontend observer must receive any already-known failure,
            # even while rollback or another diagnostic obligation is pending.
            outcome = _merge_load_outcomes(observers.outcome, observers.late_outcome)
            if (
                outcome is not None
                and outcome.error is not None
                and not outcome.interrupted
            ) or (
                observers.settled
                and (
                    observers.deferred_loads == 0 or observers.late_outcome is not None
                )
            ):
                on_settled(outcome)
                return
            observers.append(on_settled)

        hook = _model_load_hook.get()

        def remember_load_settlement(error: BaseException) -> None:
            if hook is None or hook.owner is None or candidate is None:
                return
            hook.remember(error, register_observer)
            if isinstance(error, asyncio.CancelledError) and hook.owner.cancelling():
                # A callback can run in a child TaskGroup task. Its
                # CancelledError is not guaranteed to be the same object that
                # reaches the frontend hook, so retain an identity key for the
                # exact candidate when the frontend owner is also cancelling.
                # A hook that handles its own child cancellation must not
                # attribute that child to the frontend attempt.
                hook.cancelled_candidates[id(candidate)] = register_observer

        if (
            message.update_type == ModelUpdateType.Load
            and candidate is not None
            and hook is not None
            and hook.owner is not None
        ):
            # Register before the worker update is delivered. A retained worker
            # preparation may settle before the normal response reaches the
            # parent queue; the dispatcher buffers that message until recovery
            # reports how many workers were retained.
            self._dispatcher.register_load_settlement(message.id, late_settled)

        dispatch = asyncio.create_task(self._dispatcher.dispatch_update(message))
        if on_confirmed is not None:
            # The caller may time out while the broadcast is still in flight.
            # Only its confirmed result can release this generation's gate.
            def confirm_worker_swap(
                done: asyncio.Task[DispatchUpdateSettlement],
            ) -> None:
                if (
                    not done.cancelled()
                    and done.exception() is None
                    and done.result().primary_error is None
                ):
                    on_confirmed()

            dispatch.add_done_callback(confirm_worker_swap)
        settlement: DispatchUpdateSettlement | None = None
        try:
            settlement = await asyncio.shield(dispatch)
            if message.update_type == ModelUpdateType.Load:
                self._dispatcher.configure_load_settlement(
                    message.id,
                    settlement.deferred_loads,
                    settlement.deferred_workers,
                )
            if settlement.primary_error is not None:
                if (
                    message.update_type == ModelUpdateType.Load
                    and settlement.load_outcome is not None
                    and settlement.load_outcome.interrupted
                ):
                    # Preserve the primary error and mark the load as
                    # uncertain so the frontend does not record a confirmed
                    # model failure for a worker deadline/transport stop.
                    setattr(settlement.primary_error, "_interrupted", True)
                elif (
                    message.update_type == ModelUpdateType.Load
                    and settlement.load_outcome is not None
                    and settlement.load_outcome.error is not None
                    and getattr(settlement.primary_error, "_interrupted", False)
                ):
                    # A different worker may have confirmed a runtime load
                    # failure even when the first error was an interruption.
                    # Keep the primary exception for the caller, but let the
                    # registry record the confirmed aggregate outcome.
                    setattr(settlement.primary_error, "_interrupted", False)
                raise settlement.primary_error
        except (Exception, asyncio.CancelledError) as error:
            if isinstance(error, asyncio.CancelledError) or (
                message.update_type == ModelUpdateType.Load
                and settlement is not None
                and settlement.deferred_loads > 0
            ):
                remember_load_settlement(error)
            self._begin_recovery(dispatch, message, observers)
            raise
        except BaseException:
            self._dispatcher.forget_load_settlement(message.id)
            raise

    def _begin_recovery(
        self,
        dispatch: asyncio.Future[DispatchUpdateSettlement],
        message: ModelUpdateMessage,
        observers: _RecoveryObservers | None = None,
    ) -> None:
        # Selection can run on a foreign prediction loop. Capture and withdraw
        # the routing snapshot under the same lock used to select a worker.
        self._quarantined_workers.update(self._dispatcher.pause_routing())
        logger.debug("Starting model-update recovery on %s", self.name)
        previous = self._recovery_task

        async def recover():
            if previous is not None:
                await previous
            await self._recover_update(dispatch, message, observers)

        self._recovery_task = create_task_independent(recover())
        self._recovery_task.add_done_callback(self._recovery_done)

    def _recovery_done(self, task: asyncio.Task) -> None:
        if task.cancelled() or task.exception() is not None:
            logger.error(
                f"Recovery of {self.name} failed; pool remains quarantined "
                "and owned until close.",
                exc_info=None if task.cancelled() else task.exception(),
            )

    async def _recover_update(
        self,
        dispatch: asyncio.Future[DispatchUpdateSettlement],
        message: ModelUpdateMessage,
        observers: _RecoveryObservers | None = None,
    ) -> None:
        failed = None
        settlement: DispatchUpdateSettlement | None = None
        try:
            settlement = await dispatch
            failed = settlement.primary_error if settlement is not None else None
        except (Exception, asyncio.CancelledError) as error:
            failed = error
            self._dispatcher.forget_load_settlement(message.id)
        try:
            if message.update_type == ModelUpdateType.Load:
                if settlement is not None:
                    if isinstance(observers, _RecoveryObservers):
                        observers.deferred_loads = settlement.deferred_loads
                    self._dispatcher.configure_load_settlement(
                        message.id,
                        settlement.deferred_loads,
                        settlement.deferred_workers,
                    )
            if self._closing:
                return
            if message.update_type == ModelUpdateType.Load:
                # Settlement alone is insufficient: partial success may have left
                # staged instances on some workers. Restore the old committed state
                # with acknowledged cleanup before allowing any routing or replay.
                rollback_settlement = await self._dispatcher.dispatch_update(
                    ModelUpdateMessage(
                        update_type=ModelUpdateType.Unload,
                        model_settings=message.model_settings,  # type: ignore
                        rollback=message.rollback,
                    )
                )
                if rollback_settlement.primary_error is not None:
                    raise rollback_settlement.primary_error
                self._release_model_reservation(self._load_reservations.get(message.id))
            elif failed is not None:
                # An unacknowledged unload is unsafe to replay by name: a second
                # unload could remove the replacement which the first committed.
                # Preserve ownership and the failure instead of guessing state.
                raise failed
            if not self._closing and asyncio.current_task() is self._recovery_task:
                for pid, worker in self._quarantined_workers.items():
                    if self._workers.get(pid) is worker:
                        self._dispatcher.on_worker_ready(worker)
                self._quarantined_workers.clear()
                logger.debug("Completed model-update recovery on %s", self.name)
        finally:
            if observers is not None:
                outcome = (
                    settlement.load_outcome
                    if settlement is not None
                    and message.update_type == ModelUpdateType.Load
                    else None
                )
                if isinstance(observers, _RecoveryObservers):
                    observers.outcome = outcome
                    observers.settled = True
                    if observers.late_outcome is not None:
                        observers.late_outcome = _merge_load_outcomes(
                            observers.outcome, observers.late_outcome
                        )
                        outcome = observers.late_outcome
                    notify = (
                        not observers.deferred_loads
                        or (
                            outcome is not None
                            and outcome.error is not None
                            and not outcome.interrupted
                        )
                        or observers.late_outcome is not None
                    )
                else:
                    notify = True
                if notify:
                    for observer in list(observers or []):
                        observer(outcome)
                    if isinstance(observers, _RecoveryObservers):
                        observers.clear()

    def has_model(self, model_settings: ModelSettings) -> bool:
        return self._worker_registry.has_model(model_settings)

    def empty(self) -> bool:
        # Replay inventory excludes preparation, but those accepted operations
        # still own the pool. Do not auto-close it between staging and commit.
        # An abandoned update alone can retire through close(), which retains
        # recovery and confirms worker exit. Registry callers check
        # this under their pool lifecycle lock; these owner transfers do not yield.
        return (
            len(self._worker_registry) == 0
            and not self._staged
            and not self._pending_reload
        )

    async def close(self) -> None:
        if self._close_task is None:
            self._closing = True
            # Dependency/lock waiters have not accepted native initialization.
            # Accepted initialization retains its existing deferred cancellation
            # boundary and completes (or times out) before this owner joins it.
            for task in list(self._restart_tasks):
                task.cancel()
            for model in list(self._staged):
                self._release_stage(model)
            self._close_task = create_task_independent(self._close())
            self._close_task.add_done_callback(self._close_done)
        await asyncio.shield(self._close_task)

    def _close_done(self, task: asyncio.Task) -> None:
        if task.cancelled() or task.exception() is not None:
            logger.error(
                f"Close of {self.name} failed; result and resources retained.",
                exc_info=None if task.cancelled() else task.exception(),
            )

    async def _close(self) -> None:
        cleanup_errors: list[BaseException] = []
        # Existing accepted operations get their configured window to settle.
        # If they stall, closure escalates to process exit rather than waiting
        # forever on a frontend lifecycle lock.
        try:
            await asyncio.wait_for(
                self._operation_lock.acquire(), self._settings.model_operation_timeout
            )
        except asyncio.TimeoutError:
            logger.error(f"Lifecycle lock did not drain while closing {self.name}")
        else:
            self._operation_lock.release()

        if self._start_task is not None:
            try:
                await asyncio.wait_for(
                    asyncio.shield(self._start_task),
                    self._settings.model_operation_timeout,
                )
            except (Exception, asyncio.CancelledError):
                # A settled initialization error is the primary failure, not
                # a cleanup failure. An unsettled task still owns activation.
                if not self._start_task.done():
                    cleanup_errors.append(RuntimeError("Pool activation remains owned"))

        # Best effort cleanup, including partially acquired resources.
        try:
            await self._close_workers()
        except (Exception, asyncio.CancelledError) as e:
            logger.error(
                f"Failed to fully cleanup workers on {self.name}",
                exc_info=True,
            )
            cleanup_errors.append(e)

        try:
            if self._response_queue is not None:
                await terminate_queue(self._responses)
        except (Exception, asyncio.CancelledError) as e:
            logger.error(
                f"Failed to terminate response queue on {self.name}",
                exc_info=True,
            )
            cleanup_errors.append(e)

        try:
            if self._owned_dispatcher is not None:
                await self._dispatcher.stop(self._settings.parallel_workers_timeout)
        except (Exception, asyncio.CancelledError) as e:
            logger.error(
                f"Failed to stop dispatcher on {self.name}",
                exc_info=True,
            )
            cleanup_errors.append(e)

        try:
            # The dispatcher's executor may still be reading this handle.
            # Stop and join that reader before closing the queue.
            if self._response_queue is not None:
                self._responses.close()
                feeder = getattr(self._responses, "_thread", None)
                if feeder is not None:
                    await asyncio.to_thread(
                        feeder.join, self._settings.parallel_workers_timeout
                    )
                    if feeder.is_alive():
                        raise RuntimeError("Response queue writer remains owned")
        except (Exception, asyncio.CancelledError) as e:
            logger.error(
                f"Failed to close response queue on {self.name}",
                exc_info=True,
            )
            cleanup_errors.append(e)

        if self._recovery_task is not None:
            try:
                await asyncio.wait_for(
                    asyncio.shield(self._recovery_task),
                    self._settings.model_operation_timeout,
                )
            except (Exception, asyncio.CancelledError) as error:
                cleanup_errors.append(error)
        if self._restart_tasks:
            results = await asyncio.gather(*self._restart_tasks, return_exceptions=True)
            cleanup_errors.extend(
                r
                for r in results
                if isinstance(r, BaseException)
                and not isinstance(r, asyncio.CancelledError)
            )
        if self._closing_workers:
            # Startup may register after the first sweep (for example while
            # waiting for the dispatcher lock). No restart can spawn now;
            # collect transferred owners with the same bounded exit checks.
            try:
                await self._close_workers()
            except (Exception, asyncio.CancelledError) as error:
                cleanup_errors.append(error)

        # The pool is terminal after close. No model state can be replayed or
        # rolled back, so release the tracking references after cleanup.
        self._worker_registry.clear()
        self._pending_reload.clear()

        if self._closing_workers or self._unstarted_workers:
            cleanup_errors.append(
                RuntimeError("Worker cleanup remains owned after restart settlement")
            )
        for reservation in self._unassigned_worker_reservations:
            reservation.release()
        self._unassigned_worker_reservations.clear()
        if cleanup_errors:
            # Track cleanup failures
            self._increment_cleanup_failure_metric(self.env_hash or self._pool_gid)
            raise cleanup_errors[0]

        if self._transport_directory is not None:
            # Its endpoints are resources of the workers and dispatcher. Retain
            # their directory too if cleanup did not confirm their release.
            self._transport_directory.cleanup()

        if self._env is not None:
            # Release before the registry allows this hash to be reused.
            # On failed/uncertain close the environment remains owned above.
            self._env.close()
        # Terminal close confirmed workers, transports and parent resources.
        # Failed close keeps these promises inspectable rather than crediting
        # a caller whose shutdown wait merely expired.
        for reservation in list(self._memory_reservations):
            self._release_model_reservation(reservation)
        for worker in list(self._worker_reservations):
            self._release_worker_reservation(worker)

    async def _close_workers(self) -> None:
        cleanup_errors: list[BaseException] = []
        for worker in list(self._unstarted_workers):
            if worker.pid is not None:
                self._closing_workers[id(worker)] = worker
                self._unstarted_workers.discard(worker)
                continue
            try:
                await worker.retire_queues(self._settings.parallel_workers_timeout)
                self._unstarted_workers.discard(worker)
            except (Exception, asyncio.CancelledError) as error:
                cleanup_errors.append(error)
        self._closing_workers.update(
            (id(w), w) for w in self._starting_workers.values()
        )
        self._closing_workers.update((id(w), w) for w in self._workers.values())
        for worker in list(self._closing_workers.values()):
            pid = worker.pid
            if pid is None:
                # Failed acquisition can transfer real queues here before a
                # process exists. None is not a live-child exit status; release
                # parent resources without stop/kill/join or worker-stop hooks.
                try:
                    await worker.retire_queues(self._settings.parallel_workers_timeout)
                except (Exception, asyncio.CancelledError) as error:
                    cleanup_errors.append(error)
                else:
                    self._closing_workers.pop(id(worker), None)
                continue
            # Quarantine first, retaining the owner until process exit and
            # parent queue retirement are confirmed. A kill is only a request.
            try:
                if self._owned_dispatcher is not None:
                    # Revoke routing immediately, but leave deferred load
                    # obligations correlated until the response channel has
                    # drained or dispatcher shutdown invalidates them.
                    self._dispatcher.revoke_worker(worker, -1)
            except (Exception, asyncio.CancelledError) as error:
                # Revocation/socket cleanup failure must not skip confirming
                # this child's exit or attempting independent worker cleanup.
                cleanup_errors.append(error)
            try:
                if worker.exitcode is None:
                    await asyncio.wait_for(
                        worker.stop(), self._settings.parallel_workers_timeout
                    )
                    await asyncio.to_thread(
                        worker.join, self._settings.parallel_workers_timeout
                    )
            except (Exception, asyncio.CancelledError) as error:
                cleanup_errors.append(error)
            try:
                if worker.exitcode is None:
                    worker.kill()
                    await asyncio.to_thread(
                        worker.join, self._settings.parallel_workers_timeout
                    )
                if worker.exitcode is None:
                    raise RuntimeError(f"Worker {pid} has not confirmed exit")
                self._dispatcher.confirm_worker_exit(worker)
                await worker.retire_queues(self._settings.parallel_workers_timeout)
                self._closing_workers.pop(id(worker), None)
                self._release_worker_reservation(worker)
            except (Exception, asyncio.CancelledError) as error:
                cleanup_errors.append(error)
                continue

            results = await asyncio.gather(
                *[
                    asyncio.wait_for(
                        callback(worker), self._settings.parallel_workers_timeout
                    )
                    for callback in self._on_worker_stop
                ],
                return_exceptions=True,
            )
            cleanup_errors.extend(r for r in results if isinstance(r, BaseException))
        if cleanup_errors:
            raise cleanup_errors[0]
