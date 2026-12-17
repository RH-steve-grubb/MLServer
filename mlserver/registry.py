import asyncio
import json
from contextvars import ContextVar
from dataclasses import dataclass, field

from collections.abc import Awaitable, Callable, Iterable, Iterator, Sequence
from itertools import chain
from functools import cmp_to_key, partial
from prometheus_client import Counter

from .context import model_context, model_load_context
from .preparation import (
    check_preparation_cleanup,
    merge_preparation_cleanup_owners,
    preparation_cleanup_owners,
    preparation_cleanup_scope,
)
from .model import MLModel
from .model_capacity import ModelCapacity
from .inference_lifetime import InferenceAdmission, ModelInstanceMap
from .utils import defer_cancellation, with_operation_lock, create_task_independent
from weakref import WeakValueDictionary
from .errors import ModelNotFound, ModelValidationError
from .logging import logger
from .settings import ModelSettings, DEFAULT_MODEL_OPERATION_TIMEOUT
from .metrics.context import MODEL_NAME_LABEL, MODEL_VERSION_LABEL
from mlserver.errors import ModelLoadError, ModelUnloadError


@dataclass(frozen=True)
class _LoadOutcome:
    """Settlement of one accepted model load.

    ``interrupted`` means the operation ended without confirming a runtime
    load result (for example, an MLServer deadline or worker stop). Such an
    outcome must not create an initial-load failure diagnostic.
    """

    error: BaseException | None = None
    interrupted: bool = False


_LoadObserver = Callable[[_LoadOutcome | None], None]
_ObserveWorkerLoad = Callable[[_LoadObserver], None]
_LoadSettlementRegistered = Callable[[], None]


def _load_exception_leaves(error: BaseException) -> Iterator[BaseException]:
    if isinstance(error, BaseExceptionGroup):
        for child in error.exceptions:
            yield from _load_exception_leaves(child)
    else:
        yield error


def _contains_fatal_group_member(error: BaseException) -> bool:
    return isinstance(error, BaseExceptionGroup) and any(
        not isinstance(leaf, (Exception, asyncio.CancelledError))
        for leaf in _load_exception_leaves(error)
    )


def _is_load_interrupted(error: BaseException) -> bool:
    return all(
        isinstance(leaf, asyncio.CancelledError) or getattr(leaf, "_interrupted", False)
        for leaf in _load_exception_leaves(error)
    )


@dataclass(eq=False)
class ModelLoadOwner:
    """The serving instance and worker confirmations for one load attempt."""

    model: MLModel
    retire_routes: list[Callable[[], None]] = field(default_factory=list)
    pending_worker_swaps: set[object] = field(default_factory=set)

    def require_worker_swap(self) -> Callable[[], None]:
        token = object()
        self.pending_worker_swaps.add(token)
        return partial(self.pending_worker_swaps.discard, token)


@dataclass
class _ModelLoadHook:
    """Worker settlements that this invocation can pass to its frontend load."""

    owner: asyncio.Task | None
    settlements: dict[int, tuple[BaseException, _ObserveWorkerLoad]] = field(
        default_factory=dict
    )
    cancelled_candidates: dict[int, _ObserveWorkerLoad] = field(default_factory=dict)
    load_owner: ModelLoadOwner | None = None

    def remember(self, error: BaseException, observe: _ObserveWorkerLoad) -> None:
        # Exceptions can define equality or be unhashable. Retain the object
        # alongside its identity so a later exception cannot reuse its key.
        self.settlements[id(error)] = (error, observe)

    def observer_for(self, error: BaseException) -> _ObserveWorkerLoad | None:
        if not isinstance(error, BaseExceptionGroup):
            entry = self.settlements.get(id(error))
            return entry[1] if entry is not None and entry[0] is error else None
        if not _is_load_interrupted(error):
            # An independent confirmed error in a mixed group must still be
            # recorded, even if another child owns deferred preparation.
            return None
        matched = {
            id(leaf): entry[1]
            for leaf in _load_exception_leaves(error)
            if (entry := self.settlements.get(id(leaf))) is not None
            and entry[0] is leaf
        }
        if not matched:
            return None

        def observe_group(on_settled: _LoadObserver) -> None:
            remaining = len(matched)
            reported = False
            combined = _LoadOutcome()

            def settled(outcome: _LoadOutcome | None) -> None:
                nonlocal remaining, reported, combined
                if reported:
                    return
                remaining -= 1
                confirmed = (
                    outcome is not None
                    and outcome.error is not None
                    and not outcome.interrupted
                )
                if confirmed and outcome is not None:
                    combined = outcome
                elif outcome is None or outcome.interrupted:
                    combined = _LoadOutcome(interrupted=True)
                if confirmed or remaining == 0:
                    reported = True
                    on_settled(combined)

            for observe in matched.values():
                observe(settled)

        return observe_group


_model_load_hook: ContextVar[_ModelLoadHook | None] = ContextVar(
    "model_load_hook", default=None
)


def model_load_owner(model: MLModel) -> ModelLoadOwner:
    hook = _model_load_hook.get()
    if hook is not None and hook.owner is not None and hook.load_owner is not None:
        return hook.load_owner
    return ModelLoadOwner(model)


@dataclass(eq=False)
class _InitialLoadAttempt:
    """Internal ownership token for one non-parallel initial load attempt."""

    version: str
    observing_worker_load: bool = False


@dataclass
class _InitialLoadState:
    """Pending attempts and diagnostic authority for one model/version."""

    current: _InitialLoadAttempt | None = None
    pending: set[_InitialLoadAttempt] = field(default_factory=set)


ModelInitialiser = Callable[[ModelSettings], MLModel]
ModelRegistryHook = Callable[[MLModel], Awaitable[MLModel]]


def _get_version(model_settings: ModelSettings) -> str | None:
    if model_settings.parameters:
        return model_settings.parameters.version

    return None


def _is_newer(a: MLModel, b: MLModel) -> int:
    """
    Returns true if 'a' is newer than 'b'.

    TODO: Support other ordering schemes (e.g. semver).
    """
    if a.version is None:
        return 1

    if b.version is None:
        return -1

    try:
        a_int = int(a.version)
        b_int = int(b.version)

        return a_int - b_int
    except ValueError:
        if a.version > b.version:
            return 1
        elif a.version < b.version:
            return -1
        else:
            return 0


def model_initialiser(model_settings: ModelSettings) -> MLModel:
    try:
        model_class = model_settings.implementation
    except (
        ValueError,
        ImportError,
        AttributeError,
        OSError,
        json.JSONDecodeError,
    ) as exc:
        raise RuntimeError(
            f"Refused to load model '{model_settings.name}': {exc}"
        ) from exc
    return model_class(model_settings)  # type: ignore


class SingleModelRegistry:
    """
    Registry for a single model with multiple versions.
    """

    # Shared counter across all instances - created on first use (lazy init
    # required because PROMETHEUS_MULTIPROC_DIR must be set before any metric
    # objects are created, and that happens at server start, not import time)
    _ModelCleanupFailuresTotal = None

    @classmethod
    def _increment_cleanup_failure_metric(
        cls, model_name: str, model_version: str | None
    ):
        if cls._ModelCleanupFailuresTotal is None:
            cls._ModelCleanupFailuresTotal = Counter(
                "model_cleanup_failures_total",
                "Total number of model cleanup failures",
                [MODEL_NAME_LABEL, MODEL_VERSION_LABEL],
            )
        cls._ModelCleanupFailuresTotal.labels(
            **{
                MODEL_NAME_LABEL: model_name,
                MODEL_VERSION_LABEL: model_version or "",
            }
        ).inc()

    def __init__(
        self,
        model_settings: ModelSettings,
        on_model_load: Sequence[ModelRegistryHook] = [],
        on_model_unload: Sequence[ModelRegistryHook] = [],
        model_initialiser: ModelInitialiser = model_initialiser,
        model_operation_timeout: float = DEFAULT_MODEL_OPERATION_TIMEOUT,
        load_failures: set[tuple[str, str]] | None = None,
        admission: InferenceAdmission | None = None,
        model_capacity: ModelCapacity | None = None,
        capacity_replicas: Callable[[ModelSettings], int] = lambda _: 1,
    ):
        # Recorded failures survive removal of an empty single-model registry.
        self._load_failures = load_failures if load_failures is not None else set()
        # Keep every accepted initial-load owner until its preparation settles.
        # Each requested version has one state whose current token controls
        # diagnostics; older tokens remain owned in ``pending`` until they
        # settle, even after a retry or catalog removal supersedes them. The
        # registry name supplies the model portion of shared failure keys.
        self._initial_loads: dict[str, _InitialLoadState] = {}
        self._operation_lock = asyncio.Lock()
        self._versions: dict[str, MLModel] = {}
        self._pending_reload: dict[str, MLModel] = {}
        # These are resource owners, separate from entries eligible for serving.
        # Failed cleanup stays here until an explicit unload retries it.
        self._cleanup_tasks: ModelInstanceMap[asyncio.Task] = ModelInstanceMap()
        # Keep the dependency separately: cancelling a cleanup task must not
        # let its retry unload resources while native preparation is still live.
        self._cleanup_preparations: ModelInstanceMap[asyncio.Task] = ModelInstanceMap()
        self._default: MLModel | None = None

        self._name = model_settings.name
        self._on_model_load = on_model_load
        self._on_model_unload = on_model_unload
        self._model_initialiser = model_initialiser
        self._model_operation_timeout = model_operation_timeout
        self._admission = admission if admission is not None else InferenceAdmission()
        self._model_capacity = model_capacity
        self._capacity_replicas = capacity_replicas

    @property
    def default(self) -> MLModel | None:
        if self._default is None:
            self._default = self._find_default()

        return self._default

    def _find_default(self) -> MLModel | None:
        if self._default is None:
            if self._versions:
                version_key = cmp_to_key(_is_newer)
                latest_model = max(self._versions.values(), key=version_key)
                return latest_model

        return self._default

    def _clear_default(self):
        self._default = None

    def _refresh_default(self, new_model: MLModel | None = None) -> MLModel | None:
        if new_model:
            # Check whether new model is "defaulter" than current default
            # NOTE: This should help to avoid iterating through all versioned
            # models each time a new model is loaded to find the latest

            if self._default is None:
                # If default is currently empty, take new one as new default
                self._default = new_model
                return new_model

            if new_model.version is None:
                # If new model doesn't have a version, assume it's "defaulter"
                # than previous default
                self._default = new_model
                return new_model

            if self._default.version is None:
                # If default doesn't have a version (and new one does), assume
                # that current default is "defaulter" than new one
                return self._default

            # Otherwise, compare versions
            if _is_newer(new_model, self._default) >= 0:
                self._default = new_model
                return new_model

            return self._default

        if self._default and self._default.version is None:
            # If there isn't a new model to compare, and current default has no
            # version, then consider that current one is "defaulter" than other
            # versioned models
            return self._default

        # Otherwise, find latest from current set of versions
        self._default = self._find_default()
        return self._default

    @with_operation_lock(lambda self, *args, **kwargs: self._operation_lock)
    @defer_cancellation(lambda self, *args, **kwargs: self._model_operation_timeout)
    async def load(
        self,
        model_settings: ModelSettings,
        parallel: bool = False,
        *,
        on_settlement: _LoadObserver | None = None,
        on_settlement_registered: _LoadSettlementRegistered | None = None,
        _check_load: Callable[[], None] | None = None,
    ) -> MLModel:
        """
        Load or reload a model version.

        If the version is already loaded, close its inference admissions and
        drain accepted work before preparing a replacement. Publication selects
        the new instance before cleaning up the old one. A drain timeout leaves
        the busy instance loaded. If no previous version exists, perform a fresh
        load.

        :param model_settings: Settings for the model version to load.
        :param parallel: Whether this load is being performed on a parallel worker.
            When True, unloading the previous model is skipped — the main process
            dispatches unload to all workers separately.
        """
        check_load = _check_load or self._admission.load_guard(
            model_settings.name, model_settings.version
        )
        check_load()
        await self._drain_cleanup()
        check_load()
        cleanup: list[asyncio.Task] = []
        with self._admission.changing() as drain:
            version = _get_version(model_settings)
            previous_loaded_model = self._find_exact_version(version)
            await drain((previous_loaded_model,))
            check_load()
            attempt = None
            if previous_loaded_model is None and not parallel:
                attempt = self._begin_initial_load(version or "")

            with model_context(model_settings), model_load_context(check_load):
                try:
                    # Hooks may amend settings. Preserve the existing instance's
                    # configuration and attribute failures to the requested version.
                    try:
                        reservation = (
                            self._model_capacity.reserve(
                                model_settings,
                                self._capacity_replicas(model_settings),
                                registry_owned=True,
                            )
                            if self._model_capacity is not None
                            else None
                        )
                        try:
                            new_model = self._model_initialiser(
                                model_settings.model_copy(deep=True)
                                if previous_loaded_model is not None
                                else model_settings
                            )
                            if (
                                reservation is not None
                                and new_model._memory_reservation is not None
                                and not new_model._memory_reservation._released
                            ):
                                raise ModelValidationError(
                                    "Budgeted model loads require a fresh candidate"
                                )
                        except BaseException:
                            if reservation is not None:
                                reservation.release()
                            raise
                        new_model._memory_reservation = reservation
                    except asyncio.CancelledError:
                        # No preparation exists yet to settle this attempt.
                        self._finish_initial_load(attempt, failed=False)
                        raise
                    logger.debug(
                        "Preparing model %r version %r", new_model.name, version
                    )
                    new_model = await self._load_model(
                        new_model,
                        previous_loaded_model is not None,
                        attempt,
                        on_settlement,
                        on_settlement_registered,
                        drain=drain,
                        check_load=check_load,
                    )
                except (Exception, BaseExceptionGroup) as error:
                    # Worker deadlines are represented by WorkerError without a
                    # confirmed runtime result. Preserve the primary exception,
                    # but do not turn that uncertainty into a load diagnostic.
                    # An accepted worker preparation can outlive its interrupted
                    # response. Its observer retains this exact attempt until the
                    # runtime result arrives, independently of frontend cleanup.
                    if attempt is None or not attempt.observing_worker_load:
                        self._finish_initial_load(
                            attempt, failed=not _is_load_interrupted(error)
                        )
                    raise
                self._finish_initial_load(attempt, failed=False)
                # Workers stage replacement publication until the main process
                # dispatches the old generation's unload separately.
                if not parallel:
                    cleanup = self._publish_model(
                        new_model, previous_loaded_model, attempt
                    )

        # Publication and route retirement are complete. The lifecycle lock
        # still owns old cleanup. Worker-backed admission also waits for the
        # pool to confirm the worker switch.
        results = await asyncio.gather(
            *(asyncio.shield(task) for task in cleanup), return_exceptions=True
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result
        return new_model

    def _publish_model(
        self,
        model: MLModel,
        previous: MLModel | None,
        attempt: _InitialLoadAttempt | None,
    ) -> list[asyncio.Task]:
        # A hook can redirect preparation to another committed version. Both
        # displaced instances stay owned, even if the first cleanup times out.
        target = self._find_exact_version(model.version)
        retired: list[MLModel] = []
        for candidate in (previous, target):
            if candidate is not None and candidate is not model:
                if not any(candidate is owned for owned in retired):
                    retired.append(candidate)

        self._remove_pending(model)
        self._unregister(model)
        for old in retired:
            self._unregister(old)
            old.ready = False
        self._refresh_default()
        self._register(model)
        if model._memory_reservation is not None:
            model._memory_reservation.activate()
        # The router otherwise selects the old endpoint until the asynchronous
        # unload hooks run, even though the new instance is already published.
        for old in retired:
            for retire in old._retire_routes:
                retire()
            old._retire_routes = ()
        # A load hook may publish a different version than the one requested.
        # Clear both keys only after the replacement has been committed.
        if attempt is not None:
            self._load_failures.discard((self._name, attempt.version))
        published_version = model.version or ""
        self._load_failures.discard((self._name, published_version))
        # A redirected publication supersedes any older diagnostic authority
        # for the version it actually published. Keep those attempts owned so
        # their cleanup can finish, but prevent a stale settlement from
        # restoring a failure after this instance is later unloaded.
        self._invalidate_initial_load(published_version)
        logger.debug("Published model %r version %r", model.name, model.version)
        return [self._start_cleanup(old) for old in retired]

    def _finish_initial_load(
        self, attempt: _InitialLoadAttempt | None, *, failed: bool
    ) -> None:
        if attempt is None:
            return

        state = self._initial_loads.get(attempt.version)
        if state is None or attempt not in state.pending:
            return

        if state.current is attempt:
            if failed:
                self._load_failures.add((self._name, attempt.version))
            state.current = None

        state.pending.remove(attempt)
        if not state.pending:
            self._initial_loads.pop(attempt.version, None)

    def _begin_initial_load(self, version: str) -> _InitialLoadAttempt:
        state = self._initial_loads.setdefault(version, _InitialLoadState())
        # A retry supersedes the diagnostic authority of an older attempt, but
        # does not release its preparation ownership prematurely.
        attempt = _InitialLoadAttempt(version)
        state.current = attempt
        state.pending.add(attempt)
        return attempt

    def _invalidate_initial_load(self, version: str) -> None:
        state = self._initial_loads.get(version)
        if state is not None:
            # All pending attempts remain owned until settlement, but none may
            # publish a diagnostic after the catalog entry was removed.
            state.current = None

    def _forget_missing_initial_loads(self, present: set[tuple[str, str]]) -> None:
        for version in list(self._initial_loads):
            if (self._name, version) not in present:
                self._invalidate_initial_load(version)

    def _abandoned_preparation_done(
        self,
        attempt: _InitialLoadAttempt | None,
        model_msg: str,
        task: asyncio.Task[bool],
        on_settlement: _LoadObserver | None = None,
    ) -> None:
        if task.cancelled():
            outcome = _LoadOutcome(interrupted=True)
        else:
            error = task.exception()
            if error is None and not task.result():
                error = ModelLoadError(f"Model load returned False for {model_msg}.")
            outcome = _LoadOutcome(
                error=error,
                interrupted=error is not None and _is_load_interrupted(error),
            )
        self._abandoned_load_settled(attempt, model_msg, outcome, on_settlement)

    def _abandoned_load_settled(
        self,
        attempt: _InitialLoadAttempt | None,
        model_msg: str,
        outcome: _LoadOutcome | None,
        on_settlement: _LoadObserver | None = None,
    ) -> None:
        if on_settlement is not None:
            on_settlement(outcome)
        failed = (
            outcome is not None
            and outcome.error is not None
            and not outcome.interrupted
        )
        self._finish_initial_load(attempt, failed=failed)
        if failed:
            assert outcome is not None and outcome.error is not None
            logger.error(
                "Abandoned load of %s failed.", model_msg, exc_info=outcome.error
            )

    async def _load_model(
        self,
        model: MLModel,
        reload: bool,
        attempt: _InitialLoadAttempt | None,
        on_settlement: _LoadObserver | None = None,
        on_settlement_registered: _LoadSettlementRegistered | None = None,
        *,
        drain: Callable[[Iterable[MLModel | None]], Awaitable[None]],
        check_load: Callable[[], None],
    ):
        model_msg = f"model '{model.name}'"
        version = _get_version(model.settings) or ""
        if version:
            model_msg = f"version {model.version} of {model_msg}"

        observe_worker_load = None
        preparation = None
        initial_model = model
        model._preparing = True
        load_owner = ModelLoadOwner(model)
        hook_models = []
        try:
            target = self._find_exact_version(model.version)
            await drain((target,))
            check_load()
            reload = reload or (target is not None and target is not model)
            if reload:
                # For reload scenarios, the model should only be registered
                # after it is successfully loaded to allow rollback
                self._pending_reload[version] = model
            else:
                # Register the model before loading it, to ensure that the model
                # appears as a not-ready (i.e. loading) model in the registry
                self._register(model)

            try:
                for callback in self._on_model_load:
                    check_load()
                    hook = _ModelLoadHook(asyncio.current_task(), load_owner=load_owner)
                    token = _model_load_hook.set(hook)
                    hook_owners = []
                    prior_owners = preparation_cleanup_owners(model)
                    loaded = model
                    try:
                        # Hooks may perform preparation before model.load(); keep
                        # any failed-disposal owner on this exact candidate.
                        with preparation_cleanup_scope() as hook_owners:
                            loaded = await callback(model)
                            if model._memory_reservation is not None:
                                if (
                                    loaded._memory_reservation is not None
                                    and loaded._memory_reservation
                                    is not model._memory_reservation
                                ):
                                    raise ModelValidationError(
                                        "Load hooks cannot substitute another model "
                                        "memory reservation"
                                    )
                                loaded._memory_reservation = model._memory_reservation
                            # Load hooks can wrap the prepared model without moving
                            # its execution to another pool.
                            if loaded._dispatcher is None:
                                loaded._dispatcher = load_owner.model._dispatcher
                            model = loaded
                            model._preparing = True
                            # Endpoints installed by earlier hooks keep their bound
                            # methods but share the final instance's admission gate.
                            load_owner.model = model
                            hook_models.append(model)
                            # The returned wrapper may already own resources. Adopt
                            # its cleanup before rejecting its declared costs.
                            if model._memory_reservation is not None:
                                model._memory_reservation.check_settings(model.settings)
                            target = self._find_exact_version(model.version)
                            if target is not model:
                                await drain((target,))
                            check_load()
                    except (
                        Exception,
                        asyncio.CancelledError,
                        BaseExceptionGroup,
                    ) as error:
                        # Match the original error, including inside a task group.
                        # Task-group cancellation can instead produce a new
                        # CancelledError, requiring the candidate fallback below.
                        observe_worker_load = hook.observer_for(error)
                        if isinstance(error, asyncio.CancelledError):
                            observe_worker_load = (
                                observe_worker_load
                                or hook.cancelled_candidates.get(id(model))
                            )
                        raise
                    finally:
                        owners = merge_preparation_cleanup_owners(
                            prior_owners,
                            preparation_cleanup_owners(model),
                            hook_owners,
                        )
                        if owners:
                            setattr(model, "_preparation_cleanup_owners", owners)
                        _model_load_hook.reset(token)
                        hook.owner = None
                        hook.settlements.clear()
                        hook.cancelled_candidates.clear()
            finally:
                # Register model again to ensure we save version modified by hooks
                if reload:
                    self._pending_reload[version] = model
                else:
                    if model is not initial_model or (model.version or "") != version:
                        self._unregister(initial_model)
                        self._refresh_default()
                    target = self._find_exact_version(model.version)
                    if target is not None and target is not model:
                        self._pending_reload[version] = model
                    else:
                        self._register(model)

            # Do not cancel runtime preparation: it may own native work or a
            # thread which asyncio cancellation cannot stop. An abandoned load
            # is cleaned only after this exact preparation has settled.
            async def prepare() -> bool:
                with preparation_cleanup_scope() as preparation_owners:
                    try:
                        # The coroutine may first run after shutdown invalidated
                        # the operation which scheduled it. Do not start native
                        # work then.
                        check_load()
                        return await model.load()
                    finally:
                        # A runtime may delegate preparation to a child task.
                        # Preserve owners created in that inherited context on
                        # the registry-visible task as well.
                        if preparation_owners:
                            current = asyncio.current_task()
                            if current is not None:
                                setattr(
                                    current,
                                    "_preparation_cleanup_owners",
                                    tuple(preparation_owners),
                                )

            check_load()
            reservation = model._memory_reservation
            if reservation is not None:
                reservation.check_settings(model.settings)
            preparation = asyncio.create_task(prepare())
            if not await asyncio.shield(preparation):
                raise ModelLoadError(f"Model load returned False for {model_msg}.")
            # A runtime may catch a child preparation interruption and report
            # success. Do not publish while that preparation still owns an
            # undisposed result; the normal failure path retains the task and
            # its reservation for cleanup reporting.
            preparation_owners = merge_preparation_cleanup_owners(
                preparation_cleanup_owners(model),
                preparation_cleanup_owners(preparation),
            )
            if preparation_owners:
                setattr(model, "_preparation_cleanup_owners", preparation_owners)
                check_preparation_cleanup(preparation_owners)
            # Runtime preparation may finalize or replace the settings that
            # determine the candidate's promised native costs. Revalidate the
            # original reservation before any publication or load-completion
            # callback; never resize an already allocated reservation.
            if reservation is not None:
                reservation.check_settings(model.settings)
            # Runtime preparation can also change the version selected at
            # publication. Drain the final displaced instance before commit.
            target = self._find_exact_version(model.version)
            if target is not None and target is not model:
                await drain((target, model))
            check_load()
            for hooked in hook_models:
                hooked._load_complete()
        except (Exception, asyncio.CancelledError, BaseExceptionGroup) as load_error:
            interrupted = _is_load_interrupted(load_error)
            if observe_worker_load is not None:
                if attempt is not None:
                    attempt.observing_worker_load = True
                observe_worker_load(
                    partial(self._abandoned_load_settled, attempt, model_msg)
                )
            elif isinstance(load_error, asyncio.CancelledError):
                if preparation is not None:
                    if on_settlement_registered is not None:
                        on_settlement_registered()
                    # Observe the exact retained preparation even if its cleanup
                    # waiter is later cancelled or retried.
                    preparation.add_done_callback(
                        partial(
                            self._abandoned_preparation_done,
                            attempt,
                            model_msg,
                            on_settlement=on_settlement,
                        )
                    )
                else:
                    self._finish_initial_load(attempt, failed=False)
            for hooked in hook_models:
                hooked._load_failed()
            logger.error(f"Failed to load {model_msg}. Attempting cleanup...")
            try:
                self._discard_load(model)
                cleanup = self._start_cleanup(model, preparation)
                if isinstance(load_error, asyncio.CancelledError):
                    raise
                await asyncio.shield(cleanup)
            except (
                Exception,
                asyncio.CancelledError,
                BaseExceptionGroup,
            ) as cleanup_error:
                if isinstance(load_error, asyncio.CancelledError) or (
                    _contains_fatal_group_member(load_error)
                ):
                    # Preserve cancellation or fatal control flow. The registry
                    # logs failed cleanup and retains its task for explicit retry.
                    raise load_error
                if _contains_fatal_group_member(cleanup_error):
                    # The fatal cleanup error escapes, but only the primary load
                    # outcome (or its worker observer) owns the diagnostic.
                    if observe_worker_load is None:
                        self._finish_initial_load(attempt, failed=not interrupted)
                    raise
                # Still raise a load error since this is a failure during
                # load failure cleanup
                failure = ModelLoadError(
                    f"Model load and cleanup failed for {model_msg}"
                )
                failure.cleanup_error = cleanup_error
                # Cleanup is a separate diagnostic. Preserve whether the
                # primary load outcome was merely interrupted so this wrapper
                # cannot turn uncertainty into a confirmed load failure.
                if interrupted:
                    setattr(failure, "_interrupted", True)
                raise failure from load_error
            raise

        logger.info(f"Loaded {model_msg} successfully.")
        model._retire_routes = tuple(load_owner.retire_routes)
        model._pending_worker_swaps = load_owner.pending_worker_swaps
        model.ready = True
        model._preparing = False

        return model

    @with_operation_lock(lambda self, *args, **kwargs: self._operation_lock)
    @defer_cancellation(lambda self, *args, **kwargs: self._model_operation_timeout)
    async def unload(self) -> None:
        """
        Drain accepted inference, then unload all versions of this model.
        A drain timeout leaves busy instances registered. Once the versions
        transfer to cleanup owners, their serving entries are cleared even
        if cleanup fails. Failed resource owners remain available for retry.
        Every selected version is attempted regardless of another version's
        cleanup failure. Replacement uses its own displaced-instance cleanup.
        """
        models = await self.get_models()

        with self._admission.changing() as drain:
            await drain(models)
            retained_failures = await self._retry_cleanup()
            # Perform all unloads concurrently and wait for results to ensure
            # state is properly maintained
            try:
                # Transfer every selected instance to a resource owner before the
                # next await. Cancellation can otherwise stop an unload coroutine
                # before it starts, while the finally block removes its registration.
                cleanup = [self._start_unload(model) for model in models]
                results = await asyncio.gather(
                    *(asyncio.shield(task) for task in cleanup if task is not None),
                    return_exceptions=True,
                )
                unload_failures = [r for r in results if isinstance(r, BaseException)]
                if retained_failures:
                    # Report the retained cause after independent versions have
                    # also been attempted. Failed resource owners remain tracked.
                    raise retained_failures[0]
                if unload_failures:
                    raise ModelUnloadError(
                        f"Failed to unload {len(unload_failures)} version(s) of "
                        f"model {self._name}."
                    )

                logger.info(
                    f"Unloaded all versions of model '{self._name}' successfully."
                )
            finally:
                # Always remove registry entries
                self._versions.clear()
                self._clear_default()

    @with_operation_lock(lambda self, *args, **kwargs: self._operation_lock)
    @defer_cancellation(lambda self, *args, **kwargs: self._model_operation_timeout)
    async def unload_version(
        self, version: str | None = None, rollback: bool = False
    ) -> None:
        """
        Unload a specific version of the model.

        :param version: Version to unload. If None, the default version is used.
        :param rollback: When True, treats this as a failed-reload cleanup —
            unloads the pending new model and keeps the existing registered
            version intact.

        Unlike :meth:`load`, there is no ``parallel`` parameter here because unloading
        is performed the same way on both the main process and worker processes.

        Normal unload drains accepted inference before retiring the instance.
        A drain timeout leaves it registered. Once retired, it stays removed
        from serving even if cleanup fails, and its resource owner is retained.
        """
        await self._unload_version(version, rollback, exact=False)

    @with_operation_lock(lambda self, *args, **kwargs: self._operation_lock)
    @defer_cancellation(lambda self, *args, **kwargs: self._model_operation_timeout)
    async def _unload_exact_version(
        self, version: str | None, rollback: bool = False
    ) -> None:
        # Worker updates and repository sync identify an exact selected version.
        # An absent unversioned attempt must not select a versioned default.
        await self._unload_version(version, rollback, exact=True)

    async def _unload_version(
        self, version: str | None, rollback: bool, exact: bool
    ) -> None:
        current = (
            self._find_exact_version(version) if exact else self._find_model(version)
        )
        cleanup_version = current.version if current else version
        cleanup_models = None
        if exact or current is not None or version is not None:
            cleanup_models = [
                model
                for model in self._cleanup_tasks
                if model.version == cleanup_version
            ]
        with self._admission.changing() as drain:
            if not rollback:
                await drain((current,))
            await self._drain_cleanup(retry=True, models=cleanup_models)
            if self.empty():
                return
            if rollback:
                model = self._pending_reload.get(version or "")
                if model is None:
                    return
            elif exact:
                if current is None:
                    return
                model = current
            else:
                model = await self.get_model(version)
            await self._unload_model(model, rollback)

    def _remove_pending(self, model: MLModel) -> bool:
        # A hook may return another version while the staged entry still has
        # the original version key. Only this instance belongs to this cleanup.
        removed = False
        for version, pending in list(self._pending_reload.items()):
            if pending is model:
                del self._pending_reload[version]
                removed = True
        return removed

    def _discard_load(self, model: MLModel) -> None:
        self._remove_pending(model)
        self._unregister(model)
        model.ready = False

    async def _unload_model(
        self,
        model: MLModel,
        rollback: bool = False,
        preparation: asyncio.Task | None = None,
    ):
        task = self._start_unload(model, rollback, preparation)
        if task is not None:
            await asyncio.shield(task)

    def _start_unload(
        self,
        model: MLModel,
        rollback: bool = False,
        preparation: asyncio.Task | None = None,
    ) -> asyncio.Task | None:
        version = _get_version(model.settings) or ""
        pending = self._pending_reload.get(version)
        if rollback:
            if not self._remove_pending(model):
                return None
        elif pending is not None and pending is not model and pending.ready:
            # Publication precedes old-generation cleanup. A cleanup failure
            # must never roll back this successfully prepared replacement.
            del self._pending_reload[version]
            self._unregister(model)
            self._refresh_default()
            self._register(pending)
        else:
            self._unregister(model)
        model.ready = False
        return self._start_cleanup(model, preparation)

    def _start_cleanup(
        self,
        model: MLModel,
        preparation: asyncio.Task | None = None,
    ) -> asyncio.Task:
        task = self._cleanup_tasks.get(model)
        if task is None:
            if model._memory_reservation is not None:
                model._memory_reservation.retain_for_registry_cleanup()
            logger.debug(
                "Cleanup pending for model %r version %r", model.name, model.version
            )
            if preparation is not None:
                self._cleanup_preparations[model] = preparation
            preparation = self._cleanup_preparations.get(model)
            task = create_task_independent(self._cleanup_model(model, preparation))
            self._cleanup_tasks[model] = task
            task.add_done_callback(lambda done: self._cleanup_done(model, done))
        return task

    def _cleanup_done(self, model: MLModel, task: asyncio.Task) -> None:
        if not task.cancelled() and task.exception() is None:
            logger.debug(
                "Cleanup completed for model %r version %r", model.name, model.version
            )
            self._cleanup_tasks.pop(model, None)
            self._cleanup_preparations.pop(model, None)
        else:
            logger.error(
                f"Cleanup of model '{model.name}' did not complete; "
                "ownership retained until explicit unload retries cleanup.",
                exc_info=None if task.cancelled() else task.exception(),
            )

    async def _drain_cleanup(
        self,
        retry: bool = False,
        models: Sequence[MLModel] | None = None,
    ) -> None:
        for model, task in list(self._cleanup_tasks.items()):
            if models is not None and not any(model is selected for selected in models):
                # Preserve serialization across the entire model name while
                # another version is still mutating. A settled sibling failure
                # stays recorded but must not trigger an unrelated cleanup retry.
                if task.cancelled():
                    raise ModelUnloadError(
                        "Another version has interrupted cleanup; "
                        "retry its unload first"
                    )
                try:
                    await asyncio.shield(task)
                except Exception:
                    pass
                continue
            if retry and task.done() and (task.cancelled() or task.exception()):
                self._cleanup_tasks.pop(model)
                task = self._start_cleanup(model)
            await asyncio.shield(task)

    async def _retry_cleanup(self) -> list[BaseException]:
        # Join unfinished mutations before starting any independent cleanup.
        # A cancelled cleanup waiter may still own live preparation separately.
        for model, task in list(self._cleanup_tasks.items()):
            if not task.done():
                try:
                    await asyncio.shield(task)
                except Exception:
                    pass
            preparation = self._cleanup_preparations.get(model)
            if preparation is not None:
                try:
                    await asyncio.shield(preparation)
                except asyncio.CancelledError:
                    if preparation.cancelled():
                        raise ModelUnloadError(
                            "Preparation completion is uncertain; ownership retained"
                        )
                    raise
                except (Exception, BaseExceptionGroup):
                    pass

        retries = []
        for model, task in list(self._cleanup_tasks.items()):
            if task.cancelled() or task.exception() is not None:
                self._cleanup_tasks.pop(model)
                retries.append(asyncio.shield(self._start_cleanup(model)))
        results = await asyncio.gather(*retries, return_exceptions=True)
        return [result for result in results if isinstance(result, BaseException)]

    async def _cleanup_model(
        self,
        model: MLModel,
        preparation: asyncio.Task | None,
    ) -> None:
        reservation = model._memory_reservation
        dispatcher = model._dispatcher
        budgeted = reservation is not None or bool(
            model.settings.parameters and model.settings.parameters.memory_requirements
        )
        preparation_owners = preparation_cleanup_owners(model)
        if preparation is not None:
            try:
                await asyncio.shield(preparation)
            except asyncio.CancelledError:
                task_owners = preparation_cleanup_owners(preparation)
                if task_owners:
                    preparation_owners = merge_preparation_cleanup_owners(
                        preparation_owners, task_owners
                    )
                if preparation.cancelled():
                    raise ModelUnloadError(
                        "Preparation was cancelled before settlement; "
                        "native resources may remain live and ownership is retained"
                    )
                raise
            except (Exception, BaseExceptionGroup):
                # The caller or the abandoned preparation's observer reports
                # this error. Cleanup must still release partially built state.
                pass
            task_owners = preparation_cleanup_owners(preparation)
            if task_owners:
                preparation_owners = merge_preparation_cleanup_owners(
                    preparation_owners, task_owners
                )
        # Runtime preparation may finalize metadata such as version. Identity
        # checks must compare the settled candidate, not its pre-preparation
        # settings.
        original_identity = (model.name, model.version)
        with model_context(model.settings):
            failures = []
            for callback in self._on_model_unload:
                try:
                    unloaded = await callback(model)
                    if (unloaded.name, unloaded.version) != original_identity:
                        raise ModelValidationError(
                            "Unload hooks cannot substitute another model identity"
                        )
                    if reservation is not None:
                        if (
                            unloaded._memory_reservation is not None
                            and unloaded._memory_reservation is not reservation
                        ):
                            raise ModelValidationError(
                                "Unload hooks cannot substitute another model "
                                "memory reservation"
                            )
                        # A metadata wrapper must keep cleanup bound to the
                        # original native pool and reservation, even if it does
                        # not copy the pool's private environment attributes.
                        unloaded._memory_reservation = reservation
                        unloaded._dispatcher = dispatcher
                    model = unloaded
                except Exception as error:
                    logger.error("Unload hook failed", exc_info=True)
                    failures.append(error)
            try:
                if not await model.unload():
                    raise ModelUnloadError(
                        f"Model unload returned False for model '{model.name}'."
                    )
            except Exception:
                self._increment_cleanup_failure_metric(model.name, model.version)
                raise
            if failures:
                self._increment_cleanup_failure_metric(model.name, model.version)
                raise ModelUnloadError(
                    f"{len(failures)} unload hook(s) failed for model '{model.name}'."
                ) from failures[0]
            # A completed unload must not advertise memory released while
            # preparation still owns an undisposed native result in this process.
            if budgeted and preparation_owners:
                check_preparation_cleanup(preparation_owners)
            if reservation is not None:
                reservation.release()
            logger.info(f"Unloaded model '{model.name}' successfully.")

    def _find_exact_version(self, version: str | None) -> MLModel | None:
        if version:
            return self._versions.get(version)
        return (
            self._default if self._default and self._default.version is None else None
        )

    def _find_model(self, version: str | None = None) -> MLModel | None:
        if version:
            if version not in self._versions:
                return None

            return self._versions[version]

        return self.default

    async def get_model(self, version: str | None = None) -> MLModel:
        model = self._find_model(version)

        if model is None:
            raise ModelNotFound(self._name, version)

        return model

    async def get_models(self) -> list[MLModel]:
        # NOTE: `.values()` returns a "view" instead of a list
        models = list(self._versions.values())

        # Add default if not versioned (as it won't be present on the
        # `_versions` dict
        if self.default and not self.default.version:
            models.append(self.default)

        return models

    def _register(self, model: MLModel):
        if model.version:
            self._versions[model.version] = model

        self._refresh_default(model)

    def _unregister(self, model: MLModel):
        # Settings can have changed in a hook since this instance was keyed.
        # Removing by its current version can strand an earlier registration.
        for version, registered in list(self._versions.items()):
            if registered is model:
                del self._versions[version]
        if model is self._default:
            self._clear_default()

    def empty(self) -> bool:
        if self._initial_loads:
            return False
        if self._cleanup_tasks:
            return False
        if self._versions:
            return False

        return self.default is None


class MultiModelRegistry:
    """
    Multiple model registry, where each model can have multiple versions.
    """

    def __init__(
        self,
        on_model_load: Sequence[ModelRegistryHook] = [],
        on_model_unload: Sequence[ModelRegistryHook] = [],
        model_initialiser: ModelInitialiser = model_initialiser,
        model_operation_timeout: float = DEFAULT_MODEL_OPERATION_TIMEOUT,
        model_capacity: ModelCapacity | None = None,
        capacity_replicas: Callable[[ModelSettings], int] = lambda _: 1,
    ):
        # Locks outlive registry entries while any owner or waiter holds them.
        self._operation_locks: WeakValueDictionary[str, asyncio.Lock] = (
            WeakValueDictionary()
        )
        self._models: dict[str, SingleModelRegistry] = {}
        self._load_failures: set[tuple[str, str]] = set()
        self._on_model_load = on_model_load
        self._on_model_unload = on_model_unload
        self._model_initialiser = model_initialiser
        self._model_operation_timeout = model_operation_timeout
        self._admission = InferenceAdmission()
        self._load_tasks: set[asyncio.Task] = set()
        self._model_capacity = model_capacity
        self._capacity_replicas = capacity_replicas

    def stop_loading(self) -> None:
        """Close load admission while retaining native work for cleanup."""
        self._admission.close_loading()
        current = asyncio.current_task()
        for task in tuple(self._load_tasks):
            if task is not current and not task.done():
                task.cancel()

    def _get_operation_lock(self, name: str) -> asyncio.Lock:
        return self._operation_locks.setdefault(name, asyncio.Lock())

    @with_operation_lock(
        lambda self, model_settings, *args, **kwargs: self._get_operation_lock(
            model_settings.name
        )
    )
    @defer_cancellation(lambda self, *args, **kwargs: self._model_operation_timeout)
    async def load(
        self,
        model_settings: ModelSettings,
        parallel: bool = False,
        *,
        _on_cancel: Callable[[], None] | None = None,
        _on_settlement: _LoadObserver | None = None,
        _on_settlement_registered: _LoadSettlementRegistered | None = None,
    ) -> MLModel:
        """
        Load or reload a model. Lazily creates a :class:`SingleModelRegistry`
        for the model name if one does not exist. Cleans it up if the load
        fails and the registry is left empty.

        :param model_settings: Settings for the model version to load.
        :param parallel: Whether this load is being performed on a parallel worker.
        """
        check_load = self._admission.load_guard(
            model_settings.name, model_settings.version
        )
        # Lazily create single model registry if it does not exist already
        if model_settings.name not in self._models:
            self._models[model_settings.name] = SingleModelRegistry(
                model_settings,
                on_model_load=self._on_model_load,
                on_model_unload=self._on_model_unload,
                model_initialiser=self._model_initialiser,
                model_operation_timeout=self._model_operation_timeout,
                load_failures=self._load_failures,
                admission=self._admission,
                model_capacity=self._model_capacity,
                capacity_replicas=self._capacity_replicas,
            )
        owner = asyncio.current_task()
        assert owner is not None
        outermost_load = owner not in self._load_tasks
        self._load_tasks.add(owner)
        try:
            return await self._models[model_settings.name].load(
                model_settings,
                parallel,
                on_settlement=_on_settlement,
                on_settlement_registered=_on_settlement_registered,
                _check_load=check_load,
            )
        except (Exception, asyncio.CancelledError, BaseExceptionGroup) as error:
            # Clean up the single model registry on load failure if empty
            if (
                model_settings.name in self._models
                and self._models[model_settings.name].empty()
            ):
                del self._models[model_settings.name]
            if _on_cancel is not None and isinstance(error, asyncio.CancelledError):
                # The worker observes cancellation here, before the lifecycle
                # deadline translates it into TimeoutError outside this method.
                _on_cancel()
            raise
        finally:
            if outermost_load:
                self._load_tasks.discard(owner)

    @with_operation_lock(lambda self, name: self._get_operation_lock(name))
    @defer_cancellation(lambda self, *args, **kwargs: self._model_operation_timeout)
    async def unload(self, name: str) -> None:
        """
        Unload all versions of a model and remove it from the registry.
        Always a fresh unload — never called as part of a reload operation.
        Unloading is performed the same way on both the main process and
        worker processes.
        """
        model_registry = self._get_model_registry(name)
        try:
            await model_registry.unload()
        finally:
            # Keep resource owners after serving entries have been removed.
            if model_registry.empty():
                del self._models[name]

    @with_operation_lock(
        lambda self, name, *args, **kwargs: self._get_operation_lock(name)
    )
    @defer_cancellation(lambda self, *args, **kwargs: self._model_operation_timeout)
    async def unload_version(
        self, name: str, version: str | None = None, rollback: bool = False
    ) -> None:
        """
        Unload a specific version of a model. Removes the
        :class:`SingleModelRegistry` if it becomes empty after the unload.

        :param name: Model name.
        :param version: Version to unload. If None, the default version is used.
        :param rollback: When True, treats this as a failed-reload cleanup.

        Unloading is performed the same way on both the main process and
        worker processes.
        """
        model_registry = self._get_model_registry(name, version)
        try:
            await model_registry.unload_version(version, rollback)
        finally:
            # If single model registry is empty after unload version failure
            # remove it from the multi model registry
            if model_registry.empty():
                del self._models[name]

    @with_operation_lock(
        lambda self, model_settings, *args, **kwargs: self._get_operation_lock(
            model_settings.name
        )
    )
    @defer_cancellation(lambda self, *args, **kwargs: self._model_operation_timeout)
    async def _unload_exact_version(
        self, model_settings: ModelSettings, rollback: bool = False
    ) -> None:
        name = model_settings.name
        model_registry = self._get_model_registry(name, model_settings.version)
        try:
            await model_registry._unload_exact_version(model_settings.version, rollback)
        finally:
            if model_registry.empty():
                del self._models[name]

    async def get_model(self, name: str, version: str | None = None) -> MLModel:
        # Keep selection non-suspending so a serving caller can record
        # admission before a lifecycle operation changes this instance.
        model_registry = self._get_model_registry(name, version)
        return await model_registry.get_model(version)

    def has_load_failure(self, settings: ModelSettings) -> bool:
        return (settings.name, settings.version or "") in self._load_failures

    def forget_missing_load_failures(
        self, catalog: Sequence[ModelSettings], name: str | None = None
    ) -> None:
        registry_candidates = (
            self._models.values() if name is None else (self._models.get(name),)
        )
        registries: list[SingleModelRegistry] = []
        for registry in registry_candidates:
            if registry is not None:
                registries.append(registry)
        if not self._load_failures and not any(r._initial_loads for r in registries):
            return
        present = {(model.name, model.version or "") for model in catalog}
        for registry in registries:
            registry._forget_missing_initial_loads(present)
        for key in self._load_failures - present:
            if name is None or key[0] == name:
                self._load_failures.remove(key)

    async def get_models(self, name: str | None = None) -> list[MLModel]:
        if name is not None:
            model_registry = self._get_model_registry(name)
            models = await model_registry.get_models()
            if not models:
                raise ModelNotFound(name)
            return models

        models_list = await asyncio.gather(
            *[model.get_models() for model in self._models.values()]
        )

        return list(chain.from_iterable(models_list))

    async def wait_for_load_cleanup(self) -> None:
        """Join retained load cleanup after lifecycle callers have stopped.

        Cancellation bounds the joiner, not native preparation. Exact candidate
        owners remain in their registries for settlement or explicit retry.
        Failed preparation disposal stays process-owned and is reported here;
        it requires process restart rather than a cleanup retry.
        Cancelled children and nonfatal cancellation groups are unload failures;
        cancellation of this waiter still propagates without cancelling owners.
        Ordinary exception groups and fatal leaves retain their original errors.
        """
        current = asyncio.current_task()
        # Management callers can still be leaving a hook when transports stop.
        # Let those owners transfer their candidates into the cleanup ledger
        # before taking its snapshot. Cancellation never cancels those owners.
        await asyncio.gather(
            *(
                asyncio.shield(task)
                for task in tuple(self._load_tasks)
                if task is not current
            ),
            return_exceptions=True,
        )
        tasks = [
            asyncio.shield(task)
            for registry in self._models.values()
            for task in registry._cleanup_tasks.values()
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        check_preparation_cleanup()
        for result in results:
            if isinstance(result, asyncio.CancelledError):
                raise ModelUnloadError(
                    "Model load cleanup was cancelled; ownership retained"
                ) from result
            if (
                isinstance(result, BaseExceptionGroup)
                and not isinstance(result, Exception)
                and not _contains_fatal_group_member(result)
            ):
                raise ModelUnloadError(
                    "Model load cleanup failed; ownership retained"
                ) from result
            if isinstance(result, BaseException):
                raise result

    def _get_model_registry(
        self, name: str, version: str | None = None
    ) -> SingleModelRegistry:
        if name not in self._models:
            raise ModelNotFound(name, version)

        return self._models[name]
