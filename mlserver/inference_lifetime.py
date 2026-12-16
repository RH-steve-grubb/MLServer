"""Admission and actual completion of requests using a model instance."""

import asyncio
from collections.abc import (
    Awaitable,
    Callable,
    Collection,
    Iterable,
    Iterator,
    MutableMapping,
)
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock, get_ident
from typing import TYPE_CHECKING, TypeVar

from .errors import ModelDraining, ModelNotReady
from .inference_capacity import InferenceCapacity, current_input

if TYPE_CHECKING:
    from .model import MLModel

T = TypeVar("T")


class ModelInstanceMap(MutableMapping["MLModel", T]):
    """Keep an owner per exact runtime object, independently of model equality."""

    def __init__(self) -> None:
        self._entries: dict[int, tuple[MLModel, T]] = {}

    def __getitem__(self, model: "MLModel") -> T:
        return self._entries[id(model)][1]

    def __setitem__(self, model: "MLModel", value: T) -> None:
        self._entries[id(model)] = (model, value)

    def __delitem__(self, model: "MLModel") -> None:
        del self._entries[id(model)]

    def __iter__(self) -> Iterator["MLModel"]:
        return (model for model, _ in self._entries.values())

    def __len__(self) -> int:
        return len(self._entries)


class _RequestUse:
    def __init__(
        self,
        pending: set[asyncio.Future[None]],
        on_idle: Callable[[], None],
        on_complete: Callable[[], None] | None,
    ) -> None:
        self._pending = pending
        self._on_idle = on_idle
        self._on_complete = on_complete
        self._done = asyncio.get_running_loop().create_future()
        pending.add(self._done)
        self._owners = 1
        self._lock = Lock()
        self._owner_thread = get_ident()
        self._tasks: set[asyncio.Future] = set()

    def retain(self) -> bool:
        # A model can dispatch from a foreign event loop. An inherited context
        # can also outlive its request and must never reopen a completed use.
        with self._lock:
            if not self._owners:
                return False
            self._owners += 1
            return True

    def release(self) -> None:
        with self._lock:
            self._owners -= 1
            if self._owners:
                return
        loop = self._done.get_loop()
        if get_ident() == self._owner_thread:
            self._complete()
        else:
            loop.call_soon_threadsafe(self._complete)

    def _complete(self) -> None:
        if self._on_complete is not None:
            self._on_complete()
            self._on_complete = None
        self._pending.remove(self._done)
        self._done.set_result(None)
        if not self._pending:
            self._on_idle()
        del self._on_idle

    def own(self, task: asyncio.Future) -> None:
        if task in self._tasks or not self.retain():
            return

        # The admission ledger owns the task even if the client cancels and
        # nothing else keeps a strong reference to its coroutine.
        def settled(done: asyncio.Future) -> None:
            if not done.cancelled():
                done.exception()
            self._tasks.remove(done)
            self.release()

        self._tasks.add(task)
        task.add_done_callback(settled)


InferenceUses = tuple[_RequestUse, ...]
_current: ContextVar[InferenceUses] = ContextVar("inference_uses", default=())
_on_admission: ContextVar[Callable[[], None] | None] = ContextVar(
    "on_inference_admission", default=None
)
_stream: ContextVar["_StreamLifetime | None"] = ContextVar(
    "inference_stream", default=None
)


class _StreamLifetime:
    """Separate cancellable generation from declared, task-local finalization."""

    def __init__(self) -> None:
        self.task: asyncio.Task | None = None
        self.cleaning = 0

    @contextmanager
    def activate(self) -> Iterator[None]:
        self.task = asyncio.current_task()
        token = _stream.set(self)
        try:
            yield
        finally:
            _stream.reset(token)

    def cancel(self, driver: asyncio.Task) -> None:
        if not self.cleaning:
            driver.cancel()


@contextmanager
def inference_cleanup() -> Iterator[None]:
    """Protect a streaming iterator's finalizer from MLServer cancellation.

    Use inside the iterator's ``finally`` block, including cleanup reached on
    natural exhaustion. Keep generation and yields outside this scope. Cleanup
    stays in the iterator's task, preserving task-local cancellation scopes.
    ``shutdown_cleanup_timeout`` bounds the server's wait for finalization and
    reports failure if it cannot settle. It does not bound finalizer execution
    or process termination: asyncio.run() still cancels and joins pending tasks,
    so finalizers that defer cancellation can keep the CLI alive past the timeout.
    This does not shield arbitrary direct cancellation of the driver or make
    unmarked generator code uncancellable.
    """
    stream = _stream.get()
    if stream is None or stream.task is not asyncio.current_task():
        raise RuntimeError("inference_cleanup() requires an MLServer stream iterator")
    stream.cleaning += 1
    try:
        yield
    finally:
        stream.cleaning -= 1


@contextmanager
def observe_inference_admission(callback: Callable[[], None]) -> Iterator[None]:
    token = _on_admission.set(callback)
    try:
        yield
    finally:
        _on_admission.reset(token)


def current_inference_uses() -> InferenceUses:
    return _current.get()


@contextmanager
def use_inference(uses: InferenceUses) -> Iterator[None]:
    token = _current.set(uses)
    try:
        yield
    finally:
        _current.reset(token)


def retain_inference(*, capacity_only: bool = False) -> Callable[[], None] | None:
    """Extend request lifetimes across a single or batched handoff.

    With capacity_only, retain only requests with capacity accounting enabled.
    """
    releases = tuple(
        use.release
        for use in _current.get()
        if (not capacity_only or use._on_complete is not None) and use.retain()
    )
    if not releases:
        return None

    def release() -> None:
        for finish in releases:
            finish()

    return release


async def finish_inference(operation: Awaitable[T]) -> T:
    """Keep native or queued work owned if its client stops waiting."""
    uses = _current.get()
    if not uses:
        return await operation

    task = asyncio.ensure_future(operation)
    own_inference_task(task)
    return await asyncio.shield(task)


def own_inference_task(task: asyncio.Future) -> None:
    """Retain the model until the task actually exits, including cleanup."""
    for use in _current.get():
        use.own(task)


class InferenceAdmission:
    def __init__(self) -> None:
        self._uses: ModelInstanceMap[set[asyncio.Future[None]]] = ModelInstanceMap()
        self._draining: set[int] = set()
        self.closed = False
        self._load_generation = object()
        self.capacity: InferenceCapacity | None = None

    def close_loading(self) -> None:
        """Reject new preparations and invalidate guards from this activation."""
        self.closed = True
        self._load_generation = object()

    def load_guard(self, name: str, version: str | None = None) -> Callable[[], None]:
        """Bind preparation/publication to the activation that accepted it."""
        generation = self._load_generation

        def check() -> None:
            if self.closed or generation is not self._load_generation:
                error = ModelDraining(name, version)
                # Shutdown is an interrupted operation, not a bad artifact.
                setattr(error, "_interrupted", True)
                raise error

        check()
        return check

    def is_draining(self, model: "MLModel") -> bool:
        return (
            self.closed
            or id(model) in self._draining
            or bool(model._pending_worker_swaps)
        )

    @property
    def has_pending(self) -> bool:
        return any(self._uses.values())

    def check(self, model: "MLModel", name: str, version: str | None = None) -> None:
        if self.is_draining(model):
            raise ModelDraining(model.name, model.version)
        if not model._is_loaded:
            raise ModelNotReady(name, version)

    @contextmanager
    def accept(
        self, model: "MLModel", name: str, version: str | None = None
    ) -> Iterator["MLModel"]:
        self.check(model, name, version)

        capacity = self.capacity
        on_complete = self._reserve(model, capacity) if capacity is not None else None
        pending = self._uses.setdefault(model, set())

        # Completion removes the entry synchronously on the admission loop.
        # Fast in-process predictions need no queued retirement callback.
        def forget_idle() -> None:
            del self._uses[model]

        use = _RequestUse(pending, forget_idle, on_complete)
        with use_inference((use,)):
            try:
                on_admission = _on_admission.get()
                if on_admission is not None:
                    on_admission()
                yield model
            finally:
                use.release()

    @staticmethod
    def _reserve(model: "MLModel", capacity: InferenceCapacity) -> Callable[[], None]:
        pool = model._dispatcher
        capacity.acquire(pool)
        reservation = current_input.get()
        if reservation is not None and not reservation.retain():
            reservation = None

        def complete() -> None:
            capacity.release(pool)
            if reservation is not None:
                reservation.release()

        return complete

    async def _wait(self, models: Collection["MLModel"]) -> None:
        while futures := {
            done for model in models for done in self._uses.get(model, ())
        }:
            # Cancelling the drain must leave the actual execution owned.
            await asyncio.wait(futures)

    @contextmanager
    def changing(
        self,
    ) -> Iterator[Callable[[Iterable["MLModel | None"]], Awaitable[None]]]:
        # Keep a strong reference while each identity is in the gate.
        owned: dict[int, MLModel] = {}

        async def drain(models: Iterable["MLModel | None"]) -> None:
            targets = {id(model): model for model in models if model is not None}
            owned.update(targets)
            self._draining.update(targets)
            await self._wait(targets.values())

        try:
            yield drain
        finally:
            # W0 owns the serving state after a failed mutation. Clearing the
            # drain gate never changes readiness or restores worker routing.
            self._draining.difference_update(owned)

    async def shutdown(self) -> None:
        self.close_loading()
        await self.wait_for_cleanup()

    async def wait_for_cleanup(self) -> None:
        """Join remaining owners after shutdown has stopped response production."""
        await self._wait(tuple(self._uses))
