"""Bound preparation jobs independently of prediction execution capacity."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
from threading import Lock
import traceback
from typing import Any, Callable, Generic, TypeVar

from .context import check_model_load_current
from .errors import ModelLoadError
from .logging import logger
from .settings import ModelSettings

T = TypeVar("T")
_slot = Lock()
_disposal_lock = Lock()


@dataclass(eq=False)
class _FailedDisposal(Generic[T]):
    """Retain exact cleanup responsibility until the owner process exits."""

    result: T
    discard: Callable[[T], None]
    error: BaseException
    interruption: BaseException


_failed_disposals: list[_FailedDisposal[Any]] = []


def check_preparation_cleanup() -> None:
    """Report unrecoverable disposal without retrying a possibly partial callback."""
    with _disposal_lock:
        failures = tuple(_failed_disposals)
    if failures:
        error = ModelLoadError(
            "Model preparation cleanup failed; resources remain owned and "
            "further preparation requires a process restart"
        )
        error.cleanup_error = failures[0].error
        setattr(error, "preparation_cleanup", failures[0])
        setattr(error, "preparation_cleanup_failures", failures)
        raise error from failures[0].error


def _discard_result(
    result: T, discard: Callable[[T], None], interruption: BaseException
) -> bool:
    try:
        discard(result)
    except BaseException as error:
        owner = _FailedDisposal(result, discard, error, interruption)
        # Establish a process-owned strong reference before diagnostic frames
        # are cleared, even if callers drop the original interruption.
        with _disposal_lock:
            _failed_disposals.append(owner)
        setattr(interruption, "cleanup_error", error)
        setattr(interruption, "preparation_cleanup", owner)
        _clear_preparation_frames(error)
        logger.error(
            "Model preparation disposal failed; resources and capacity remain "
            "owned until process restart",
            exc_info=error,
        )
        return False
    return True


def _clear_preparation_frames(error: BaseException) -> None:
    """Release partial native values held only by a finished failing frame.

    Preserve exception types, messages and traceback locations for diagnostics.
    Running frames are left alone. Explicit cleanup owners are not removed.
    """
    pending = [error]
    seen: set[int] = set()
    while pending:
        failure = pending.pop()
        if id(failure) in seen:
            continue
        seen.add(id(failure))
        traceback.clear_frames(failure.__traceback__)
        if failure.__cause__ is not None:
            pending.append(failure.__cause__)
        if failure.__context__ is not None:
            pending.append(failure.__context__)
        if isinstance(failure, BaseExceptionGroup):
            pending.extend(failure.exceptions)


@dataclass
class PreparedModel(Generic[T]):
    """Own a complete native value until candidate transfer or explicit disposal."""

    value: T | None

    def discard(self) -> None:
        """Drop native ownership even when a completed Future retains us."""
        self.value = None

    def take(self) -> T:
        """Transfer ownership to the candidate without retaining another copy."""
        value = self.value
        if value is None:
            raise RuntimeError("Prepared model was already transferred or discarded")
        self.value = None
        return value


async def prepare_in_thread(
    prepare: Callable[[], T], discard: Callable[[T], None] = lambda result: None
) -> T:
    """Run one job per process, rejecting additional jobs without a wait queue.

    The executor is created at submission, after worker startup. A cancelled
    waiter keeps owning native work and its slot until completion and disposal.
    All runtimes share the same process-local bound.
    Failed disposal retains the exact result and capacity until process exit;
    subsequent preparation and shutdown report the unrecoverable cleanup.
    """
    check_model_load_current()
    check_preparation_cleanup()
    if not _slot.acquire(blocking=False):
        raise ModelLoadError("Model preparation capacity exhausted (one job, no queue)")
    executor = None
    release_slot = True
    try:
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="model-prepare")

        def run() -> T:
            check_model_load_current()
            check_preparation_cleanup()
            return prepare()

        future = asyncio.get_running_loop().run_in_executor(
            executor, copy_context().run, run
        )
        try:
            result = await asyncio.shield(future)
        except asyncio.CancelledError as interruption:
            while not future.done():
                try:
                    await asyncio.shield(future)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            if not future.cancelled():
                error = future.exception()
                if error is not None:
                    _clear_preparation_frames(error)
                    logger.error("Abandoned model preparation failed", exc_info=error)
                else:
                    release_slot = _discard_result(
                        future.result(), discard, interruption
                    )
            del future
            raise
        try:
            check_model_load_current()
            check_preparation_cleanup()
        except BaseException as interruption:
            release_slot = _discard_result(result, discard, interruption)
            raise
        return result
    finally:
        if executor is not None:
            executor.shutdown(wait=False)
        if release_slot:
            _slot.release()


async def prepare_model(
    prepare: Callable[[], T],
    settings: ModelSettings,
    discard: Callable[[T], None],
) -> T:
    """Prepare synchronously by default and return only a current complete result.

    A runtime supplies its own construction and result disposal. The caller
    transfers the result into its candidate without another suspension point;
    the registry retains publication and request-draining responsibility.
    Disposal must be synchronous and release the supplied result on success.
    A failed disposal is retained and reported, with process restart required.
    """
    check_model_load_current()
    check_preparation_cleanup()
    threaded = bool(settings.parameters and settings.parameters.preparation_thread)
    try:
        result = await prepare_in_thread(prepare, discard) if threaded else prepare()
    except Exception as error:
        # Constructors/parsers may have acquired native resources before
        # raising. A retained diagnostic must not retain their finished frames'
        # native locals after preparation has settled.
        _clear_preparation_frames(error)
        raise
    try:
        check_model_load_current()
    except BaseException as interruption:
        _discard_result(result, discard, interruption)
        raise
    return result
