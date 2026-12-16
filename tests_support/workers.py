"""Process synchronization shared by standalone worker integration suites."""

import asyncio
from multiprocessing.connection import wait
from multiprocessing.process import BaseProcess
from multiprocessing.queues import Queue

import pytest


async def kill_between_response_writes(worker: BaseProcess, responses: Queue) -> None:
    """Confirm exit at a write boundary without poisoning a replay response queue."""
    writer_lock = getattr(responses, "_wlock", None)
    if writer_lock is None:
        pytest.skip("Worker kill requires the shared response writer lock")
    acquired = False
    try:
        async with asyncio.timeout(10):
            while not acquired:
                acquired = writer_lock.acquire(False)
                if not acquired:
                    await asyncio.sleep(0.01)
        worker.kill()
        # No cancellation point between kill and releasing the lock. The
        # sentinel confirms exit without stealing the registry's waitpid.
        assert wait([worker.sentinel], timeout=10), "Killed worker did not exit"
    finally:
        if acquired:
            writer_lock.release()
