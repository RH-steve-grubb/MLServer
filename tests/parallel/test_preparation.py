"""Fixed offered load and worker replay through each native runtime integration."""

import asyncio
import json
import os
from pathlib import Path
import threading
import time
from typing import Any

import pytest

from mlserver import MLModel, Settings
from mlserver.parallel.registry import InferencePoolRegistry
from tests_support.workers import kill_between_response_writes

from ..utils import make_native_settings


async def hold_preparation(model: MLModel) -> MLModel:
    parameters = model.settings.parameters
    assert parameters is not None and parameters.extra is not None
    root = Path(parameters.extra["preparation_barrier"])
    prepare = getattr(model, "_prepare")

    def blocked(uri: str) -> Any:
        result = prepare(uri)
        if model.name == "loading-b":
            (root / "entered").touch()
            deadline = time.monotonic() + 10
            while not (root / "release").exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError("preparation barrier was not released")
                time.sleep(0.005)
        (root / f"{model.name}-{os.getpid()}.json").write_text(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "main_thread": threading.current_thread()
                    is threading.main_thread(),
                    "threaded": parameters.preparation_thread,
                }
            )
        )
        return result

    setattr(model, "_prepare", blocked)
    return model


@pytest.mark.usefixtures("restore_start_method")
@pytest.mark.parametrize("transport", ["queue", "zmq"])
@pytest.mark.parametrize("threaded", [False, True])
async def test_fixed_arrivals_during_native_preparation_and_replay(
    native_settings, native_request, tmp_path, transport, threaded
):
    kind = native_settings.implementation.__module__.split(".")[0].removeprefix(
        "mlserver_"
    )
    incoming = make_native_settings(kind, tmp_path / "incoming", 3)
    incoming.name = "loading-b"
    for settings in (native_settings, incoming):
        settings.parameters.preparation_thread = threaded
        settings.parameters.extra["preparation_barrier"] = str(tmp_path)
    registry = InferencePoolRegistry(
        Settings(
            parallel_workers=1,
            parallel_inference_transport=transport,
            environments_dir=str(tmp_path / "env"),
            metrics_dir=str(tmp_path / "metrics"),
        ),
        on_worker_load=[hold_preparation],
    )
    requests, observations = [], []
    load = None
    try:
        active = await registry.load_model(
            native_settings.implementation(native_settings)
        )
        load = asyncio.create_task(
            registry.load_model(incoming.implementation(incoming))
        )
        async with asyncio.timeout(15):
            while not (tmp_path / "entered").exists():
                if load.done():
                    await load
                    pytest.fail("load ended before entering preparation")
                await asyncio.sleep(0.005)
        loop = asyncio.get_running_loop()
        start = loop.time()

        async def predict(due):
            submitted = loop.time()
            result = await active.predict(native_request.model_copy(deep=True))
            assert result.outputs[0].data.root == [2.0]
            observations.append(
                {
                    "due_s": due - start,
                    "scheduling_delay_s": submitted - due,
                    "latency_ms": (loop.time() - submitted) * 1000,
                    "completed_before_release": not (tmp_path / "release").exists(),
                }
            )

        for index in range(16):
            due = start + index / 40
            await asyncio.sleep(max(0, due - loop.time()))
            requests.append(asyncio.create_task(predict(due)))
        if threaded:
            await asyncio.wait_for(asyncio.gather(*requests), 5)
        else:
            assert not any(request.done() for request in requests)
        assert not load.done()
        (tmp_path / "release").touch()
        await asyncio.wait_for(asyncio.gather(*requests), 10)
        loaded_b = await asyncio.wait_for(load, 10)
        assert (await loaded_b.predict(native_request.model_copy(deep=True))).outputs[
            0
        ].data.root == [3.0]
        assert sum(item["completed_before_release"] for item in observations) == (
            16 if threaded else 0
        )
        pool = registry._default_pool
        assert pool is not None and len(pool._workers) == 1
        original = set(pool._workers)

        async def check_receipts(pids):
            for pid in pids:
                for model in (native_settings, incoming):
                    receipt = json.loads(
                        (tmp_path / f"{model.name}-{pid}.json").read_text()
                    )
                    assert receipt == {
                        "pid": pid,
                        "main_thread": not threaded,
                        "threaded": threaded,
                    }

        await check_receipts(original)
        if threaded:
            # Wait for the response feeder's write boundary before killing its
            # process, preserving the queue required to confirm worker replay.
            worker = pool._workers[next(iter(original))]
            await kill_between_response_writes(worker, pool._dispatcher._responses)
            async with asyncio.timeout(30):
                while True:
                    current = set(pool._workers)
                    ready = set(pool._dispatcher._ready_workers)
                    if (
                        len(current) == 1
                        and not current & original
                        and ready == current
                    ):
                        break
                    await asyncio.sleep(0.01)
            await check_receipts(current)
            assert (await active.predict(native_request.model_copy(deep=True))).outputs[
                0
            ].data.root == [2.0]
            assert (
                await loaded_b.predict(native_request.model_copy(deep=True))
            ).outputs[0].data.root == [3.0]
        (tmp_path / "measurements.json").write_text(
            json.dumps(
                {
                    "runtime": kind,
                    "transport": transport,
                    "preparation_thread": threaded,
                    "offered_per_s": 40,
                    "correct": 16,
                    "requests": observations,
                    "initial_workers": sorted(original),
                    "final_workers": sorted(pool._workers),
                },
                indent=2,
            )
        )
    finally:
        (tmp_path / "release").touch()
        try:
            await registry.close()
        finally:
            tasks = [*requests, *([load] if load else [])]
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
