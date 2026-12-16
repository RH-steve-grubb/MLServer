"""Check how the server worker count translates into ONNX sessions."""

import asyncio
import json
import multiprocessing
import os
import threading
from collections.abc import Iterator
from multiprocessing.connection import Connection, wait
from multiprocessing.queues import Queue
from multiprocessing.synchronize import Event
from pathlib import Path

import onnx
from onnx import TensorProto, helper
import pytest

from mlserver import MLModel, ModelSettings, Settings
from mlserver.parallel.pool import InferencePool
from mlserver.parallel.registry import InferencePoolRegistry
from mlserver.settings import ModelParameters
from mlserver.types import InferenceRequest
from mlserver_onnx import OnnxModel
from tests_support.workers import kill_between_response_writes

from .test_execution_profile import _record_first_prediction


def _send_while_holding_writer(
    responses: Queue, release_writer: Event, finish: Connection
) -> None:
    send_bytes = getattr(responses, "_send_bytes")

    def send(data: bytes) -> None:
        send_bytes(data)
        if not release_writer.wait(10):
            raise RuntimeError("Test did not release the response writer")

    setattr(responses, "_send_bytes", send)
    responses.put("reply")
    if not finish.poll(20):
        raise RuntimeError("Test did not stop the response writer")
    finish.recv()
    responses.close()
    responses.join_thread()


async def test_worker_kill_waits_for_response_writer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Purpose: Receiving a complete queue reply must not be mistaken for the
    # sender's feeder having released its shared write lock.
    # Expect: The replication test's kill waits for that lock, confirms child
    # exit without stealing waitpid from the registry, and leaves the queue
    # usable by a replacement writer.
    # Method: A real spawned process sends a reply and event-holds its feeder
    # inside the write critical section. Observe the parent's lock attempt;
    # guard kill so the old unsafe ordering fails without poisoning the queue.
    context = multiprocessing.get_context("spawn")
    responses = context.Queue()
    writer_lock = getattr(responses, "_wlock")
    if writer_lock is None:
        responses.close()
        pytest.skip("Windows queue writes do not use a shared writer lock")
    release_writer = context.Event()
    # A killed waiter can corrupt a multiprocessing.Event's notification
    # counters too. Its main thread waits on a pipe instead of a shared lock.
    finish_reader, finish_writer = context.Pipe(duplex=False)
    worker = context.Process(
        target=_send_while_holding_writer,
        args=(responses, release_writer, finish_reader),
    )
    replacement = None
    killer = observed = None
    entered = asyncio.Event()
    acquired = threading.Event()
    loop = asyncio.get_running_loop()
    kill = worker.kill

    class ObservedLock:
        def acquire(self, block: bool = True, timeout: float | None = None) -> bool:
            loop.call_soon_threadsafe(entered.set)
            result = writer_lock.acquire(block, timeout)
            if result:
                acquired.set()
            return result

        def release(self) -> None:
            writer_lock.release()

    def checked_kill() -> None:
        assert acquired.is_set(), "Worker killed before its response writer quiesced"
        kill()

    try:
        worker.start()
        assert await asyncio.to_thread(responses.get, True, 5) == "reply"
        monkeypatch.setattr(responses, "_wlock", ObservedLock())
        monkeypatch.setattr(worker, "kill", checked_kill)
        killer = asyncio.create_task(kill_between_response_writes(worker, responses))
        observed = asyncio.create_task(entered.wait())
        done, _ = await asyncio.wait(
            (killer, observed), timeout=5, return_when=asyncio.FIRST_COMPLETED
        )
        assert done, "Kill did not reach either synchronization boundary"
        if killer.done():
            await killer
        assert entered.is_set() and not acquired.is_set()
        assert not wait([worker.sentinel], timeout=0)
        release_writer.set()
        await asyncio.wait_for(killer, 5)
        assert wait([worker.sentinel], timeout=0)

        # The replacement must be able to use the same shared queue lock.
        monkeypatch.setattr(responses, "_wlock", writer_lock)
        replacement = context.Process(
            target=_send_while_holding_writer,
            args=(responses, release_writer, finish_reader),
        )
        replacement.start()
        assert await asyncio.to_thread(responses.get, True, 5) == "reply"
    finally:
        release_writer.set()
        finish_writer.send(None)
        monkeypatch.setattr(responses, "_wlock", writer_lock)
        if observed is not None:
            observed.cancel()
            await asyncio.gather(observed, return_exceptions=True)
        if killer is not None:
            await asyncio.gather(killer, return_exceptions=True)
        for child in (worker, replacement):
            if child is None:
                continue
            if child.pid is None:
                child.close()
                continue
            await asyncio.to_thread(child.join, 5)
            if child.is_alive():
                if child is worker:
                    kill()
                else:
                    child.kill()
                await asyncio.to_thread(child.join, 5)
            assert not child.is_alive()
            child.close()
        responses.close()
        responses.join_thread()
        finish_reader.close()
        finish_writer.close()


@pytest.fixture
def restore_multiprocessing_start_method() -> Iterator[None]:
    previous = multiprocessing.get_start_method(allow_none=True)
    yield
    multiprocessing.set_start_method(previous, force=True)


async def _record_session_load(model: MLModel) -> MLModel:
    await _record_first_prediction(model)
    assert isinstance(model, OnnxModel) and model._onnx_settings is not None
    options = model._onnx_settings.session_options
    assert options is not None
    receipt = Path(f"{options['profile_file_prefix']}-loaded.json")
    load = model.load

    async def record() -> bool:
        loaded = await load()
        assert loaded and model._model is not None
        # A second load of this model in the same worker must fail the count check.
        with receipt.open("x") as stream:
            json.dump({"pid": os.getpid(), "version": model.version}, stream)
        return loaded

    setattr(model, "load", record)
    return model


@pytest.mark.usefixtures("restore_multiprocessing_start_method")
@pytest.mark.parametrize(
    ("worker_count", "grouped"),
    [(1, False), (2, False), (1, True)],
    ids=["shared-1", "shared-2", "groups-1"],
)
@pytest.mark.parametrize(
    "provider",
    [
        "CPUExecutionProvider",
        pytest.param("CUDAExecutionProvider", marks=pytest.mark.cuda),
    ],
)
async def test_model_sessions_follow_pool_worker_count(
    tmp_path: Path, worker_count: int, grouped: bool, provider: str, cuda_device_id: int
) -> None:
    cuda = provider == "CUDAExecutionProvider"
    if cuda:
        from .test_cuda import HAS_CUDA

        if not HAS_CUDA:
            pytest.skip("Requires a working CUDA provider")

    models: dict[str, MLModel] = {}
    for name, offset in (("w6-a", 2), ("w6-b", 3)):
        graph = helper.make_graph(
            [helper.make_node("Add", ["x", "offset"], ["y"])],
            name,
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
            [helper.make_tensor("offset", TensorProto.FLOAT, [1], [offset])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        model.ir_version = 9
        artifact = tmp_path / f"{name}.onnx"
        onnx.save(model, artifact)
        extra = {
            "providers": [provider],
            "session_options": {
                "enable_profiling": True,
                "profile_file_prefix": str(tmp_path / name),
                "intra_op_num_threads": 1,
                "inter_op_num_threads": 1,
            },
            **(
                {
                    "provider_options": {"device_id": cuda_device_id},
                    "session_config_entries": {"session.disable_cpu_ep_fallback": "1"},
                }
                if cuda
                else {}
            ),
        }
        models[name] = OnnxModel(
            ModelSettings(
                name=name,
                implementation=OnnxModel,
                parameters=ModelParameters(
                    uri=str(artifact),
                    version="1",
                    inference_pool_gid=name if grouped else None,
                    extra=extra,
                ),
            )
        )

    registry = InferencePoolRegistry(
        Settings(
            parallel_workers=worker_count,
            environments_dir=str(tmp_path / "env"),
            metrics_dir=str(tmp_path / "metrics"),
        ),
        on_worker_load=[_record_session_load],
    )
    request = InferenceRequest.model_validate(
        {
            "inputs": [{"name": "x", "shape": [1], "datatype": "FP32", "data": [5.0]}],
            "outputs": [{"name": "y"}],
        }
    )
    try:
        async with asyncio.timeout(120):
            loaded = {
                name: await registry.load_model(model) for name, model in models.items()
            }
            default = registry._default_pool
            assert default is not None
            pools: dict[str | None, InferencePool] = {None: default}
            for name, pool in registry._pools.items():
                pools[name] = pool
            assert set(pools) == ({None, *models} if grouped else {None})

            def inventory() -> dict[str | None, set[int]]:
                return {name: set(pool._workers) for name, pool in pools.items()}

            async def check_sessions(pids: dict[str | None, set[int]]) -> None:
                assert all(len(owners) == worker_count for owners in pids.values())
                assert len(set().union(*pids.values())) == worker_count * len(pools)
                for name, expected in (("w6-a", 7.0), ("w6-b", 8.0)):
                    owners = pids[name if grouped else None]
                    for _ in owners:
                        response = await loaded[name].predict(request)
                        assert response.outputs[0].data.root == [expected]
                    for pid in owners:
                        session = tmp_path / f"{name}-{pid}-loaded.json"
                        assert json.loads(session.read_text()) == {
                            "pid": pid,
                            "version": "1",
                        }
                        receipt = json.loads(
                            (tmp_path / f"{name}-{pid}.json").read_text()
                        )
                        assert receipt["pid"] == pid
                        assert receipt["threads"] == [1, 1]
                        assert receipt["providers"][0] == provider
                        if cuda:
                            options = receipt["options"][provider]
                            assert int(options["device_id"]) == cuda_device_id
                        trace = json.loads(Path(receipt["trace"]).read_text())
                        assert {
                            event["args"]["provider"]
                            for event in trace
                            if event.get("pid") == pid
                            and event.get("args", {}).get("op_name") == "Add"
                            and "provider" in event["args"]
                        } == {provider}
                    for pid in set().union(*pids.values()) - owners:
                        assert not (tmp_path / f"{name}-{pid}-loaded.json").exists()

            before = inventory()
            await check_sessions(before)
            key = "w6-a" if grouped else None
            pool = pools[key]
            killed = next(iter(before[key]))
            await kill_between_response_writes(pool._workers[killed], pool._responses)
            while True:
                after = inventory()
                ready = set(pool._dispatcher._ready_workers)
                if (
                    killed not in ready
                    and len(ready) == worker_count
                    and ready == after[key]
                ):
                    break
                await asyncio.sleep(0.05)
            assert after[key] & before[key] == before[key] - {killed}
            assert all(before[name] == after[name] for name in pools if name != key)
            await check_sessions(after)
    finally:
        await registry.close()
