import asyncio
import aiohttp
import socket
import pytest
from grpc import aio
from httpx import AsyncClient, TransportError

import yaml  # type: ignore[import-untyped]

import os

from pathlib import Path
from mlserver.settings import ModelSettings, ModelParameters

from itertools import filterfalse
from string import Template
from asyncio import subprocess
from aiohttp.client_exceptions import (
    ClientConnectorError,
    ClientConnectionResetError,
    ClientOSError,
    ServerDisconnectedError,
)
from aiohttp_retry import RetryClient, ExponentialRetry

from mlserver.server import MLServer
from mlserver.logging import logger
from mlserver.utils import generate_uuid
from mlserver.types import RepositoryIndexResponse, InferenceRequest, InferenceResponse

TEST_TRUSTED_RUNTIMES_ARTIFACT_ENV = "MLSERVER_TEST_TRUSTED_RUNTIMES_ARTIFACT_PATH"


async def wait_for_startup(
    server: MLServer,
    startup: asyncio.Task[None],
    *,
    wait_for_grpc: bool = False,
    timeout: float = 15,
) -> None:
    """Require model startup and live transports without retrying tested requests."""

    async def ready() -> None:
        while not server._data_plane.is_startup_complete:
            await asyncio.sleep(0.01)
        settings = server._settings
        async with AsyncClient(
            base_url=f"http://{settings.host}:{settings.http_port}",
            timeout=0.5,
            trust_env=False,
        ) as client:
            while True:
                try:
                    response = await client.get("/v2/health/live")
                except TransportError:
                    pass
                else:
                    if response.status_code == 200:
                        break
                await asyncio.sleep(0.01)
        if wait_for_grpc:
            async with aio.insecure_channel(
                f"{settings.host}:{settings.grpc_port}"
            ) as channel:
                await channel.channel_ready()

    readiness = asyncio.create_task(ready())
    try:
        async with asyncio.timeout(timeout):
            await asyncio.wait(
                (startup, readiness), return_when=asyncio.FIRST_COMPLETED
            )
            if startup.done():
                await startup
                pytest.fail("Server exited during startup")
            await readiness
    finally:
        readiness.cancel()
        await asyncio.gather(readiness, return_exceptions=True)


async def wait_for_event_or_task(
    entered: asyncio.Event, operation: asyncio.Task, timeout: float = 5
) -> None:
    """Require stage entry, surfacing an operation that ends before reaching it."""
    waiter = asyncio.create_task(entered.wait())
    try:
        await asyncio.wait(
            (waiter, operation), timeout=timeout, return_when=asyncio.FIRST_COMPLETED
        )
        if entered.is_set():
            return
        if operation.done():
            await operation
            raise AssertionError("operation completed before entering the stage")
        raise TimeoutError("operation did not enter the stage before the watchdog")
    finally:
        waiter.cancel()
        await asyncio.gather(waiter, return_exceptions=True)


def get_available_ports(n: int = 1) -> list[int]:
    ports: set[int] = set()

    while len(ports) < n:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("", 0))
        port = s.getsockname()[1]
        s.close()

        # The ports set will ensure there are no duplicates
        ports.add(port)

    return list(ports)


async def _run(cmd):
    process = await asyncio.create_subprocess_shell(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )

    return_code = await process.wait()
    if return_code != 0:
        _, stderr = await process.communicate()
        logger.debug(f"Failed to run command '{cmd}'")
        logger.debug(stderr.decode("utf-8"))
        raise Exception(f"Command '{cmd}' failed with code '{return_code}'")


def _render_env_yml(src_env_yml: str, dst_env_yml: str):
    with open(src_env_yml, "r") as src_env_file:
        env = Template(src_env_file.read()).substitute(os.environ)
    with open(dst_env_yml, "w") as dst_env_file:
        dst_env_file.write(env)


def _read_env(env_yml: str) -> dict:
    with open(env_yml, "r") as env_file:
        return yaml.safe_load(env_file.read())


def _write_env(env: dict, env_yml: str):
    with open(env_yml, "w") as env_file:
        env_file.write(yaml.dump(env))


def _is_python(dep: str) -> bool:
    return "python" in dep


def _inject_python_version(
    version: tuple[int, int],
    env_yml: str,
    tarball_path: str,
) -> str:
    """
    To test the same environment.yml fixture we've got with different Python
    versions across environments, we inject dynamically the requested version.
    """
    env = _read_env(env_yml)
    major, minor = version
    without_python = list(filterfalse(_is_python, env["dependencies"]))
    with_env_python = [f"python == {major}.{minor}", *without_python]
    env["dependencies"] = with_env_python

    dst_folder = os.path.dirname(tarball_path)
    new_env_yml = os.path.join(dst_folder, f"environment-py{major}{minor}.yml")
    _write_env(env, new_env_yml)
    return new_env_yml


async def _pack_with_venv(version: tuple[int, int], req_txt: str, tarball_path: str):
    """
    Create a tarball of a Python environment using venv, pip, and tarfile.
    """
    import tempfile
    import tarfile

    uuid = generate_uuid()
    env_name = f"mlserver-{uuid}"

    # Create a temporary directory for the venv
    with tempfile.TemporaryDirectory() as tmp_dir:
        venv_path = os.path.join(tmp_dir, env_name)

        # Create venv with the requested Python version
        major, minor = version
        python_exe = f"python{major}.{minor}"

        try:
            # Check if the specific Python version is available
            await _run(f"{python_exe} --version")
        except Exception:
            # Fall back to system python if specific version not available
            logger.warning(f"Python {major}.{minor} not found, using system python")
            python_exe = "python3"

        # Create the virtual environment
        await _run(f"{python_exe} -m venv --copies {venv_path}")

        # Upgrade pip and install dependencies
        pip_exe = os.path.join(venv_path, "bin", "pip")
        await _run(f"{pip_exe} install --upgrade pip")
        await _run(f"cd {os.path.dirname(req_txt)} && {pip_exe} install -r {req_txt}")

        # Create tarball from the venv directory
        with tarfile.open(tarball_path, "w:gz") as tar:
            tar.add(venv_path, arcname=".")


async def _pack_with_conda(version: tuple[int, int], env_yml: str, tarball_path: str):
    """
    Create a tarball of a Python environment using conda and conda-pack.
    """
    uuid = generate_uuid()
    fixed_env_yml = _inject_python_version(version, env_yml, tarball_path)
    env_name = f"mlserver-{uuid}"
    try:
        await _run(f"conda env create -n {env_name} -f {fixed_env_yml}")
        # NOTE: We exclude Python's symlink into 3.1 for >=3.11
        # See https://github.com/conda/conda-pack/issues/244#issuecomment-1361094094
        await _run(
            "conda-pack"
            " --ignore-missing-files "
            " --exclude lib/python3.1"
            f" -n {env_name}"
            f" -o {tarball_path}"
        )
    finally:
        await _run(f"conda env remove -n {env_name}")


async def _pack(
    use_conda: bool, version: tuple[int, int], source_file: str, tarball_path: str
):
    """
    Create an environment tarball.
    Uses either conda-pack or venv based on USE_CONDA env variable.
    """
    if use_conda:
        # Use conda-pack based implementation
        await _pack_with_conda(version, source_file, tarball_path)
    else:
        # Use venv-based implementation
        await _pack_with_venv(version, source_file, tarball_path)


def _get_tarball_name(version: tuple[int, int]) -> str:
    major, minor = version
    return f"environment-py{major}{minor}.tar.gz"


class RESTClient:
    def __init__(self, http_server: str):
        self._session = aiohttp.ClientSession(raise_for_status=True)
        self._http_server = http_server

    async def close(self):
        await self._session.close()

    async def _retry_get(self, endpoint: str):
        retry_options = ExponentialRetry(
            attempts=10,
            start_timeout=0.5,
            statuses={400},
            exceptions={
                ClientConnectorError,
                ClientConnectionResetError,
                ClientOSError,
                ServerDisconnectedError,
                ConnectionRefusedError,
            },
        )
        retry_client = RetryClient(raise_for_status=True, retry_options=retry_options)

        async with retry_client:
            await retry_client.get(endpoint)

    async def wait_until_ready(self) -> None:
        endpoint = f"http://{self._http_server}/v2/health/ready"
        await self._retry_get(endpoint)

    async def wait_until_model_ready(self, model_name: str) -> None:
        endpoint = f"http://{self._http_server}/v2/models/{model_name}/ready"
        await self._retry_get(endpoint)

    async def wait_until_model_indexed(
        self, model_name: str, timeout_s: float = 20.0
    ) -> None:
        deadline = asyncio.get_running_loop().time() + timeout_s
        while asyncio.get_running_loop().time() < deadline:
            try:
                loaded_models = await self.list_indexed_models()
            except aiohttp.ClientError:
                await asyncio.sleep(0.5)
                continue
            if model_name in {model.name for model in loaded_models}:
                return
            await asyncio.sleep(0.5)

        raise AssertionError(
            f"Model '{model_name}' was not indexed within {timeout_s}s."
        )

    async def wait_until_live(self) -> None:
        endpoint = f"http://{self._http_server}/v2/health/live"
        await self._retry_get(endpoint)

    async def ready(self) -> bool:
        endpoint = f"http://{self._http_server}/v2/health/ready"
        res = await self._session.get(endpoint)
        return res.status == 200

    async def live(self) -> bool:
        endpoint = f"http://{self._http_server}/v2/health/live"
        res = await self._session.get(endpoint)
        return res.status == 200

    async def _list_models(self, payload: dict) -> RepositoryIndexResponse:
        endpoint = f"http://{self._http_server}/v2/repository/index"
        response = await self._session.post(endpoint, json=payload)

        raw_payload = await response.text()
        return RepositoryIndexResponse.parse_raw(raw_payload)

    async def list_models(self) -> RepositoryIndexResponse:
        return await self._list_models({"ready": True})

    async def list_indexed_models(self) -> RepositoryIndexResponse:
        return await self._list_models({})

    async def infer(
        self, model_name: str, inference_request: InferenceRequest
    ) -> InferenceResponse:
        endpoint = f"http://{self._http_server}/v2/models/{model_name}/infer"
        response = await self._session.post(
            endpoint, json=inference_request.model_dump()
        )

        raw_payload = await response.text()
        return InferenceResponse.parse_raw(raw_payload)


def make_native_settings(kind: str, folder: Path, offset: int = 2) -> ModelSettings:
    """Use built-in runtimes and tiny, distinguishable persisted native models."""
    if kind not in {"sklearn", "xgboost", "lightgbm", "onnx"}:
        raise ValueError(f"Unsupported preparation-test runtime: {kind}")

    import numpy as np

    folder.mkdir(parents=True, exist_ok=True)
    extra = {}
    if kind == "sklearn":
        joblib = pytest.importorskip("joblib")
        pytest.importorskip("mlserver_sklearn")
        from sklearn.dummy import DummyRegressor

        estimator = DummyRegressor(strategy="constant", constant=offset).fit(
            [[0.0], [1.0]], [offset, offset]
        )
        artifact = folder / "model.joblib"
        joblib.dump(estimator, artifact)
        implementation = "mlserver_sklearn.SKLearnModel"
    elif kind == "xgboost":
        xgb = pytest.importorskip("xgboost")
        pytest.importorskip("mlserver_xgboost")
        estimator = xgb.XGBRegressor(
            n_estimators=2,
            max_depth=1,
            n_jobs=1,
            base_score=offset,
            learning_rate=0,
            objective="reg:squarederror",
        ).fit(np.array([[0.0], [1.0]]), np.array([offset, offset]))
        artifact = folder / "model.json"
        estimator.save_model(artifact)
        implementation = "mlserver_xgboost.XGBoostModel"
    elif kind == "lightgbm":
        lgb = pytest.importorskip("lightgbm")
        pytest.importorskip("mlserver_lightgbm")
        estimator = lgb.train(
            {
                "objective": "regression",
                "verbosity": -1,
                "num_threads": 1,
                "min_data_in_leaf": 1,
                "min_data_in_bin": 1,
            },
            lgb.Dataset(np.arange(4).reshape(-1, 1), label=[offset] * 4),
            num_boost_round=2,
        )
        artifact = folder / "model.bst"
        estimator.save_model(artifact)
        implementation = "mlserver_lightgbm.LightGBMModel"
    else:
        onnx = pytest.importorskip("onnx")
        pytest.importorskip("mlserver_onnx")
        from onnx import helper, TensorProto

        graph = helper.make_graph(
            [helper.make_node("Add", ["x", "offset"], ["predict"])],
            "prepared",
            [helper.make_tensor_value_info("x", TensorProto.DOUBLE, [1, 1])],
            [helper.make_tensor_value_info("predict", TensorProto.DOUBLE, [1, 1])],
            [helper.make_tensor("offset", TensorProto.DOUBLE, [1, 1], [offset])],
        )
        native = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        native.ir_version = 9
        artifact = folder / "model.onnx"
        onnx.save(native, artifact)
        implementation = "mlserver_onnx.OnnxModel"
        extra = {
            "providers": ["CPUExecutionProvider"],
            "session_options": {"intra_op_num_threads": 1, "inter_op_num_threads": 1},
        }
    return ModelSettings(
        name="prepared-a",
        implementation=implementation,
        parameters=ModelParameters(
            uri=str(artifact), version="1", preparation_thread=True, extra=extra
        ),
    )
