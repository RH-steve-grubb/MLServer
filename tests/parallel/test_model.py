import asyncio

import pytest

from collections.abc import AsyncGenerator

from mlserver.errors import MLServerError, ModelDraining
from mlserver.handlers import DataPlane
from mlserver.handlers.custom import get_custom_handlers
from mlserver.types import InferenceRequest, MetadataModelResponse
from mlserver.model import MLModel
from mlserver.settings import ModelSettings
from mlserver.parallel.pool import InferencePool
from mlserver.registry import MultiModelRegistry

from ..fixtures import ErrorModel


@pytest.fixture
async def sum_model(
    inference_pool: InferencePool, sum_model: MLModel
) -> AsyncGenerator[MLModel, None]:
    parallel_model = await inference_pool.load_model(sum_model)

    yield parallel_model

    await inference_pool.unload_model(sum_model)


async def test_predict(
    sum_model: MLModel,
    sum_model_settings: ModelSettings,
    inference_request: InferenceRequest,
):
    inference_response = await sum_model.predict(inference_request)

    assert inference_response.id == inference_request.id
    assert inference_response.model_name == sum_model_settings.name
    assert len(inference_response.outputs) == 1


async def test_predict_error(
    error_model: MLModel,
    inference_request: InferenceRequest,
):
    with pytest.raises(MLServerError) as excinfo:
        await error_model.predict(inference_request)

    expected_msg = f"mlserver.errors.MLServerError: {ErrorModel.error_message}"
    assert str(excinfo.value) == expected_msg


async def test_metadata(
    sum_model: MLModel,
    sum_model_settings: ModelSettings,
):
    metadata = await sum_model.metadata()

    assert isinstance(metadata, MetadataModelResponse)
    assert metadata.name == sum_model_settings.name


async def test_metadata_cached(
    sum_model: MLModel, sum_model_settings: ModelSettings, mocker
):
    expected_metadata = MetadataModelResponse(name="foo", platform="bar")

    async def _send(*args, **kwargs) -> MetadataModelResponse:
        return expected_metadata

    send_stub = mocker.stub("_send")
    send_stub.side_effect = _send
    sum_model._send = send_stub  # type: ignore[attr-defined]

    metadata_1 = await sum_model.metadata()
    metadata_2 = await sum_model.metadata()

    assert metadata_1 == expected_metadata
    assert metadata_2 == expected_metadata
    send_stub.assert_called_once()


@pytest.mark.usefixtures("prometheus_registry")
@pytest.mark.parametrize("transport", ["queue", "zmq"])
async def test_metadata_during_worker_swap(settings, sum_model_settings, transport):
    # Stop old cleanup after frontend publication, while the worker still
    # serves the first platform. Neither lookup may dispatch metadata in
    # this interval. Otherwise even a late reply can fill the new cache.
    settings.parallel_workers = 1
    settings.parallel_inference_transport = transport
    pool = InferencePool(settings)
    entered, release = asyncio.Event(), asyncio.Event()

    async def pause_before_swap(model):
        if model.settings.platform == "first":
            entered.set()
            await release.wait()
        return model

    registry = MultiModelRegistry(
        on_model_load=[pool.load_model],
        on_model_unload=[pause_before_swap, pool.unload_model],
    )
    plane = DataPlane(settings, registry, inference_metrics=False)
    first = sum_model_settings.model_copy(update={"platform": "first"})
    second = first.model_copy(update={"platform": "second"})
    reload_task = None
    try:
        await pool.start()
        await registry.load(first)
        reload_task = asyncio.create_task(registry.load(second))
        await asyncio.wait_for(entered.wait(), 10)
        assert not await plane.model_ready(first.name)
        for version in (None, first.version):
            with pytest.raises(ModelDraining):
                await plane.model_metadata(first.name, version)
        release.set()
        await reload_task
        assert await plane.model_ready(first.name)
        assert (await plane.model_metadata(first.name)).platform == "second"
    finally:
        release.set()
        if reload_task:
            await asyncio.gather(reload_task, return_exceptions=True)
        await pool.close()


async def test_custom_handlers(sum_model: MLModel):
    handlers = get_custom_handlers(sum_model)
    assert len(handlers) == 2

    response = await sum_model.my_payload([1, 2, 3])  # type: ignore[attr-defined]
    assert response == 6
