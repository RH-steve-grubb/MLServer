"""Preparation assertions shared by independently run runtime suites."""

import asyncio
import gc
from threading import Event
from typing import Any
import weakref

import pytest

from mlserver.context import model_load_context
from mlserver.errors import ModelDraining
from mlserver.inference_lifetime import InferenceAdmission
from mlserver.settings import ModelSettings
from mlserver.types import InferenceRequest


async def check_prepare_predict_and_release(
    model: Any,
    model_settings: ModelSettings,
    inference_request: InferenceRequest,
    threaded: bool,
) -> None:
    """Preserve predictions and release a ready candidate, including on failure."""
    expected = await model.predict(inference_request.model_copy(deep=True))
    settings = model_settings.model_copy(deep=True)
    assert settings.parameters is not None
    settings.parameters.preparation_thread = threaded
    candidate = type(model)(settings)
    try:
        candidate.ready = await candidate.load()
        assert candidate.ready
        actual = await candidate.predict(inference_request.model_copy(deep=True))
        assert actual.model_dump() == expected.model_dump()
        native = weakref.ref(candidate._model)
    finally:
        await candidate.unload()
    gc.collect()
    assert native() is None
    assert not candidate.ready
    assert await candidate.unload()


async def check_failure_after_native_allocation_preserves_old_model(
    model: Any,
    inference_request: InferenceRequest,
    monkeypatch: pytest.MonkeyPatch,
    threaded: bool,
) -> None:
    """Discard a failed classical result while keeping the loaded model ready."""
    expected = await model.predict(inference_request.model_copy(deep=True))
    old = weakref.ref(model._model)
    model.settings.parameters.preparation_thread = threaded
    prepare = model._prepare
    allocated = []

    def fail(uri):
        partial = prepare(uri)
        allocated.append(weakref.ref(partial.value))
        raise RuntimeError("failure after native allocation")

    monkeypatch.setattr(model, "_prepare", fail)
    with pytest.raises(RuntimeError, match="after native allocation") as error:
        await model.load()
    gc.collect()
    assert error.value is not None  # retain the diagnostic, including traceback
    assert allocated[0]() is None
    assert model._model is old()
    assert model.ready
    actual = await model.predict(inference_request.model_copy(deep=True))
    assert actual.model_dump() == expected.model_dump()


async def check_prediction_progresses_while_candidate_prepares(
    model: Any,
    model_settings: ModelSettings,
    inference_request: InferenceRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep inference responsive while a candidate's preparation result is held."""
    expected = await model.predict(inference_request.model_copy(deep=True))
    settings = model_settings.model_copy(deep=True)
    assert settings.parameters is not None
    settings.parameters.preparation_thread = True
    candidate = type(model)(settings)
    prepare = candidate._prepare
    entered, release = Event(), Event()

    def blocked(uri):
        result = prepare(uri)
        entered.set()
        assert release.wait(5)
        return result

    monkeypatch.setattr(candidate, "_prepare", blocked)
    load = asyncio.create_task(candidate.load())
    try:
        async with asyncio.timeout(5):
            while not entered.is_set():
                if load.done():
                    await load
                    pytest.fail("Candidate load finished before preparation was held")
                await asyncio.sleep(0.001)
            assert not hasattr(candidate, "_model")
            for _ in range(3):
                actual = await model.predict(inference_request.model_copy(deep=True))
                assert actual.model_dump() == expected.model_dump()
            assert not load.done()
    finally:
        release.set()
        try:
            await asyncio.wait_for(load, 5)
        finally:
            await candidate.unload()


async def check_obsolete_complete_result_is_released(
    model: Any,
    inference_request: InferenceRequest,
    monkeypatch: pytest.MonkeyPatch,
    threaded: bool,
) -> None:
    """Discard an obsolete classical result without replacing the ready model."""
    expected = await model.predict(inference_request.model_copy(deep=True))
    admission = InferenceAdmission()
    old = weakref.ref(model._model)
    model.settings.parameters.preparation_thread = threaded
    prepare = model._prepare
    allocated = []

    def obsolete(uri):
        result = prepare(uri)
        allocated.append(weakref.ref(result.value))
        admission.close_loading()
        return result

    monkeypatch.setattr(model, "_prepare", obsolete)
    with model_load_context(admission.load_guard(model.name)):
        with pytest.raises(ModelDraining):
            await model.load()
    gc.collect()
    assert allocated[0]() is None
    assert model._model is old()
    assert model.ready
    actual = await model.predict(inference_request.model_copy(deep=True))
    assert actual.model_dump() == expected.model_dump()
