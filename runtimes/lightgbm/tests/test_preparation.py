"""Preparation contracts exercised against this runtime's native fixtures."""

import pytest


from tests_support import preparation as checks


@pytest.mark.parametrize("threaded", [False, True])
async def test_prepare_predict_and_release(
    model, model_settings, inference_request, threaded
):
    await checks.check_prepare_predict_and_release(
        model, model_settings, inference_request, threaded
    )


@pytest.mark.parametrize("threaded", [False, True])
async def test_failure_after_native_allocation_preserves_old_model(
    model, inference_request, monkeypatch, threaded
):
    await checks.check_failure_after_native_allocation_preserves_old_model(
        model, inference_request, monkeypatch, threaded
    )


async def test_prediction_progresses_while_candidate_prepares(
    model, model_settings, inference_request, monkeypatch
):
    await checks.check_prediction_progresses_while_candidate_prepares(
        model, model_settings, inference_request, monkeypatch
    )


@pytest.mark.parametrize("threaded", [False, True])
async def test_obsolete_complete_result_is_released(
    model, inference_request, monkeypatch, threaded
):
    await checks.check_obsolete_complete_result_is_released(
        model, inference_request, monkeypatch, threaded
    )
