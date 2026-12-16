"""ONNX session ownership, metadata and external-tensor preparation checks."""

import gc
import weakref

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

import pytest

from mlserver.errors import ModelDraining
from mlserver.context import model_load_context
from mlserver.inference_lifetime import InferenceAdmission
from mlserver_onnx import OnnxModel
from mlserver.settings import ModelParameters, ModelSettings
from mlserver.types import InferenceRequest, RequestInput, RequestOutput

from tests_support import preparation as checks


@pytest.mark.parametrize("threaded", [False, True])
async def test_metadata_failure_keeps_existing_session(
    model, inference_request, monkeypatch, threaded
):
    old = weakref.ref(model._model)
    expected = await model.predict(inference_request.model_copy(deep=True))
    model.settings.parameters.preparation_thread = threaded
    allocated = []
    constructor = ort.InferenceSession

    def session(*args, **kwargs):
        result = constructor(*args, **kwargs)
        allocated.append(weakref.ref(result))
        return result

    def fail(uri):
        raise RuntimeError("metadata failed after native allocation")

    monkeypatch.setattr("mlserver_onnx.onnx._extract_metadata", fail)
    monkeypatch.setattr("mlserver_onnx.onnx.ort.InferenceSession", session)
    with pytest.raises(RuntimeError, match="metadata failed") as failure:
        await model.load()
    assert model._model is old()
    actual = await model.predict(inference_request.model_copy(deep=True))
    assert actual.model_dump() == expected.model_dump()
    gc.collect()
    assert failure.value is not None  # retain the diagnostic traceback
    assert allocated[0]() is None


async def test_prediction_progresses_during_preparation(
    model, model_settings, inference_request, monkeypatch
):
    await checks.check_prediction_progresses_while_candidate_prepares(
        model, model_settings, inference_request, monkeypatch
    )


@pytest.mark.parametrize("threaded", [False, True])
async def test_external_tensor_metadata_and_output(tmp_path, threaded):
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "weights"], ["y"])],
        "external",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        [numpy_helper.from_array(np.eye(2, dtype=np.float32) * 3, "weights")],
    )
    proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    proto.ir_version = 9
    path = tmp_path / "model.onnx"
    onnx.save_model(
        proto,
        path,
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="weights.bin",
        size_threshold=0,
    )
    assert (tmp_path / "weights.bin").is_file()
    model = OnnxModel(
        ModelSettings(
            name="external",
            implementation=OnnxModel,
            parameters=ModelParameters(
                uri=str(path),
                preparation_thread=threaded,
                extra={
                    "providers": ["CPUExecutionProvider"],
                },
            ),
        )
    )
    try:
        assert await model.load()
        assert [tensor.name for tensor in model.inputs] == ["x"]
        assert [tensor.name for tensor in model.outputs] == ["y"]
        result = await model.predict(
            InferenceRequest(
                inputs=[
                    RequestInput(name="x", shape=[1, 2], datatype="FP32", data=[2, 5])
                ],
                outputs=[RequestOutput(name="y")],
            )
        )
        assert result.outputs[0].data.root == [6, 15]
    finally:
        await model.unload()


async def test_close_after_native_return_discards_result_without_changing_model(
    model, inference_request, monkeypatch
):
    admission = InferenceAdmission()
    old = weakref.ref(model._model)
    expected = await model.predict(inference_request.model_copy(deep=True))
    prepared = []
    model.settings.parameters.preparation_thread = True

    async def prepare(operation, discard):
        result = operation()
        prepared.append(result)
        admission.close_loading()
        return result

    monkeypatch.setattr("mlserver.preparation.prepare_in_thread", prepare)
    with model_load_context(admission.load_guard(model.name)):
        with pytest.raises(ModelDraining):
            await model.load()
    assert prepared[0].session is None and not prepared[0].metadata
    assert model._model is old()
    actual = await model.predict(inference_request.model_copy(deep=True))
    assert actual.model_dump() == expected.model_dump()
