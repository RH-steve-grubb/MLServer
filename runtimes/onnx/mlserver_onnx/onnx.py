"""ONNX serving with optional CUDA execution policies.

Blocking synchronization is shared by sessions on a process/device context:
https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/group__CUDART__DRIVER.html
"""

import logging
from dataclasses import dataclass
from functools import partial
from typing import Any

import onnx
import numpy as np
import onnxruntime as ort

from mlserver.codecs import CodecError, NumpyCodec
from mlserver.errors import InferenceError, ModelLoadError
from mlserver.logging import logger
from mlserver.model import MLModel
from mlserver.types import (
    InferenceRequest,
    InferenceResponse,
    ResponseOutput,
    RequestOutput,
    MetadataTensor,
)
from mlserver.settings import ModelSettings
from mlserver.utils import get_model_uri
from .cuda import CudaGraphSession
from .cuda_sync import configure_blocking_sync, read_device_flags
from .settings import OnnxSettings, get_onnx_settings
from mlserver.preparation import prepare_model
from .utils import (
    PREDICT_OUTPUT,
    VALID_OUTPUTS,
    WELLKNOWN_MODEL_FILENAMES,
    _ORT_LOG_SEVERITY,
    _apply_session_config_entries,
    _build_run_options,
    _build_session_options,
    _cuda_device_id,
    _cuda_graph_enabled,
    _extract_metadata,
    _get_provider_options,
    _get_providers,
)


@dataclass
class _PreparedModel:
    session: Any
    run_options: Any
    wait_policy: dict[str, Any] | None
    input_names: list[str]
    output_names: list[str]
    metadata: dict[str, list[MetadataTensor]]

    def discard(self) -> None:
        """Drop native ownership even if a completed Future retains this result."""
        self.session = None
        self.run_options = None
        self.wait_policy = None
        self.metadata.clear()


class OnnxModel(MLModel):
    """
    MLModel implementation to load and serve ONNX models via ONNX Runtime.

    Supports single and multiple inputs; request tensors are mapped to model
    inputs by name.
    """

    _model: ort.InferenceSession | CudaGraphSession | None
    _onnx_settings: OnnxSettings | None = None

    def __init__(self, settings: ModelSettings):
        super().__init__(settings)
        self._onnx_settings = get_onnx_settings(self.settings)
        self._cuda_wait_policy: dict[str, Any] | None = None

    def _configure_framework_logger(self) -> None:
        """Store ORT log severity for session creation in load().

        Per-session configuration is preferred over
        ``ort.set_default_logger_severity()``, which modifies
        process-wide state for all ORT sessions.
        """
        level = self._mlserver_log_level
        self._ort_log_severity = _ORT_LOG_SEVERITY.get(level, 1)
        logger.debug(
            "Configured %s framework logger to %s",
            "onnx",
            logging.getLevelName(level),
        )

    async def load(self) -> bool:
        """
        Load the ONNX model and initialize runtime metadata.

        Returns:
            True when the model is loaded and ready.

        Raises:
            ModelLoadError: If the model cannot be loaded or has no inputs.
        """
        if self._onnx_settings is None:
            raise ModelLoadError("ONNX settings not initialized")
        model_uri = await get_model_uri(
            self._settings, wellknown_filenames=WELLKNOWN_MODEL_FILENAMES
        )
        result = await prepare_model(
            partial(self._prepare, model_uri),
            self.settings,
            _PreparedModel.discard,
        )
        # No await between receiving a complete result and assigning candidate
        # fields. Registry/W0 owns publication and discards abandoned candidates.
        self._model = result.session
        self._run_options = result.run_options
        self._cuda_wait_policy = result.wait_policy
        self._input_names = result.input_names
        self._output_names = result.output_names
        self.inputs = result.metadata["inputs"]
        self.outputs = result.metadata["outputs"]
        return True

    def _prepare(self, model_uri: str) -> _PreparedModel:
        assert self._onnx_settings is not None

        logger.debug(
            "ONNX settings for model '%s': source=%s, uri=%s, extra=%s, resolved=%s",
            self.name,
            getattr(self.settings, "_source", None),
            model_uri,
            getattr(self.settings.parameters, "extra", None),
            self._onnx_settings.model_dump(exclude_none=True),
        )

        providers = _get_providers(self._onnx_settings)
        provider_options = _get_provider_options(self._onnx_settings, providers)
        session_options = _build_session_options(
            self._onnx_settings, log_severity=self._ort_log_severity
        )
        session_options = _apply_session_config_entries(
            session_options, self._onnx_settings
        )
        cuda_entries = [
            options
            for provider, options in zip(providers, provider_options or [])
            if provider == "CUDAExecutionProvider"
        ]
        # ORT uses only the first entry for a repeated execution provider.
        first_cuda = cuda_entries[0] if cuda_entries else {}
        requested_graph = {
            _cuda_graph_enabled(entry["enable_cuda_graph"])
            for entry in cuda_entries
            if "enable_cuda_graph" in entry
        }
        require_graph = self._onnx_settings.cuda_graph
        if "cuda_graph" in self._onnx_settings.model_fields_set:
            requested_graph.add(require_graph)
        if len(requested_graph) > 1:
            raise ModelLoadError(
                "Invalid or conflicting CUDA enable_cuda_graph selections"
            )
        cuda_device_id = _cuda_device_id(first_cuda.get("device_id", 0))
        for entry in cuda_entries[1:]:
            if (
                "device_id" in entry
                and _cuda_device_id(entry["device_id"]) != cuda_device_id
            ):
                raise ModelLoadError("Conflicting CUDA device_id selections")
        if require_graph or self._onnx_settings.cuda_blocking_sync:
            if providers[0] != "CUDAExecutionProvider":
                raise ModelLoadError(
                    "CUDA graph replay and blocking synchronization require "
                    "CUDAExecutionProvider first"
                )
            if True in requested_graph and self._onnx_settings.run_options:
                raise ModelLoadError(
                    "cuda_graph does not support configured RunOptions"
                )
        if require_graph:
            # Provider dictionaries may belong to model settings. Copy before
            # applying CUDA policies so loading does not rewrite model settings.
            provider_options = [
                dict(options)
                for options in (
                    provider_options
                    if provider_options is not None
                    else [{} for _ in providers]
                )
            ]
            provider_options[0]["enable_cuda_graph"] = "1"
        run_options = _build_run_options(self._onnx_settings)
        logger.debug(
            "ONNX runtime options for model '%s': providers=%s, provider_options=%s, "
            "session_options=%s, run_options=%s",
            self.name,
            providers,
            provider_options,
            session_options,
            run_options,
        )

        wait_policy = None
        try:
            model = onnx.load(model_uri, load_external_data=True)
            model_bytes = model.SerializeToString()
            wait = (
                configure_blocking_sync(cuda_device_id)
                if self._onnx_settings.cuda_blocking_sync
                else None
            )
            session = ort.InferenceSession(
                model_bytes,
                sess_options=session_options,
                providers=providers,
                provider_options=provider_options,
            )
            active_providers = session.get_providers()
            active_cuda = session.get_provider_options().get(
                "CUDAExecutionProvider", {}
            )
            # With CPU fallback, ORT has no effective CUDA options to report.
            graph = _cuda_graph_enabled(
                active_cuda.get(
                    "enable_cuda_graph",
                    first_cuda.get("enable_cuda_graph", require_graph),
                )
            )
            if requested_graph and graph not in requested_graph:
                raise ModelLoadError(
                    "Invalid or conflicting CUDA enable_cuda_graph selections"
                )
            if wait is not None:
                if (
                    not active_providers
                    or active_providers[0] != "CUDAExecutionProvider"
                ):
                    raise ModelLoadError(
                        "CUDA blocking synchronization requires an active CUDA provider"
                    )
                if str(active_cuda.get("device_id")) != str(cuda_device_id):
                    raise ModelLoadError("CUDA session uses a different device")
                wait_policy = {
                    **wait,
                    "after_session_flags": read_device_flags(
                        wait["library"], cuda_device_id
                    ),
                }
                logger.debug(
                    "CUDA wait policy for model '%s': %s",
                    self.name,
                    wait_policy,
                )
            # A provider-only graph request can still resolve to a CPU session.
            replay = require_graph or (
                graph and "CUDAExecutionProvider" in active_providers
            )
            if replay and self._onnx_settings.run_options:
                raise ModelLoadError(
                    "cuda_graph does not support configured RunOptions"
                )
            prepared_session = (
                CudaGraphSession(session, cuda_device_id) if replay else session
            )
        except Exception as exc:
            # Tracebacks may be retained by lifecycle diagnostics. Do not keep
            # a partial session alive through these local variables.
            session = None
            model = None
            model_bytes = None
            raise ModelLoadError(
                f"Failed to load ONNX model from '{model_uri}': {exc}"
            ) from exc

        logger.info(
            "ONNX model '%s' loaded with execution providers: %s",
            self.name,
            active_providers,
        )
        missing = [p for p in providers if p not in active_providers]
        if missing:
            logger.warning(
                "ONNX model '%s': requested providers %s but %s not available "
                "(failed to initialize or not installed)",
                self.name,
                providers,
                missing,
            )

        try:
            inputs = prepared_session.get_inputs()
            if not inputs:
                raise ModelLoadError("ONNX model has no inputs")

            input_names = [input_info.name for input_info in inputs]
            output_names = [output.name for output in prepared_session.get_outputs()]

            metadata = _extract_metadata(model_uri)
            return _PreparedModel(
                prepared_session,
                None if replay else run_options,
                wait_policy,
                input_names,
                output_names,
                metadata,
            )
        finally:
            prepared_session = None
            session = None
            model = None
            model_bytes = None

    def _check_request(self, payload: InferenceRequest) -> InferenceRequest:
        """
        Validate requested outputs and apply defaults.

        Args:
            payload: The inference request.

        Returns:
            The request with default output set if none was provided.

        Raises:
            InferenceError: If an unsupported output name is requested.
        """
        if not payload.outputs:
            payload.outputs = [RequestOutput(name=PREDICT_OUTPUT)]
        else:
            for request_output in payload.outputs:
                if (
                    request_output.name not in VALID_OUTPUTS
                    and request_output.name not in self._output_names
                ):
                    raise InferenceError(
                        f"OnnxModel only supports '{PREDICT_OUTPUT}' or "
                        f"model outputs ({request_output.name} was received)"
                    )

        return payload

    def _prepare_inputs(self, payload: InferenceRequest) -> dict[str, np.ndarray]:
        """
        Decode request inputs and map them to ONNX model input names.

        Args:
            payload: The inference request.

        Returns:
            Dict mapping ONNX input names to numpy arrays.

        Raises:
            InferenceError: If inputs do not match model expectations.
            CodecError: If input decoding fails.
        """
        request_inputs_by_name = {inp.name: inp for inp in payload.inputs}
        missing = [n for n in self._input_names if n not in request_inputs_by_name]
        if missing:
            raise InferenceError(
                f"Model expects input(s) named {self._input_names} but received "
                f"{list(request_inputs_by_name)}. Missing: {missing}"
            )

        input_dict = {}
        for model_input_name in self._input_names:
            request_input = request_inputs_by_name[model_input_name]
            try:
                decoded = self.decode(request_input, default_codec=NumpyCodec)
                input_dict[model_input_name] = decoded
            except Exception as exc:
                raise CodecError(
                    f"Failed to decode input '{request_input.name}': {exc}"
                ) from exc

        return input_dict

    def _get_model_outputs(self, payload: InferenceRequest) -> list[ResponseOutput]:
        """
        Run ONNX inference and return encoded response outputs.

        Args:
            payload: The inference request.

        Returns:
            List of response outputs.

        Raises:
            InferenceError: If the model has no outputs or inference fails.
        """
        # The session is absent until load publishes it and None after unload.
        # Check before validating named outputs against the session metadata.
        if not hasattr(self, "_model") or self._model is None:
            raise InferenceError("ONNX model is not loaded")
        payload = self._check_request(payload)
        if not self._output_names:
            raise InferenceError("ONNX model has no outputs")

        input_dict = self._prepare_inputs(payload)
        requested_output_names: list[str] = []
        output_name_map = {}

        for request_output in payload.outputs:  # type: ignore
            if request_output.name == PREDICT_OUTPUT:
                output_name = self._output_names[0]
            else:
                output_name = request_output.name

            output_name_map[request_output.name] = output_name
            if output_name not in requested_output_names:
                requested_output_names.append(output_name)

        try:
            predictions = self._model.run(
                requested_output_names,
                input_dict,
                run_options=self._run_options,
            )
        except Exception as exc:
            raise InferenceError(f"ONNX inference failed: {exc}") from exc

        predictions_by_name = dict(zip(requested_output_names, predictions))
        outputs = []
        for request_output in payload.outputs:  # type: ignore
            y = predictions_by_name[output_name_map[request_output.name]]
            output = self.encode(y, request_output, default_codec=NumpyCodec)
            outputs.append(output)

        return outputs

    async def predict(self, payload: InferenceRequest) -> InferenceResponse:
        """
        Run inference and return the response.

        Args:
            payload: The inference request.

        Returns:
            The inference response with model outputs.
        """
        outputs = self._get_model_outputs(payload)

        return InferenceResponse(
            model_name=self.name,
            model_version=self.version,
            outputs=outputs,
        )

    async def unload(self) -> bool:
        """Release the loaded model and clear runtime state."""
        # The graph session is the sole owner of its binding and device buffers;
        # dropping it releases them together with the underlying ORT session.
        self._model = None
        # Only drop our receipt. Resetting context flags could change the wait
        # policy of other models still using the same process/device context.
        self._cuda_wait_policy = None
        self._onnx_settings = None
        self._input_names = []
        self._output_names = []
        self._run_options = None
        self.inputs = []
        self.outputs = []
        self.ready = False
        return True
