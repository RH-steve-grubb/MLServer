from collections.abc import AsyncIterator, Callable, Collection
from typing import TYPE_CHECKING, Any

from .codecs import (
    encode_response_output,
    encode_inference_response,
    decode_request_input,
    decode_inference_request,
    has_decoded,
    get_decoded,
    InputCodecLike,
    RequestCodecLike,
)
from .codecs.errors import CodecNotFound
from .logging import get_log_level
from .settings import ModelSettings
from .types import (
    InferenceRequest,
    InferenceResponse,
    RequestInput,
    RequestOutput,
    ResponseOutput,
    MetadataModelResponse,
    MetadataTensor,
)
from .types import (
    Parameters,
)

if TYPE_CHECKING:
    from .parallel.dispatcher import Dispatcher
    from .model_capacity import MemoryReservation


def _generate_metadata_index(
    metadata_tensors: list[MetadataTensor] | None,
) -> dict[str, MetadataTensor]:
    metadata_index: dict[str, MetadataTensor] = {}

    if not metadata_tensors:
        return metadata_index

    for metadata_tensor in metadata_tensors:
        metadata_index[metadata_tensor.name] = metadata_tensor

    return metadata_index


class MLModel:
    """
    Abstract inference runtime which exposes the main interface to interact
    with ML models.
    """

    # A replacement must revoke bound HTTP routes before old cleanup can suspend.
    _retire_routes: tuple[Callable[[], None], ...] = ()
    _pending_worker_swaps: Collection[object] = ()
    _dispatcher: "Dispatcher | None" = None
    _memory_reservation: "MemoryReservation | None" = None

    def __init__(self, settings: ModelSettings):
        self._settings = settings
        self._on_load_failed: Callable[[], None] = lambda: None
        self._inputs_index: dict[str, MetadataTensor] = {}

        self._inputs_index = _generate_metadata_index(self._settings.inputs)
        self._outputs_index = _generate_metadata_index(self._settings.outputs)

        self.ready = False
        self._preparing = False
        self._mlserver_log_level = get_log_level()
        self._configure_framework_logger()

    @property
    def _is_loaded(self) -> bool:
        # A runtime may set ready while its load coroutine is still running.
        return self.ready and not self._preparing

    @property
    def _is_serving(self) -> bool:
        """Whether this model currently has confirmed capacity for inference."""
        return self._is_loaded

    def _configure_framework_logger(self) -> None:
        """Configure framework-specific logging to match MLServer's log level.

        Override in runtime subclasses. Called automatically during ``__init__``
        after ``self._mlserver_log_level`` is set from the effective MLServer
        logger level.

        Most runtimes configure the framework directly in this hook using
        ``self._mlserver_log_level`` or ``get_log_level()``. When the framework
        only accepts log settings at object construction time, map the level to
        the required representation, store it on ``self``, and apply it in
        ``load()``.
        """
        pass

    async def load(self) -> bool:
        """
        Method responsible for loading the model from a model artefact.
        For a model using :doc:`parallel inference </user-guide/parallel-inference>`,
        MLServer calls this method on each worker in the model's pool.
        A return value of ``True`` means runtime loading succeeded. Public
        readiness of a parallel model also requires an eligible worker.

        **This method can be overriden to implement your custom load
        logic.**
        """
        return True

    async def predict(self, payload: InferenceRequest) -> InferenceResponse:
        """
        Method responsible for running inference on the model.


        **This method can be overriden to implement your custom inference
        logic.**

        For in-process inference, client cancellation reaches this coroutine.
        If native work can continue after cancellation, use
        `mlserver.inference_lifetime.finish_inference` around that work to
        retain the model until it finishes. Worker-backed execution stays
        owned until its response, confirmed non-delivery, or confirmed worker exit.
        """
        raise NotImplementedError("predict() method not implemented")

    async def predict_stream(
        self, payloads: AsyncIterator[InferenceRequest]
    ) -> AsyncIterator[InferenceResponse]:
        """
        By default, run :meth:`predict` on the first request and yield its
        response. For a model using parallel inference, the fallback sends that
        request to a worker.

        Override this method to implement custom streaming. To use that
        implementation, run the model in the main server process.

        Put awaited finalizers inside
        ``mlserver.inference_lifetime.inference_cleanup()``. This protects
        cleanup reached during normal iteration as well as cancellation, in
        the iterator's own task. Keep generation and yields outside that scope.
        Unmarked code awaited during iteration remains cancellable.
        """
        payload = await anext(payloads)
        yield await self.predict(payload)

    def _load_complete(self) -> None:
        """Internal notification after all registry load hooks have succeeded."""

    def _load_failed(self) -> None:
        """Internal notification that registry preparation was abandoned."""
        self._on_load_failed()

    async def unload(self) -> bool:
        """
        Method responsible for unloading the model, freeing any resources (e.g.
        CPU memory, GPU memory, etc.).
        For a model using :doc:`parallel inference </user-guide/parallel-inference>`,
        MLServer calls this method on each worker in the model's pool.
        A return value of ``True`` will mean the model is now unloaded.

        **This method can be overriden to implement your custom unload
        logic.**
        """
        return True

    @property
    def name(self) -> str:
        """
        Model name, from the model settings.
        """
        return self._settings.name

    @property
    def version(self) -> str | None:
        """
        Model version, from the model settings.
        """
        return self._settings.version

    @property
    def settings(self) -> ModelSettings:
        """
        Model settings.
        """
        return self._settings

    @property
    def inputs(self) -> list[MetadataTensor] | None:
        """
        Expected model inputs, from the model settings.

        Note that this property can also be modified at model's load time to
        inject any inputs metadata.
        """
        return self._settings.inputs

    @inputs.setter
    def inputs(self, value: list[MetadataTensor]):
        self._settings.inputs = value
        self._inputs_index = _generate_metadata_index(self._settings.inputs)

    @property
    def outputs(self) -> list[MetadataTensor] | None:
        """
        Expected model outputs, from the model settings.

        Note that this property can also be modified at model's load time to
        inject any outputs metadata.
        """
        return self._settings.outputs

    @outputs.setter
    def outputs(self, value: list[MetadataTensor]):
        self._settings.outputs = value
        self._outputs_index = _generate_metadata_index(self._settings.outputs)

    def decode(
        self,
        request_input: RequestInput,
        default_codec: InputCodecLike | None = None,
    ) -> Any:
        """
        Helper to decode a **request input** into its corresponding high-level
        Python object.
        This method will find the most appropiate :doc:`input codec
        </user-guide/content-type>` based on the model's metadata and the
        input's content type.
        Otherwise, it will fall back to the codec specified in the
        ``default_codec`` kwarg.
        """
        decode_request_input(request_input, self._inputs_index)

        if has_decoded(request_input):
            return get_decoded(request_input)

        if default_codec:
            return default_codec.decode_input(request_input)

        return request_input.data

    def decode_request(
        self,
        inference_request: InferenceRequest,
        default_codec: RequestCodecLike | None = None,
    ) -> Any:
        """
        Helper to decode an **inference request** into its corresponding
        high-level Python object.
        This method will find the most appropiate :doc:`request codec
        </user-guide/content-type>` based on the model's metadata and the
        requests's content type.
        Otherwise, it will fall back to the codec specified in the
        ``default_codec`` kwarg.
        """
        decode_inference_request(inference_request, self._settings, self._inputs_index)

        if has_decoded(inference_request):
            return get_decoded(inference_request)

        if default_codec:
            return default_codec.decode_request(inference_request)

        return inference_request

    def encode_response(
        self,
        payload: Any,
        default_codec: RequestCodecLike | None = None,
    ) -> InferenceResponse:
        """
        Helper to encode a high-level Python object into its corresponding
        **inference response**.
        This method will find the most appropiate :doc:`request codec
        </user-guide/content-type>` based on the payload's type.
        Otherwise, it will fall back to the codec specified in the
        ``default_codec`` kwarg.
        """
        inference_response = encode_inference_response(payload, self._settings)

        if inference_response:
            return inference_response

        if default_codec:
            return default_codec.encode_response(self.name, payload, self.version)

        payload_type = str(type(payload))
        raise CodecNotFound(payload_type=payload_type, is_input=False, is_request=True)

    def encode(
        self,
        payload: Any,
        request_output: RequestOutput,
        default_codec: InputCodecLike | None = None,
    ) -> ResponseOutput:
        """
        Helper to encode a high-level Python object into its corresponding
        **response output**.
        This method will find the most appropiate :doc:`input codec
        </user-guide/content-type>` based on the model's metadata, request
        output's content type or payload's type.
        Otherwise, it will fall back to the codec specified in the
        ``default_codec`` kwarg.
        """
        response_output = encode_response_output(
            payload, request_output, self._outputs_index
        )

        if response_output:
            return response_output

        if default_codec:
            return default_codec.encode_output(request_output.name, payload)

        raise CodecNotFound(name=request_output.name, is_input=False, is_request=False)

    async def metadata(self) -> MetadataModelResponse:
        model_metadata = MetadataModelResponse(
            name=self.name,
            platform=self._settings.platform,
            versions=self._settings.versions,
            inputs=self._settings.inputs,
            outputs=self._settings.outputs,
        )

        if self._settings.parameters:
            model_metadata.parameters = Parameters(
                content_type=self._settings.parameters.content_type
            )

        return model_metadata
