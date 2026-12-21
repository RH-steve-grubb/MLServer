import asyncio
from contextlib import (
    AbstractContextManager,
    aclosing,
    asynccontextmanager,
    contextmanager,
    nullcontext,
)
from dataclasses import dataclass
from time import perf_counter
from typing import cast
import numpy as np
from prometheus_client import (
    Counter,
    Summary,
)
from collections.abc import AsyncGenerator, AsyncIterator, Iterator

from ..model import MLModel
from ..inference_capacity import InputReservation
from ..inference_lifetime import (
    _StreamLifetime,
    inference_cleanup,
    own_inference_task,
)
from ..context import model_context
from ..errors import ModelDraining
from ..settings import Settings
from ..registry import MultiModelRegistry
from ..types import (
    MetadataModelResponse,
    MetadataServerResponse,
    InferenceRequest,
    InferenceResponse,
    RuntimeSecurityResponse,
    RuntimeSecurityMode,
)
from ..middleware import InferenceMiddlewares
from ..cloudevents import CloudEventsMiddleware
from ..utils import generate_uuid


@dataclass
class _InferenceMetrics:
    enabled: bool = True
    excluded_duration: float = 0.0
    inference_succeeded: bool = False


class DataPlane:
    """
    Internal implementation of handlers, used by both the gRPC and REST
    servers.

    It also tracks startup completion. Until `startup_complete()` is called,
    the readiness check reports not ready.
    """

    def __init__(
        self,
        settings: Settings,
        model_registry: MultiModelRegistry,
        *,
        inference_metrics: bool = True,
        track_inference: bool = True,
    ):
        self._settings = settings
        self._model_registry = model_registry
        self._inference_metrics_enabled = inference_metrics
        self._track_inference = track_inference
        self._startup_complete = False
        self._inference_middleware = InferenceMiddlewares(
            CloudEventsMiddleware(settings)
        )

        # TODO: Update to standardised set of labels
        self._ModelInferRequestSuccess = Counter(
            "model_infer_request_success",
            "Model infer request success count",
            ["model", "version"],
        )
        self._ModelInferRequestFailure = Counter(
            "model_infer_request_failure",
            "Model infer request failure count",
            ["model", "version"],
        )
        self._ModelInferRequestDuration = Summary(
            "model_infer_request_duration",
            "Model infer request duration",
            ["model", "version"],
        )

    def reserve_input(self) -> AbstractContextManager[InputReservation | None]:
        capacity = self._model_registry._admission.capacity
        return capacity.input() if capacity is not None else nullcontext()

    @property
    def is_startup_complete(self) -> bool:
        """
        Whether the initial server startup has completed.

        The readiness check reports not ready until startup is marked complete,
        regardless of the readiness settings. This prevents traffic from being
        routed to the server before the initial startup phase actions have
        completed.
        """
        return self._startup_complete

    def startup_complete(self) -> None:
        """
        Mark that the initial server startup has completed.

        This should only be called by the server's main startup process after all
        initial models have been loaded. From then on, the readiness check
        follows `strict_readiness` and `empty_registry_readiness`.
        """
        self._startup_complete = True

    async def live(self) -> bool:
        return True

    async def ready(self) -> bool:
        """
        Server readiness.

        Never ready before startup completes. After that,
        `empty_registry_readiness` decides what an empty registry means, and
        `strict_readiness` decides whether the state of the loaded models is
        taken into account.
        """
        # Return false if startup has not completed
        if not self._startup_complete or self._model_registry._admission.closed:
            return False

        # Fetch models from the registry
        models = list(await self._model_registry.get_models())
        if self._model_registry._admission.closed:
            return False

        # Apply empty readiness mode based on setting
        if not models:
            return self._settings.empty_registry_readiness

        # Apply strict or lenient readiness mode based on setting
        if self._settings.strict_readiness:
            # Strict mode (V2 protocol compliant): ALL models must be ready
            return all(self._model_is_available(model) for model in models)
        else:
            # Lenient mode: model state is ignored so that a model that is still
            # loading doesn't block traffic to any other loaded models or new
            # model lifecycle requests.
            return True

    async def model_ready(self, name: str, version: str | None = None) -> bool:
        model = await self._model_registry.get_model(name, version)
        return self._model_is_available(model)

    def _model_is_available(self, model: MLModel) -> bool:
        return model._is_serving and not self._model_registry._admission.is_draining(
            model
        )

    async def metadata(self) -> MetadataServerResponse:
        # Built-in extensions that are always available
        builtin_extensions = ["model_repository", "runtime_security"]
        if self._settings.rest_binary_tensor:
            # KServe v2 Binary Tensor Data Extension
            builtin_extensions.append("binary_tensor_data")
        # Combine with user-configured extensions
        all_extensions = builtin_extensions + self._settings.extensions
        return MetadataServerResponse(
            name=self._settings.server_name,
            version=self._settings.server_version,
            extensions=all_extensions,
        )

    @staticmethod
    async def runtimes() -> RuntimeSecurityResponse:
        from ..settings import (
            _load_image_baked_allowed_model_implementations,
            _get_trusted_runtimes_artifact_path,
        )

        allowed = _load_image_baked_allowed_model_implementations(
            _get_trusted_runtimes_artifact_path()
        )

        if allowed is not None:
            # Production mode: file exists
            return RuntimeSecurityResponse(
                mode=RuntimeSecurityMode.PRODUCTION,
                allowed_model_implementations=sorted(allowed),
            )
        else:
            # Development mode: no file
            return RuntimeSecurityResponse(
                mode=RuntimeSecurityMode.DEVELOPMENT,
                allowed_model_implementations=None,
            )

    async def model_metadata(
        self, name: str, version: str | None = None
    ) -> MetadataModelResponse:
        model = await self._model_registry.get_model(name, version)
        # The new wrapper is visible before workers switch generations.
        # Block dispatch here so even a reply arriving after confirmation
        # cannot cache the previous worker schema on the new wrapper.
        if model._pending_worker_swaps:
            raise ModelDraining(model.name, model.version)
        # TODO: Make await optional for sync methods
        with model_context(model.settings):
            return await model.metadata()

    async def infer(
        self,
        payload: InferenceRequest,
        name: str,
        version: str | None = None,
    ) -> InferenceResponse:
        async with self._infer_contextmanager(name, version) as model:
            return await self._predict(payload, model)

    async def _predict(
        self, payload: InferenceRequest, model: MLModel
    ) -> InferenceResponse:
        payload = self._prepare_payload(payload, model)
        prediction = await model.predict(payload)
        prediction.id = payload.id
        self._inference_middleware.response_middleware(prediction, model.settings)
        return prediction

    async def infer_stream(
        self,
        payloads: AsyncIterator[InferenceRequest],
        name: str,
        version: str | None = None,
    ) -> AsyncGenerator[InferenceResponse, None]:

        async with self._infer_contextmanager(name, version) as model:
            async with aclosing(self._predict_stream(payloads, model)) as stream:
                async for prediction in stream:
                    yield prediction

    async def _predict_stream(
        self, payloads: AsyncIterator[InferenceRequest], model: MLModel
    ) -> AsyncGenerator[InferenceResponse, None]:
        try:
            payload = await anext(payloads)
        except StopAsyncIteration:
            return

        payloads_decorated = self._prepare_payloads_generator(payload, payloads, model)
        pull = asyncio.Event()
        ended = object()
        replies: asyncio.Queue[object] = asyncio.Queue()
        lifetime = _StreamLifetime()

        async def drive_stream() -> None:
            # A generator can hold a task-local timeout or cancellation scope
            # across yields. Advance and close it in the same task.
            stream = aiter(model.predict_stream(payloads_decorated))
            with lifetime.activate():
                try:
                    while True:
                        await pull.wait()
                        pull.clear()
                        try:
                            prediction = await anext(stream)
                        except StopAsyncIteration:
                            return
                        replies.put_nowait(prediction)
                finally:
                    with inference_cleanup():
                        try:
                            close = getattr(stream, "aclose", None)
                            if close is not None:
                                await close()
                        finally:
                            await payloads_decorated.aclose()

        driver = asyncio.create_task(drive_stream())
        own_inference_task(driver)
        # Wake the consumer on every terminal outcome, after any published chunk.
        driver.add_done_callback(lambda _: replies.put_nowait(ended))
        try:
            while not driver.done():
                pull.set()
                item = await replies.get()
                if item is not ended:
                    prediction = cast(InferenceResponse, item)
                    prediction.id = payload.id  # Ensure ID matches
                    self._inference_middleware.response_middleware(
                        prediction, model.settings
                    )
                    yield prediction
            await driver
        finally:
            if not driver.done():
                # Interrupt response production, but let explicit iterator
                # cleanup finish under the driver's existing inference owner.
                lifetime.cancel(driver)
                try:
                    await asyncio.shield(driver)
                except asyncio.CancelledError:
                    if not driver.cancelled():
                        raise

    @staticmethod
    def _has_array_inputs(payload: InferenceRequest) -> bool:
        """Whether any input carries an ndarray payload.

        Binary REST requests (like gRPC raw input buffers) hand compact
        NumPy views to the model path.  List-based adaptive batching
        cannot merge them, so they are restored to the public list
        representation before batching.
        """
        return any(
            isinstance(getattr(tensor.data, "root", tensor.data), np.ndarray)
            for tensor in payload.inputs
        )

    def _prepare_payload(
        self, payload: InferenceRequest, model: MLModel
    ) -> InferenceRequest:
        if (model.settings.max_batch_size or model.settings.max_batch_time) and (
            self._settings.grpc_raw_input_buffers or self._has_array_inputs(payload)
        ):
            from ..grpc.buffers import restore_list_inputs

            # Batching merges the public list representation. Keep compact
            # NumPy buffers on the measured unbatched path (gRPC raw input
            # buffers and REST binary tensors alike), while preserving the
            # existing batching contract without changing the batcher.
            restore_list_inputs(payload)
        if payload.id is None:
            payload.id = generate_uuid()

        self._inference_middleware.request_middleware(payload, model.settings)
        return payload

    async def _prepare_payloads_generator(
        self,
        first_payload: InferenceRequest,
        subsequent_payloads: AsyncIterator[InferenceRequest],
        model: MLModel,
    ) -> AsyncGenerator[InferenceRequest, None]:
        # yield the first payload after preparing it
        first_payload = self._prepare_payload(first_payload, model)
        yield first_payload

        # Yield the rest of the payloads after preparing them
        # and set the ID to match the first payload. Note that
        # we don't make any assumptions about how many inputs and
        # outputs there are. Thus, everything gets the same ID, cause
        # otherwise we could have one to many, many to one, or many to
        # many id mappings.
        async for payload in subsequent_payloads:
            payload.id = first_payload.id
            payload = self._prepare_payload(payload, model)
            yield payload

    @contextmanager
    def _infer_metrics(
        self, name: str, version: str | None
    ) -> Iterator[_InferenceMetrics]:
        # Raw REST learns whether the body is valid from the worker's reply.
        # Defer recording until that is known; schema errors never entered the
        # standard DataPlane and must not become inference failures here.
        observation = _InferenceMetrics(enabled=self._inference_metrics_enabled)
        started = perf_counter()
        try:
            yield observation
        except BaseException as error:
            # Match count_exceptions(): caller cancellation is not an inference
            # failure, but a completed timing observation still belongs to it.
            if observation.enabled:
                if observation.inference_succeeded:
                    self._ModelInferRequestSuccess.labels(
                        model=name, version=version
                    ).inc()
                elif isinstance(error, Exception):
                    self._ModelInferRequestFailure.labels(
                        model=name, version=version
                    ).inc()
            raise
        else:
            if observation.enabled:
                self._ModelInferRequestSuccess.labels(model=name, version=version).inc()
        finally:
            if observation.enabled:
                elapsed = max(
                    0.0, perf_counter() - started - observation.excluded_duration
                )
                self._ModelInferRequestDuration.labels(
                    model=name, version=version
                ).observe(elapsed)

    @asynccontextmanager
    async def _infer_contextmanager(
        self,
        name: str,
        version: str | None = None,
    ) -> AsyncIterator[MLModel]:
        with self._infer_metrics(name, version):
            model = await self._model_registry.get_model(name, version)
            admission = self._model_registry._admission
            use: AbstractContextManager[MLModel]
            if self._track_inference:
                use = admission.accept(model, name, version)
            else:
                # Worker-side REST processes a request the frontend owns.
                admission.check(model, name, version)
                use = nullcontext(model)
            with use, model_context(model.settings):
                yield model
