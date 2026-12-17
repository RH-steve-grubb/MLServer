import asyncio
import signal

from mlserver.repository.factory import ModelRepositoryFactory

from .inference_capacity import InferenceCapacity
from .model_capacity import ModelCapacity
from .model import MLModel
from .settings import Settings, ModelSettings, log_runtime_security_mode
from .logging import configure_logger
from .registry import MultiModelRegistry, _is_load_interrupted
from .handlers import DataPlane, ModelRepositoryHandlers
from .parallel import InferencePoolRegistry
from .batching import load_batching, unload_batching
from .rest import RESTServer
from .grpc import GRPCServer
from .metrics import MetricsServer
from .utils import logger

HANDLED_SIGNALS = [signal.SIGINT, signal.SIGTERM, signal.SIGQUIT]


class MLServer:
    def __init__(self, settings: Settings):
        self._settings = settings
        self._model_capacity = ModelCapacity(settings.model_memory_budgets)
        self._live: bool = False
        self._stop_task: asyncio.Task | None = None
        self._stop_result: asyncio.Future[None] | None = None
        self._shutdown_deadline: float | None = None
        self._shutdown_complete = False
        self._startup_model_tasks: list[asyncio.Task] = []
        self._server_tasks: list[asyncio.Task] = []
        self._add_signal_handlers()

        self._metrics_server = None
        if self._settings.metrics_endpoint:
            self._metrics_server = MetricsServer(self._settings)

        self._inference_pool_registry = None
        if self._settings.parallel_workers:
            # Only load inference pool if parallel inference has been enabled
            on_worker_stop = []
            if self._metrics_server:
                on_worker_stop = [self._metrics_server.on_worker_stop]

            # When using parallel workers, batching is applied to the main
            # process' ParallelModel before dispatch.
            self._inference_pool_registry = InferencePoolRegistry(
                self._settings,
                on_worker_stop=on_worker_stop,
                model_capacity=self._model_capacity,
            )

        self._model_registry = self._create_model_registry()
        if (
            self._settings.inference_max_outstanding_per_pool is not None
            or self._settings.inference_input_budget_bytes is not None
        ):
            self._model_registry._admission.capacity = InferenceCapacity(
                self._settings.inference_max_outstanding_per_pool,
                self._settings.inference_input_budget_bytes,
                self._settings.inference_max_input_bytes,
            )
        if self._metrics_server is not None:
            self._metrics_server._endpoint.model_capacity = self._model_capacity
            self._metrics_server._endpoint.inference_capacity = (
                self._model_registry._admission.capacity
            )
        self._model_repository = ModelRepositoryFactory.resolve_model_repository(
            self._settings
        )
        self._data_plane = DataPlane(
            settings=self._settings, model_registry=self._model_registry
        )
        self._model_repository_handlers = ModelRepositoryHandlers(
            repository=self._model_repository,
            model_registry=self._model_registry,
            model_operation_timeout=self._settings.model_operation_timeout,
        )

        self._configure_logger()
        self._create_servers()

    def _create_model_registry(self) -> MultiModelRegistry:
        on_model_load = [
            self.add_custom_handlers,
            load_batching,
        ]
        on_model_unload = [
            unload_batching,
            self.remove_custom_handlers,
        ]
        if not self._inference_pool_registry:
            return MultiModelRegistry(
                on_model_load=on_model_load,
                on_model_unload=on_model_unload,
                model_operation_timeout=self._settings.model_operation_timeout,
                model_capacity=self._model_capacity,
            )

        # Batch the main-process ParallelModel before dispatching merged
        # requests to the inference workers.
        on_model_load = [
            self._inference_pool_registry.load_model,
            self.add_custom_handlers,
            load_batching,
        ]
        on_model_unload = [
            unload_batching,
            self.remove_custom_handlers,
            self._inference_pool_registry.unload_model,
        ]
        pool_registry = self._inference_pool_registry
        return MultiModelRegistry(
            on_model_load=on_model_load,
            on_model_unload=on_model_unload,
            model_initialiser=self._inference_pool_registry.model_initialiser,
            model_operation_timeout=self._settings.model_operation_timeout,
            model_capacity=self._model_capacity,
            capacity_replicas=lambda settings: (
                self._settings.parallel_workers
                if pool_registry._should_load_model(settings)
                else 1
            ),
        )

    def _configure_logger(self):
        self._logger = configure_logger(self._settings)

    def _create_servers(self):
        self._rest_server = RESTServer(
            self._settings, self._data_plane, self._model_repository_handlers
        )
        self._grpc_server = GRPCServer(
            self._settings, self._data_plane, self._model_repository_handlers
        )

    async def start(self, models_settings: list[ModelSettings] = []):
        # Validate runtime security configuration before starting servers to prevent
        # a window where endpoints are accessible but security hasn't been verified
        if self._stop_task is not None:
            logger.info("Server shutdown currently in progress...")
            return
        if self._live:
            logger.info("Server already running...")
            return
        self._live = True
        self._shutdown_deadline = None
        self._shutdown_complete = False
        self._model_registry._admission.closed = False
        self._stop_result = None

        try:
            log_runtime_security_mode()
        except Exception as exc:
            self._live = False
            logger.exception("Failed to load trusted runtimes allowlist!")
            if self._inference_pool_registry:
                try:
                    await self._inference_pool_registry.close()
                except Exception:
                    logger.exception(
                        "Failed to close inference pool after startup validation error"
                    )
            raise RuntimeError(
                "Server startup aborted: "
                "invalid trusted runtimes allowlist configuration"
            ) from exc

        # Start servers and load startup models concurrently
        try:
            if self._inference_pool_registry:
                await self._inference_pool_registry.start()
            servers = [self._rest_server.start(), self._grpc_server.start()]
            if self._metrics_server:
                servers.append(self._metrics_server.start())

            for server in servers:
                self._server_tasks.append(asyncio.create_task(server))
            for model_settings in models_settings:
                self._startup_model_tasks.append(
                    asyncio.create_task(self._model_registry.load(model_settings))
                )
            await asyncio.gather(*self._startup_model_tasks)
            self._startup_model_tasks.clear()

            # Mark startup complete only if all models loaded successfully
            self._data_plane.startup_complete()

            if not models_settings and not self._settings.empty_registry_readiness:
                logger.warning(
                    "No models were loaded at startup and empty_registry_readiness "
                    "is False, so the server will report not ready until a model is "
                    "loaded. If models were expected, check that "
                    "load_models_at_startup is enabled, that the model repository "
                    "contains models, and the logs above for any model settings that "
                    "failed to load. To load models dynamically into an empty "
                    "server, set empty_registry_readiness to True."
                )

            # Then await the server tasks throughout the lifetime of MLServer
            await asyncio.gather(*self._server_tasks)
            await self._wait_for_shutdown()
        except (Exception, asyncio.CancelledError, BaseExceptionGroup) as start_error:
            caller = asyncio.current_task()
            interrupted = _is_load_interrupted(start_error)
            if (
                interrupted
                and not self._live
                and self._stop_result is not None
                and caller is not None
                and not caller.cancelling()
            ):
                # stop() interrupted a startup load, rather than a caller
                # cancelling start(). Join the shutdown result so a clean signal
                # stop exits cleanly and cleanup failures still propagate.
                shutdown_error = None
                try:
                    await self._wait_for_shutdown()
                except Exception as error:
                    shutdown_error = error
                # gather() reports only the first startup outcome. Shutdown
                # joins the siblings; a later genuine load failure must still
                # fail startup, including when shutdown itself also failed.
                for task in self._startup_model_tasks:
                    if task.done() and not task.cancelled():
                        error = task.exception()
                        if error is not None and not _is_load_interrupted(error):
                            start_error = error
                            break
                else:
                    if shutdown_error is not None:
                        raise shutdown_error
                    return
            if isinstance(start_error, asyncio.CancelledError):
                logger.info("Server startup was cancelled. Shutting down...")
            else:
                logger.error(
                    "A failure occurred during server startup. Shutting down...",
                    exc_info=start_error,
                )
            try:
                if self._live:
                    await self.stop()
                elif self._stop_task is not None:
                    await self._wait_for_shutdown()
            except (Exception, asyncio.CancelledError):
                logger.error("Failed while shutting down after startup failure")
            raise start_error
        finally:
            self._startup_model_tasks.clear()
            self._server_tasks.clear()

    async def _wait_for_shutdown(self) -> None:
        owner = self._stop_result
        if owner is None or self._stop_task is asyncio.current_task():
            return
        cancelled = None
        while not owner.done():
            try:
                await asyncio.shield(owner)
            except asyncio.CancelledError as error:
                # Returning from start() ends the CLI's asyncio.run(). Keep its
                # independent signal shutdown alive even if start is cancelled.
                cancelled = error
            except Exception:
                break
        if cancelled is not None:
            try:
                owner.result()
            finally:
                raise cancelled
        owner.result()

    async def add_custom_handlers(self, model: MLModel) -> MLModel:
        await self._rest_server.add_custom_handlers(model)

        # TODO: Add support for custom gRPC endpoints
        # self._grpc_server.add_custom_handlers(handlers)

        return model

    async def remove_custom_handlers(self, model: MLModel) -> MLModel:
        await self._rest_server.delete_custom_handlers(model)

        # TODO: Add support for custom gRPC endpoints
        # self._grpc_server.delete_custom_handlers(handlers)

        return model

    def _add_signal_handlers(self):
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No event loop running yet, create a new one
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

        for sig in HANDLED_SIGNALS:
            loop.add_signal_handler(
                sig, lambda s=sig: asyncio.create_task(self.stop(sig=s))
            )

    async def stop(self, sig: int | None = None):
        """Close admission, drain accepted inference, and stop server resources.

        Startup loads receive cancellation and remain owned until they settle.
        The registry's active load task cannot await its own shutdown; reject
        that call before changing state. A hook can schedule shutdown separately
        and return without awaiting it.
        """
        if asyncio.current_task() in self._model_registry._load_tasks:
            raise RuntimeError(
                "Cannot stop MLServer from an active model load; schedule "
                "shutdown in a separate task and return from the load hook"
            )
        if self._shutdown_complete:
            return
        self._live = False
        if self._stop_task is not None:
            logger.info("Server shutdown already in progress...")
            return
        result: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._stop_result = result
        try:
            self._stop_task = asyncio.current_task()
            admission = self._model_registry._admission
            self._model_registry.stop_loading()
            if self._shutdown_deadline is None:
                loop = asyncio.get_running_loop()
                self._shutdown_deadline = (
                    loop.time() + self._settings.shutdown_drain_timeout
                )
            # Cancel startup model load tasks
            startup_tasks = tuple(self._startup_model_tasks)
            for model_task in startup_tasks:
                if not model_task.done():
                    model_task.cancel()

            cleanup_succeeded = False
            cleanup_error: Exception | None = None
            try:
                try:
                    async with asyncio.timeout_at(self._shutdown_deadline):
                        await admission.shutdown()
                except TimeoutError:
                    logger.warning(
                        "Inference drain timed out during shutdown. "
                        "Proceeding with transport and worker shutdown."
                    )
                    if self._rest_server:
                        self._rest_server.cancel_inference_responses()
                await self._stop_resources(sig)
                cleanup_succeeded = True
            except Exception as error:
                cleanup_error = error
                for server_task in self._server_tasks:
                    if not server_task.done():
                        server_task.cancel()
            await asyncio.gather(
                *startup_tasks, *self._server_tasks, return_exceptions=True
            )
            # A cancelled transport waiter may leave iterator finalization or
            # native work owned independently. Join it before the CLI loop ends,
            # after cooperative response production and workers have stopped.
            if admission.has_pending:
                logger.info("Waiting for retained inference cleanup")
            try:
                async with asyncio.timeout(self._settings.shutdown_cleanup_timeout):
                    await admission.wait_for_cleanup()
            except TimeoutError:
                if cleanup_error is None:
                    cleanup_error = TimeoutError(
                        "Inference cleanup did not finish within "
                        "shutdown_cleanup_timeout"
                    )
                logger.error(
                    "Inference cleanup timed out during shutdown", exc_info=True
                )
            except Exception as error:
                if cleanup_error is None:
                    cleanup_error = error
                logger.error("Inference cleanup failed during shutdown", exc_info=True)
            self._shutdown_complete = cleanup_succeeded and cleanup_error is None
            if cleanup_error is not None:
                raise cleanup_error
        except BaseException as error:
            result.set_exception(error)
            # Keep the result available to start(), including when no joiner
            # was waiting at the instant shutdown failed.
            result.exception()
            raise
        finally:
            if not result.done():
                result.set_result(None)
            self._stop_task = None

    async def _stop_resources(self, sig: int | None = None):
        """Stop transports and shared resources after shutdown is requested."""
        # Best effort cleanup
        stop_errors = []

        if self._grpc_server:
            try:
                await self._grpc_server.stop(sig)
            except Exception as e:
                logger.error("Failed to stop gRPC server", exc_info=True)
                stop_errors.append(e)

        if self._rest_server:
            try:
                await self._rest_server.stop(sig)
            except Exception as e:
                logger.error("Failed to stop REST server", exc_info=True)
                stop_errors.append(e)

        # An accepted startup load can defer cancellation. Join it before
        # dismantling shared resources, after enforcing the inference deadline.
        await asyncio.gather(*self._startup_model_tasks, return_exceptions=True)
        if self._inference_pool_registry:
            try:
                await self._inference_pool_registry.close()
            except Exception as e:
                logger.error("Failed to close inference pool registry", exc_info=True)
                stop_errors.append(e)

        if self._metrics_server:
            try:
                await self._metrics_server.stop(sig)
            except Exception as e:
                logger.error("Failed to stop metrics server", exc_info=True)
                stop_errors.append(e)

        # Startup/transport callers can finish after timing out while native
        # preparation continues. Join its retained cleanup without cancelling
        # the owner or claiming successful shutdown at the waiting deadline.
        try:
            async with asyncio.timeout(self._settings.shutdown_cleanup_timeout):
                await self._model_registry.wait_for_load_cleanup()
        except Exception as e:
            logger.error("Model preparation cleanup did not finish", exc_info=True)
            stop_errors.append(e)

        if stop_errors:
            raise stop_errors[0]
