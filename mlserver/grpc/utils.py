import grpc
from contextlib import aclosing

from collections.abc import Callable
from fastapi import status

from grpc import ServicerContext

from .logging import logger
from ..errors import (
    InferenceOverloaded,
    InferencePayloadTooLarge,
    MLServerError,
    ModelDraining,
)
from ..parallel.errors import NoWorkersAvailable


STATUS_CODE_MAPPING = {
    status.HTTP_400_BAD_REQUEST: grpc.StatusCode.INVALID_ARGUMENT,
    status.HTTP_404_NOT_FOUND: grpc.StatusCode.NOT_FOUND,
    status.HTTP_422_UNPROCESSABLE_ENTITY: grpc.StatusCode.FAILED_PRECONDITION,
    status.HTTP_500_INTERNAL_SERVER_ERROR: grpc.StatusCode.INTERNAL,
}


def to_headers(context: ServicerContext) -> dict[str, str]:
    metadata = context.invocation_metadata()
    if hasattr(context, "trailing_metadata"):
        # NOTE: Older versions of `grpcio` (e.g. `grpcio==1.34.0`) don't expose
        # access to the trailing metadata on the service side
        metadata += context.trailing_metadata()
    headers = {}
    for metadatum in metadata:
        headers[metadatum.key] = metadatum.value

    return headers


def to_metadata(headers: dict[str, str]) -> tuple[tuple[str, str], ...]:
    return tuple((key.lower(), value) for key, value in headers.items())


def _grpc_status_code(err: MLServerError):
    if isinstance(err, (InferenceOverloaded, InferencePayloadTooLarge)):
        return grpc.StatusCode.RESOURCE_EXHAUSTED
    # Recovery can withdraw every worker while a loaded model stays in
    # the registry. No execution was dispatched in this case.
    if isinstance(err, (ModelDraining, NoWorkersAvailable)):
        return grpc.StatusCode.UNAVAILABLE
    return STATUS_CODE_MAPPING.get(err.status_code, grpc.StatusCode.UNKNOWN)


def handle_mlserver_error(f: Callable):
    async def _inner(self, request, context):
        try:
            return await f(self, request, context)
        except MLServerError as err:
            if not isinstance(err, (InferenceOverloaded, InferencePayloadTooLarge)):
                logger.exception(err)
            await context.abort(code=_grpc_status_code(err), details=str(err))
        except Exception as err:
            logger.exception(err)
            await context.abort(code=grpc.StatusCode.INTERNAL, details=str(err))

    return _inner


def handle_mlserver_stream_error(f: Callable):
    async def _inner(self, request_stream, context):
        try:
            async with aclosing(f(self, request_stream, context)) as stream:
                async for response in stream:
                    yield response
        except MLServerError as err:
            if not isinstance(err, (InferenceOverloaded, InferencePayloadTooLarge)):
                logger.exception(err)
            await context.abort(code=_grpc_status_code(err), details=str(err))
        except Exception as err:
            logger.exception(err)
            await context.abort(code=grpc.StatusCode.INTERNAL, details=str(err))

    return _inner
