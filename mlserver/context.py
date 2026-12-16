from contextlib import contextmanager
from contextvars import ContextVar
from collections.abc import Callable, Iterator

from .settings import ModelSettings

model_name_var: ContextVar[str] = ContextVar("model_name")
model_version_var: ContextVar[str] = ContextVar("model_version")
_load_check: ContextVar[Callable[[], None] | None] = ContextVar(
    "model_load_check", default=None
)


@contextmanager
def model_load_context(check: Callable[[], None]) -> Iterator[None]:
    """Carry an operation's validity check into preparation tasks and helpers."""
    token = _load_check.set(check)
    try:
        yield
    finally:
        _load_check.reset(token)


def check_model_load_current() -> None:
    """Reject preparation belonging to an invalidated load operation."""
    check = _load_check.get()
    if check is not None:
        check()


@contextmanager
def model_context(model_settings: ModelSettings):
    model_name_token = model_name_var.set(model_settings.name)

    model_version = ""
    if model_settings.version:
        model_version = model_settings.version
    model_version_token = model_version_var.set(model_version)

    try:
        yield
    finally:
        model_name_var.reset(model_name_token)
        model_version_var.reset(model_version_token)
