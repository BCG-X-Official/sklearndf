# Copyright (C) 2019-2026 Boston Consulting Group

"""
Handling of mocked up native estimators.
"""

import logging
import types
from typing import Any

from sklearn.base import BaseEstimator

log = logging.getLogger(__name__)

__all__ = [
    "MissingEstimator",
]


#
# Class declarations
#


class MissingEstimator(
    BaseEstimator,  # type: ignore[misc]
):
    """
    Base class of mock-ups for native estimators that cannot be imported.

    For use in case an optional 3rd party estimator is not installed but is required to
    create the associated DF estimator.

    Raises a :class:`.RuntimeError` upon instantiation.

    Subclasses can pass the exception that caused the failed import as class keyword
    argument ``import_error``, to include it in the error message. This helps to
    diagnose packages that are installed but cannot be imported.
    """

    _import_error: str | None = None

    def __init_subclass__(
        cls, import_error: BaseException | None = None, **kwargs: Any
    ) -> None:
        """
        :param import_error: the exception raised when trying to import the native
            estimator, if any
        :param kwargs: additional class keyword arguments
        """  # noqa: D205
        super().__init_subclass__(**kwargs)
        if import_error is not None:
            cls._import_error = f"{type(import_error).__name__}: {import_error}"

    # ARG002: accepts the arguments of any native estimator, but never uses them, since
    # it always raises an exception
    def __init__(self, *args: Any, **kwargs: Any) -> None:  # noqa: ARG002
        """
        :param args: arbitrary positional arguments
        :param kwargs: arbitrary keyword arguments
        :raises RuntimeError: always raised upon instantiation
        """  # noqa: D205
        message = (
            f"Estimator {type(self).__name__} is not available. "
            f"Please install the package that implements it."
        )
        if self._import_error is not None:
            message += f" (import failed: {self._import_error})"
        raise RuntimeError(message)


#
# Auxiliary functions
#


def _make_missing_estimator(
    name: str,
    native_base: type[Any],
    *,
    module: str,
    import_error: BaseException,
) -> type[MissingEstimator]:
    # Create a mock-up for a native estimator that cannot be imported, for use in
    # place of the native estimator when declaring its DF wrapper class.
    #
    # The calling module must bind the mock-up to a global variable with the given
    # name, and pass its own name as the module: the mock-up gets the same module and
    # qualified name as a class statement in the calling module, so that pickle finds
    # it there. The mock-up is not exported; test_all.py exempts it from the
    # validation of the __all__ declaration of the calling module, since it is only
    # defined if the optional package is missing.
    def _init_namespace(namespace: dict[str, Any]) -> None:
        namespace["__doc__"] = "Mock-up for missing estimator."
        namespace["__module__"] = module
        namespace["__qualname__"] = name

    return types.new_class(
        name,
        (MissingEstimator, native_base),
        {"import_error": import_error},
        _init_namespace,
    )
