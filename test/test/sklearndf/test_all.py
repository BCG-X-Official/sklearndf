# Copyright (C) 2019-2026 Boston Consulting Group

"""
Test the ``__all__`` declarations of all sklearndf modules.
"""

import importlib
import pkgutil

import pytest
from pytools.api import validate__all__declarations

import sklearndf
from sklearndf.wrapper import MissingEstimator


def test_all_declarations(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Test that the ``__all__`` declarations of all sklearndf modules are complete.

    They must list only classes and functions defined in the same module.
    """
    # The mock-ups of missing optional native estimators belong to the modules that
    # bind them, so that they can be pickled, but are not exported, since they only
    # exist if the optional package is missing: hide them from the validation.
    for module_info in pkgutil.walk_packages(
        sklearndf.__path__, prefix=f"{sklearndf.__name__}."
    ):
        module = importlib.import_module(module_info.name)
        for name, value in list(vars(module).items()):
            if (
                isinstance(value, type)
                and issubclass(value, MissingEstimator)
                and value is not MissingEstimator
                and value.__module__ == module.__name__
                and value.__qualname__ == name
            ):
                monkeypatch.delattr(module, name)

    validate__all__declarations(
        sklearndf,
        allow_global_constants=[
            # the scikit-learn version, and the versions to compare it with, are
            # exported as constants for version checks across sklearndf and in
            # dependent packages
            f"sklearndf._sklearn_version.{name}"
            for name in (
                "__sklearn_version__",
                "__sklearn_1_4__",
                "__sklearn_1_5__",
                "__sklearn_1_6__",
                "__sklearn_1_7__",
                "__sklearn_1_8__",
            )
        ],
    )
