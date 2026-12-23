# Copyright (C) 2019-2026 Boston Consulting Group

"""
Tests of :class:`.MissingEstimator`, the placeholder for unavailable estimators.
"""

import importlib
import logging
import pickle
import sys
from collections.abc import Iterator

import pytest
from sklearn.base import TransformerMixin

from sklearndf.wrapper import MissingEstimator
from sklearndf.wrapper._missing import _make_missing_estimator

log = logging.getLogger(__name__)


def test_missing() -> None:
    """
    Test that instantiating a missing estimator raises an error.
    """

    class MyMissingEstimator(MissingEstimator):
        pass

    with pytest.raises(
        RuntimeError,
        match=(
            r"^Estimator MyMissingEstimator is not available\. "
            r"Please install the package that implements it\."
        ),
    ):
        MyMissingEstimator(1, "2", a=2)


def test_missing_import_error() -> None:
    """
    Test that the error for a missing estimator includes the import error.
    """

    class MyMissingEstimator(
        MissingEstimator,
        import_error=ModuleNotFoundError("No module named 'xyz'"),
    ):
        pass

    with pytest.raises(
        RuntimeError,
        match=(
            r"^Estimator MyMissingEstimator is not available\. "
            r"Please install the package that implements it\. "
            r"\(import failed: ModuleNotFoundError: No module named 'xyz'\)$"
        ),
    ):
        MyMissingEstimator()


def test_make_missing_estimator() -> None:
    """
    Test creating a missing estimator class with a given name and base class.

    The class must belong to module ``sklearndf.wrapper._missing``, and its
    instantiation must raise an error that includes the import error.
    """
    missing_estimator = _make_missing_estimator(
        "MyTransformer",
        TransformerMixin,
        module=__name__,
        import_error=ModuleNotFoundError("No module named 'xyz'"),
    )

    assert missing_estimator.__name__ == "MyTransformer"
    assert missing_estimator.__qualname__ == "MyTransformer"
    # the mock-up belongs to the module that binds it
    assert missing_estimator.__module__ == __name__
    assert issubclass(missing_estimator, MissingEstimator)
    assert issubclass(missing_estimator, TransformerMixin)

    with pytest.raises(
        RuntimeError,
        match=(
            r"^Estimator MyTransformer is not available\. "
            r"Please install the package that implements it\. "
            r"\(import failed: ModuleNotFoundError: No module named 'xyz'\)$"
        ),
    ):
        missing_estimator()


@pytest.fixture
def _without_optional_packages() -> Iterator[None]:
    # re-import the extra modules as if the optional packages were not installed;
    # restore all modules afterwards
    optional_packages = ("lightgbm", "xgboost", "boruta", "arfs")
    extra_modules = [
        f"sklearndf.{package}.extra{module}"
        for package in ("classification", "regression", "transformation")
        for module in ("", "._extra")
    ]
    saved_modules = {
        name: module
        for name, module in sys.modules.items()
        if name in extra_modules or name.split(".")[0] in optional_packages
    }
    try:
        for name in saved_modules:
            del sys.modules[name]
        for package in optional_packages:
            # a None entry makes the import fail with an ImportError
            sys.modules[package] = None  # type: ignore[assignment]
        yield
    finally:
        for name in [*optional_packages, *extra_modules]:
            sys.modules.pop(name, None)
        sys.modules.update(saved_modules)
        # importing a module binds it in its parent package: restore these bindings
        for name, module in saved_modules.items():
            parent_name, _, child_name = name.rpartition(".")
            if parent_name in sys.modules:
                setattr(sys.modules[parent_name], child_name, module)


@pytest.mark.usefixtures("_without_optional_packages")
@pytest.mark.parametrize(
    ("module_name", "estimator_names"),
    [
        ("classification", ["LGBMClassifier", "XGBClassifier"]),
        ("regression", ["LGBMRegressor", "XGBRegressor"]),
        ("transformation", ["BorutaPy", "BoostAGroota", "GrootCV", "Leshy"]),
    ],
)
def test_missing_estimator_pickle(module_name: str, estimator_names: list[str]) -> None:
    """
    Test that the mock-ups of missing optional estimators can be pickled.

    The mock-ups belong to the modules that bind them, and are pickled by reference,
    like the classes that they replace.
    """
    extra = importlib.import_module(f"sklearndf.{module_name}.extra")
    extra_impl = importlib.import_module(f"sklearndf.{module_name}.extra._extra")

    for estimator_name in estimator_names:
        df_class = getattr(extra, f"{estimator_name.replace('Py', '')}DF")
        mock_up = df_class.__wrapped__
        assert issubclass(mock_up, MissingEstimator)
        assert mock_up is getattr(extra_impl, estimator_name)
        assert mock_up.__name__ == estimator_name
        assert mock_up.__qualname__ == estimator_name
        assert mock_up.__module__ == extra_impl.__name__
        # S301: the test unpickles only what it has pickled itself
        assert pickle.loads(pickle.dumps(mock_up)) is mock_up  # noqa: S301
        assert pickle.loads(pickle.dumps(df_class)) is df_class  # noqa: S301
