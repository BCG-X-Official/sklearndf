# Copyright (C) 2019-2026 Boston Consulting Group

import logging

import pytest
from sklearn.base import TransformerMixin

from sklearndf.wrapper import MissingEstimator
from sklearndf.wrapper._missing import _make_missing_estimator

log = logging.getLogger(__name__)


def test_missing() -> None:
    class MyMissingEstimator(MissingEstimator):
        pass

    with pytest.raises(
        RuntimeError,
        match=(
            "Estimator MyMissingEstimator is not available. "
            "Please install the package that implements it."
        ),
    ):
        MyMissingEstimator(1, "2", a=2)


def test_missing_import_error() -> None:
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
    missing_estimator = _make_missing_estimator(
        "MyTransformer",
        TransformerMixin,
        import_error=ModuleNotFoundError("No module named 'xyz'"),
    )

    assert missing_estimator.__name__ == "MyTransformer"
    assert missing_estimator.__qualname__ == "MyTransformer"
    # the mock-up is not a definition of the module that requested it
    assert missing_estimator.__module__ == "sklearndf.wrapper._missing"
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
