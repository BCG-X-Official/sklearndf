# Copyright (C) 2019-2026 Boston Consulting Group

"""
Tests of the sklearndf package, and helper functions shared by these tests.
"""

import re
import sys
from collections.abc import Iterable
from types import ModuleType
from typing import TYPE_CHECKING, Any

import pandas as pd
import sklearn
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import FeatureUnion

from sklearndf import EstimatorDF, LearnerDF, TransformerDF
from sklearndf.pipeline.wrapper import FeatureUnionSparseFrames
from sklearndf.transformation.wrapper import ColumnTransformerSparseFrames
from sklearndf.wrapper import EstimatorWrapperDF

if TYPE_CHECKING:
    import numpy.typing as npt

OVERRIDDEN_SKLEARN_CLASSES = {
    ColumnTransformerSparseFrames: ColumnTransformer,
    FeatureUnionSparseFrames: FeatureUnion,
}


def find_all_classes(
    *modules: ModuleType,
) -> set[type[EstimatorWrapperDF[BaseEstimator]]]:
    """
    Find all classes defined or imported in the given modules.
    """
    types: set[type[EstimatorWrapperDF[BaseEstimator]]] = set()

    def _add_classes_from_module(_m: ModuleType) -> None:
        member: type[EstimatorWrapperDF[BaseEstimator]]
        for member in vars(_m).values():
            if isinstance(member, type):
                types.add(member)

    for module in modules:
        _add_classes_from_module(module)

    return types


def find_all_submodules(parent_module: ModuleType) -> set[ModuleType]:
    """
    Find all loaded submodules of the given parent module.
    """
    parent_name = f"{parent_module.__name__}."
    return {
        module
        for module_name, module in sys.modules.items()
        if module_name.startswith(parent_name)
    }


def sklearn_delegate_classes(
    module: ModuleType,
) -> dict[type[BaseEstimator], type[EstimatorWrapperDF[BaseEstimator]]]:
    """
    Map scikit-learn classes to the sklearndf classes in a module that wrap them.

    Only non-abstract wrapper classes of a specific native class are considered.
    """
    return {
        OVERRIDDEN_SKLEARN_CLASSES.get(
            df_class.__wrapped__, df_class.__wrapped__
        ): df_class
        for df_class in find_all_classes(module)
        # we only consider non-abstract wrapper classes wrapping a specific native class
        if issubclass(df_class, EstimatorWrapperDF) and hasattr(df_class, "__wrapped__")
    }


def iterate_classes(
    from_modules: ModuleType | Iterable[ModuleType],
    matching: str,
    excluding: str | Iterable[str] | None = None,
) -> list[type[EstimatorWrapperDF[BaseEstimator]]]:
    """
    Return all classes in the given modules with names matching a pattern.

    Classes with names matching any of the ``excluding`` patterns are omitted.
    """
    if not isinstance(from_modules, Iterable):
        from_modules = (from_modules,)

    if excluding is not None and not isinstance(excluding, str):
        excluding = "|".join(f"({exclude_pattern})" for exclude_pattern in excluding)

    return [
        m
        for m in find_all_classes(*from_modules)
        if re.match(matching, m.__name__)
        and ((excluding is None) or not re.match(excluding, m.__name__))
    ]


def get_sklearndf_wrapper_class(
    to_wrap: type[BaseEstimator], from_module: ModuleType
) -> type[EstimatorWrapperDF[BaseEstimator]]:
    """
    Return the sklearndf class in the given module that wraps a scikit-learn class.
    """
    try:
        return sklearn_delegate_classes(from_module)[to_wrap]

    except KeyError as cause:
        msg = f"There is no class that wraps '{to_wrap}' in {from_module}"
        raise ValueError(msg) from cause


def check_expected_not_fitted_error(estimator: EstimatorDF) -> None:
    """
    Check that an unfitted transformer or learner raises a ``NotFittedError``.

    If the sklearndf estimator raises a different exception, check that the native
    estimator raises the same exception.
    """
    test_x = pd.DataFrame(data=list(range(10)))

    if isinstance(estimator, LearnerDF):
        _check_sklearndf_call("predict", estimator, test_x)
    elif isinstance(estimator, TransformerDF):
        _check_sklearndf_call("transform", estimator, test_x)
    else:
        msg = f"Estimator of unknown type:{estimator.__name__}"
        raise TypeError(msg)


def _check_sklearndf_call(
    func_to_call: str, _estimator: LearnerDF | TransformerDF, test_x: pd.DataFrame
) -> None:
    # call the given method of an unfitted estimator, and check that it raises a
    # NotFittedError, or the same exception as the native estimator
    sklearndf_exception: Exception
    try:
        getattr(_estimator, func_to_call)(X=test_x)
    except sklearn.exceptions.NotFittedError:
        # This is the expected error, that sklearn[df] should raise
        return
    # BLE001: compare any other exception with the one raised by scikit-learn
    except Exception as e:  # noqa: BLE001
        sklearndf_exception = e
    else:
        return

    # Re-run the predict/transform ahead of fitting, and compare errors
    # across sklearn and sklearndf:
    sklearn_exception: Exception | None = None
    x: npt.NDArray[Any]
    try:
        if func_to_call == "transform":
            x = test_x.to_numpy()
        else:
            x = test_x.to_numpy().reshape(-1)

        getattr(_estimator.native_estimator, func_to_call)(x)
    except sklearn.exceptions.NotFittedError:
        msg = (
            "sklearndf did not return an expected NotFittedError"
            f" for {_estimator.__class__.__name__}"
        )
        raise AssertionError(msg) from sklearndf_exception
    # BLE001: compare any exception with the one raised by sklearndf
    except Exception as e:  # noqa: BLE001
        sklearn_exception = e

    if sklearn_exception is not None:
        assert repr(sklearndf_exception) == repr(sklearn_exception), (
            "sklearndf raised a different error as sklearn"
            f" for {_estimator.__class__.__name__}:\n"
            f"sklearndf: {sklearndf_exception!r} \n"
            f"sklearn:   {sklearn_exception!r}"
        )
