# Copyright (C) 2019-2026 Boston Consulting Group

"""
Tests of the generic metaclass of the DF wrappers, and of the type parameters.

The wrapper classes and their metaclass declare their type parameters with type
parameter lists (PEP 695).
"""

import inspect
import typing

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, ClusterMixin, RegressorMixin
from sklearn.linear_model import Ridge
from sklearn.svm import SVC

from sklearndf.classification import SVCDF
from sklearndf.pipeline import ClassifierPipelineDF
from sklearndf.regression import RidgeDF
from sklearndf.wrapper import (
    ClassifierWrapperDF,
    EstimatorWrapperDF,
    EstimatorWrapperDFMeta,
    LearnerWrapperDF,
    RegressorWrapperDF,
)
from sklearndf.wrapper._missing import _make_missing_estimator
from sklearndf.wrapper._wrapper import _adopt_tag_line


class _NativeRegressor(RegressorMixin, BaseEstimator):  # type: ignore[misc]
    """
    A minimal native regressor with a method and a property to mirror.
    """

    def __init__(self, alpha: float = 1.0) -> None:
        """
        :param alpha: a parameter
        """
        self.alpha = alpha

    def fit(self, X: npt.NDArray[np.float64], y: npt.NDArray[np.float64]) -> object:
        """
        Fit the regressor.
        """
        self.mean_ = float(np.mean(y))
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """
        Predict the mean of the training targets.
        """
        return np.full(len(X), self.mean_)

    def double_alpha(self) -> float:
        """
        Return twice the parameter.
        """
        return 2 * self.alpha

    @property
    def half_alpha(self) -> float:
        """
        Half the parameter.
        """
        return self.alpha / 2


class _NativeRegressorDF(RegressorWrapperDF[_NativeRegressor], native=_NativeRegressor):
    """
    DF wrapper of :class:`_NativeRegressor`.
    """


def test_metaclass_type_parameters() -> None:
    """
    Test that the metaclass is generic, with a type parameter bound to estimators.
    """
    (t_native,) = EstimatorWrapperDFMeta.__type_params__
    assert isinstance(t_native, typing.TypeVar)
    assert t_native.__name__ == "T_NativeEstimator"
    assert t_native.__bound__ is BaseEstimator
    assert t_native.__infer_variance__
    # __parameters__ is set at runtime by typing.Generic, unknown to type checkers
    assert EstimatorWrapperDFMeta.__parameters__ == (t_native,)  # type: ignore[attr-defined]
    assert typing.get_args(EstimatorWrapperDFMeta[SVC]) == (SVC,)
    assert issubclass(EstimatorWrapperDFMeta, type)
    assert typing.Generic in EstimatorWrapperDFMeta.__mro__


def test_wrapper_type_parameters() -> None:
    """
    Test the type parameters of generic and of concrete wrapper classes.

    The metaclass must not hide the ``__type_params__`` descriptor of :class:`type`:
    a class without type parameters of its own has none, even though its base
    classes and the metaclass are generic.
    """
    for cls, name, bound in [
        (EstimatorWrapperDF, "T_NativeEstimator", BaseEstimator),
        (RegressorWrapperDF, "T_NativeRegressor", RegressorMixin),
        (ClassifierWrapperDF, "T_NativeClassifier", ClassifierMixin),
    ]:
        (param,) = cls.__type_params__
        assert param.__name__ == name
        assert param.__bound__ is bound
        assert param.__infer_variance__
        assert cls.__parameters__ == (param,)
        assert type(cls) is EstimatorWrapperDFMeta

    (param,) = LearnerWrapperDF.__type_params__
    assert typing.get_args(param.__bound__) == (
        RegressorMixin,
        ClassifierMixin,
        ClusterMixin,
    )

    (param,) = ClassifierPipelineDF.__type_params__
    assert param.__name__ == "T_FinalClassifierDF"

    # concrete wrappers, from sklearndf and from a subclass defined here
    for cls in [SVCDF, RidgeDF, _NativeRegressorDF]:
        assert cls.__type_params__ == (), cls
        assert "__type_params__" in vars(cls), cls

    assert SVCDF.__parameters__ == ()
    assert typing.get_args(SVCDF.__orig_bases__[0]) == (SVC,)
    assert typing.get_args(RidgeDF.__orig_bases__[0]) == (Ridge,)


def test_generic_subclass_of_wrapper() -> None:
    """
    Test that a generic subclass of a wrapper keeps its own type parameters.
    """

    class _GenericRegressorWrapperDF[T_Native: RegressorMixin](
        RegressorWrapperDF[T_Native]
    ):
        pass

    class _ConcreteRegressorDF(
        _GenericRegressorWrapperDF[_NativeRegressor], native=_NativeRegressor
    ):
        pass

    (param,) = _GenericRegressorWrapperDF.__type_params__
    assert param.__name__ == "T_Native"
    assert _GenericRegressorWrapperDF.__parameters__ == (param,)
    assert _ConcreteRegressorDF.__type_params__ == ()
    assert _ConcreteRegressorDF.native_estimator_type is _NativeRegressor


def test_wrapper_class_creation() -> None:
    """
    Test the attributes that the metaclass sets when it creates a wrapper class.
    """
    assert _NativeRegressorDF.__wrapped__ is _NativeRegressor
    assert _NativeRegressorDF.native_estimator_type is _NativeRegressor
    assert SVCDF.native_estimator_type is SVC

    # the wrapper adopts the signatures of the native class and its initializer
    assert _NativeRegressorDF.__signature__ == inspect.signature(_NativeRegressor)
    assert inspect.signature(_NativeRegressorDF.__init__) == inspect.signature(
        _NativeRegressor.__init__
    )
    assert inspect.signature(SVCDF) == inspect.signature(SVC)

    # the native method and property are mirrored by the wrapper class
    assert "double_alpha" in vars(_NativeRegressorDF)
    assert isinstance(vars(_NativeRegressorDF)["half_alpha"], property)

    regressor = _NativeRegressorDF(alpha=3.0)
    assert isinstance(regressor.native_estimator, _NativeRegressor)
    assert regressor.double_alpha() == 6.0
    assert regressor.half_alpha == 1.5

    x = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    y = pd.Series([1.0, 2.0, 3.0], name="y")
    assert regressor.fit(x, y) is regressor
    prediction = regressor.predict(x)
    assert isinstance(prediction, pd.Series)
    pd.testing.assert_series_equal(prediction, pd.Series([2.0, 2.0, 2.0], name="y"))


def test_class_docstring() -> None:
    """
    Test that wrapper classes adopt the first paragraph of the native docstring.

    ``:doc:`` roles refer to documents of the native package, which the documentation
    of sklearndf cannot link to, so they are rendered as literals or by their titles;
    references to footnotes are removed, as the footnotes are not adopted.
    Wrappers of mock-ups for missing estimators keep their own docstrings.
    """

    class _NativeWithDocRoles(_NativeRegressor):
        """
        A regressor [1]_, see :doc:`/python/estimators` and :doc:`the guide <guide>`.

        More details.
        """

    class _NativeWithDocRolesDF(
        RegressorWrapperDF[_NativeWithDocRoles], native=_NativeWithDocRoles
    ):
        """
        DF wrapper of :class:`_NativeWithDocRoles`.
        """

    doc = _NativeWithDocRolesDF.__doc__
    assert doc is not None
    assert doc.startswith(
        "A regressor, see ``/python/estimators`` and the guide.\n\n"
    ), doc
    assert ":doc:" not in doc
    assert "More details" not in doc

    _Missing = _make_missing_estimator(  # noqa: N806 (a class)
        "_Missing",
        RegressorMixin,
        module=__name__,
        import_error=ImportError("no module named 'missing'"),
    )

    class _MissingDF(RegressorWrapperDF[_Missing], native=_Missing):  # type: ignore[valid-type]
        """
        DataFrame wrapper of ``missing.Missing``.
        """

    assert _MissingDF.__doc__ is not None
    assert _MissingDF.__doc__.strip() == "DataFrame wrapper of ``missing.Missing``."


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        # :doc: roles, with and without a title, domain or intersphinx prefix
        ("see :doc:`/python/estimators`.", "see ``/python/estimators``."),
        ("see :doc:`the guide <guide>`.", "see the guide."),
        ("see :std:doc:`/python/estimators`.", "see ``/python/estimators``."),
        ("see :external+xgboost:doc:`the guide <guide>`.", "see the guide."),
        ("see :external+xgboost:std:doc:`guide`.", "see ``guide``."),
        # references to footnotes and citations, with the preceding whitespace
        ("A regressor [1]_, fitted.", "A regressor, fitted."),
        ("A regressor [Smith2004]_.", "A regressor."),
        ("[1]_ A regressor.", " A regressor."),
        # indexing expressions in literals or math are kept
        ("The feature ``x[i]_``.", "The feature ``x[i]_``."),
        (":math:`x[i]_j + a[0][1]_`", ":math:`x[i]_j + a[0][1]_`"),
        ("The term ``[i]_j``.", "The term ``[i]_j``."),
    ],
)
def test_adopt_tag_line(line: str, expected: str) -> None:
    """
    Test the adaptation of a line of a native docstring for its DF wrapper.

    :param line: the line of the native docstring
    :param expected: the expected line of the docstring of the DF wrapper
    """
    assert _adopt_tag_line(line) == expected
