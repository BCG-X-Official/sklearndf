# Copyright (C) 2019-2026 Boston Consulting Group

"""
DF wrapper classes for stacking estimators.
"""

from __future__ import annotations

import logging
from abc import ABCMeta, abstractmethod
from typing import TYPE_CHECKING, Any, Self, cast, overload

import numpy as np
import numpy.typing as npt
import pandas as pd
from pytools.api import inheritdoc, subsdoc
from sklearn.base import (
    BaseEstimator,
    ClassifierMixin,
    MetaEstimatorMixin,
    RegressorMixin,
)

from sklearndf import ClassifierDF, LearnerDF, RegressorDF, SupervisedLearnerDF
from sklearndf.wrapper import (
    ClassifierWrapperDF,
    RegressorWrapperDF,
    SupervisedLearnerWrapperDF,
)
from sklearndf.wrapper.numpy import ClassifierNPDF, RegressorNPDF, SupervisedLearnerNPDF

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

log = logging.getLogger(__name__)

__all__ = [
    "StackingClassifierWrapperDF",
    "StackingEstimatorWrapperDF",
    "StackingRegressorWrapperDF",
]


#
# Stacking Estimator wrappers
#


# noinspection PyPep8Naming
@inheritdoc(match="""See superclass.""")
class StackingEstimatorWrapperDF[
    T_NativeSupervisedLearner: RegressorMixin | ClassifierMixin
](
    # note: MetaEstimatorMixin is the first public class in the mro of _BaseStacking
    # MetaEstimatorMixin <-- _BaseHeterogeneousEnsemble <-- _BaseStacking
    MetaEstimatorMixin,  # type: ignore[misc]
    SupervisedLearnerWrapperDF[T_NativeSupervisedLearner],
    metaclass=ABCMeta,
):
    """
    Abstract base class of wrappers for stacking estimators.

    The native estimators implement ``sklearn.ensemble._stacking._BaseStacking``.

    The stacking estimator will delegate to embedded estimators; this wrapper ensures
    the required conversions from and to numpy arrays as the native stacking estimator
    invokes the embedded estimators.
    """

    def fit(
        self,
        X: pd.DataFrame | pd.Series,
        y: pd.Series | pd.DataFrame | None = None,
        **fit_params: Any,
    ) -> Self:
        """See superclass."""
        stacking_estimator = self

        class _ColumnNameFn:
            def __call__(self) -> Sequence[str]:
                return stacking_estimator._get_final_estimator_features_in()

            def __deepcopy__(self, memo: dict[int, object] | None = None) -> Self:
                # prevent a deep copy of this callable, to preserve reference to
                # stacking estimator being fitted
                return self

        native: T_NativeSupervisedLearner = self.native_estimator
        estimators: Sequence[tuple[str, BaseEstimator]] = native.estimators
        final_estimator: BaseEstimator = native.final_estimator

        try:
            native.estimators = [
                (
                    name,
                    (
                        self._make_stackable_learner_df(estimator)
                        if isinstance(estimator, SupervisedLearnerDF)
                        else estimator
                    ),
                )
                for name, estimator in native.estimators
            ]
            native.final_estimator = self._make_learner_np_df(
                delegate=native.final_estimator or self._make_default_final_estimator(),
                column_names=_ColumnNameFn(),
            )

            # suppress a false warning from PyCharm's type checker
            # noinspection PyTypeChecker
            return super().fit(X, y, **fit_params)

        finally:
            native.estimators = estimators
            native.final_estimator = final_estimator

    @abstractmethod
    def _make_stackable_learner_df[T_SupervisedLearnerDF: SupervisedLearnerDF](
        self, learner: T_SupervisedLearnerDF
    ) -> _StackableSupervisedLearnerDF[T_SupervisedLearnerDF]:
        pass

    @abstractmethod
    def _make_learner_np_df[T_SupervisedLearnerDF: SupervisedLearnerDF](
        self, delegate: T_SupervisedLearnerDF, column_names: Callable[[], Sequence[str]]
    ) -> SupervisedLearnerNPDF[T_SupervisedLearnerDF]:
        pass

    def _get_estimators_features_out(self) -> list[str]:
        return [name for name, estimator in self.estimators if estimator != "drop"]

    def _get_final_estimator_features_in(self) -> list[str]:
        names = self._get_estimators_features_out()
        if self.passthrough:
            return [*names, *self.estimators_[0].feature_names_in_]
        return names


class StackingClassifierWrapperDF[T_NativeClassifier: ClassifierMixin](
    ClassifierWrapperDF[T_NativeClassifier],
    StackingEstimatorWrapperDF[T_NativeClassifier],
    metaclass=ABCMeta,
):
    """
    DF wrapper class for :class:`~sklearn.ensemble.StackingClassifier`.
    """

    @staticmethod
    def _make_default_final_estimator() -> LearnerDF:
        # PLC0415: sklearndf.classification imports this module, so its classes can
        # only be imported when needed
        from sklearndf.classification import LogisticRegressionDF  # noqa: PLC0415

        return LogisticRegressionDF()

    def _get_estimators_features_out(self) -> list[str]:
        classes = self.native_estimator.classes_
        names = super()._get_estimators_features_out()
        # PLR2004: binary classifiers stack only the probability of the second class
        if len(classes) > 2:  # noqa: PLR2004
            return [f"{name}_{c}" for name in names for c in classes]
        return names

    def _make_stackable_learner_df(
        self, learner: ClassifierDF
    ) -> _StackableClassifierDF:
        return _StackableClassifierDF(learner)

    def _make_learner_np_df[T_DelegateClassifierDF: ClassifierDF](
        self,
        delegate: T_DelegateClassifierDF,
        column_names: Callable[[], Sequence[str]],
    ) -> ClassifierNPDF[T_DelegateClassifierDF]:
        return ClassifierNPDF(delegate, column_names)


class StackingRegressorWrapperDF[T_NativeRegressor: RegressorMixin](
    StackingEstimatorWrapperDF[T_NativeRegressor],
    RegressorWrapperDF[T_NativeRegressor],
    metaclass=ABCMeta,
):
    """
    DF wrapper class for :class:`~sklearn.ensemble.StackingRegressor`.
    """

    @staticmethod
    def _make_default_final_estimator() -> SupervisedLearnerDF:
        # PLC0415: sklearndf.regression imports this module, so its classes can only
        # be imported when needed
        from sklearndf.regression import RidgeCVDF  # noqa: PLC0415

        return RidgeCVDF()

    def _make_stackable_learner_df(self, learner: RegressorDF) -> _StackableRegressorDF:
        return _StackableRegressorDF(learner)

    def _make_learner_np_df[T_DelegateRegressorDF: RegressorDF](
        self, delegate: T_DelegateRegressorDF, column_names: Callable[[], Sequence[str]]
    ) -> RegressorNPDF[T_DelegateRegressorDF]:
        return RegressorNPDF(delegate, column_names)


#
# Supporting classes
#


class _StackableSupervisedLearnerDF[T_SupervisedLearnerDF: SupervisedLearnerDF](
    BaseEstimator,  # type: ignore[misc]
):
    """
    A learner that returns numpy arrays from all prediction functions.

    Returns numpy arrays instead of pandas series or data frames.

    For use in stacking estimators that forward the predictions of multiple learners to
    one final learner.
    """

    def __init__(self, delegate: T_SupervisedLearnerDF) -> None:
        super().__init__()
        self.delegate = delegate

    @property
    def is_fitted(self) -> bool:
        """See superclass."""
        return self.delegate.is_fitted

    # noinspection PyPep8Naming
    @subsdoc(pattern="", replacement="", using=SupervisedLearnerDF.fit)
    def fit(
        self,
        X: pd.Series | pd.DataFrame,
        y: npt.NDArray[Any] | None = None,
        **fit_params: Any,
    ) -> Self:
        """See :meth:`.SupervisedLearnerDF.fit`."""
        self.delegate.fit(X, self._convert_y_to_series(X, y), **fit_params)
        return self

    # noinspection PyPep8Naming
    @subsdoc(
        pattern="predictions per observation as a series, or as a data frame",
        replacement="predictions as a numpy array",
        using=SupervisedLearnerDF.predict,
    )
    def predict(
        self, X: pd.Series | pd.DataFrame, **predict_params: Any
    ) -> npt.NDArray[Any]:
        """See :meth:`.SupervisedLearnerDF.predict`."""
        return cast(
            "npt.NDArray[Any]",
            self.delegate.predict(X, **predict_params).values,
        )

    # noinspection PyPep8Naming
    def score(
        self,
        X: pd.Series | pd.DataFrame,
        y: npt.NDArray[np.floating[Any]],
        sample_weight: pd.Series | None = None,
    ) -> float:
        """See :meth:`.SupervisedLearnerDF.score`."""
        return self.delegate.score(X, self._convert_y_to_series(X, y), sample_weight)

    score.__doc__ = SupervisedLearnerDF.score.__doc__

    def _get_features_in(self) -> pd.Index:
        # SLF001: forward to the private implementation of the delegate (a DF estimator)
        return self.delegate._get_features_in()  # noqa: SLF001

    def _get_n_features_in(self) -> int:
        # SLF001: forward to the private implementation of the delegate (a DF estimator)
        return self.delegate._get_n_features_in()  # noqa: SLF001

    def _get_outputs(self) -> list[str] | None:
        # SLF001: forward to the private implementation of the delegate (a DF estimator)
        return self.delegate._get_outputs()  # noqa: SLF001

    def _get_n_outputs(self) -> int:
        # SLF001: forward to the private implementation of the delegate (a DF estimator)
        return self.delegate._get_n_outputs()  # noqa: SLF001

    # noinspection PyPep8Naming
    @overload
    @staticmethod
    def _convert_y_to_series(
        X: pd.Series | pd.DataFrame, y: npt.NDArray[Any]
    ) -> pd.Series: ...

    # noinspection PyPep8Naming
    @overload
    @staticmethod
    def _convert_y_to_series(
        X: pd.Series | pd.DataFrame, y: npt.NDArray[Any] | None
    ) -> pd.Series | None: ...

    # noinspection PyPep8Naming
    @staticmethod
    def _convert_y_to_series(
        X: pd.Series | pd.DataFrame, y: npt.NDArray[Any] | None
    ) -> pd.Series | None:
        if y is None:
            return y
        if not isinstance(y, np.ndarray):
            msg = f"expected numpy array for arg y but got a {type(y).__name__}"
            raise TypeError(msg)
        if y.ndim != 1:
            msg = f"expected 1-d numpy array for arg y but got a {y.ndim}-d array"
            raise TypeError(msg)
        if len(y) != len(X):
            msg = (
                "args X and y have different lengths: "
                f"len(X)={len(X)} and len(y)={len(y)}"
            )
            raise ValueError(msg)
        return pd.Series(y, index=X.index)

    @staticmethod
    def _convert_prediction_to_numpy(
        prediction: pd.DataFrame | list[pd.DataFrame],
    ) -> npt.NDArray[Any] | list[npt.NDArray[Any]]:
        if isinstance(prediction, list):
            return [proba.to_numpy() for proba in prediction]
        return cast("npt.NDArray[Any]", prediction.to_numpy())


# The stackable learners deliberately return numpy arrays instead of series or data
# frames, and accept a numpy array as the target, as the native stacking estimator
# expects; their signatures are therefore incompatible with the DF base classes, which
# they extend so that scikit-learn recognises them as classifiers or regressors.
# mypy reports the incompatible definitions of fit, predict and score inherited from
# _StackableSupervisedLearnerDF and the DF base classes at the class statement, not at
# a method, so the ignore cannot be narrowed to the methods
# noinspection PyPep8Naming
@inheritdoc(match="""See superclass.""")
class _StackableClassifierDF(  # type: ignore[misc]
    _StackableSupervisedLearnerDF[ClassifierDF], ClassifierDF
):
    """See superclass."""

    def _get_classes(self) -> npt.NDArray[Any] | list[npt.NDArray[Any]]:
        # SLF001: forward to the private implementation of the delegate (a DF estimator)
        return self.delegate._get_classes()  # noqa: SLF001

    # returns a numpy array (see above)
    def predict_proba(  # type: ignore[override]
        self, X: pd.Series | pd.DataFrame, **predict_params: Any
    ) -> npt.NDArray[Any] | list[npt.NDArray[Any]]:
        """See superclass."""
        return self._convert_prediction_to_numpy(
            self.delegate.predict_proba(X, **predict_params)
        )

    # returns a numpy array (see above)
    def predict_log_proba(  # type: ignore[override]
        self, X: pd.Series | pd.DataFrame, **predict_params: Any
    ) -> npt.NDArray[Any] | list[npt.NDArray[Any]]:
        """See superclass."""
        return self._convert_prediction_to_numpy(
            self.delegate.predict_log_proba(X, **predict_params)
        )

    # returns a numpy array (see above)
    def decision_function(  # type: ignore[override]
        self, X: pd.Series | pd.DataFrame, **predict_params: Any
    ) -> npt.NDArray[np.floating[Any]]:
        """See superclass."""
        return cast(
            "npt.NDArray[np.floating[Any]]",
            self.delegate.decision_function(X, **predict_params).values,
        )


# see _StackableClassifierDF for the incompatible signatures
@inheritdoc(match="""See superclass.""")
class _StackableRegressorDF(  # type: ignore[misc]
    _StackableSupervisedLearnerDF[RegressorDF], RegressorDF
):
    """See superclass."""
