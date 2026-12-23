# Copyright (C) 2019-2026 Boston Consulting Group

"""
Estimator adapter classes to handle numpy arrays in meta-estimators.
"""

import logging
from collections.abc import Callable, Sequence
from typing import Any, Self, overload

import numpy as np
import numpy.typing as npt
import pandas as pd
from pytools.api import inheritdoc, subsdoc
from scipy import sparse

from sklearndf import (
    ClassifierDF,
    EstimatorDF,
    LearnerDF,
    RegressorDF,
    SupervisedLearnerDF,
    TransformerDF,
)
from sklearndf._util import sparse_frame_from_spmatrix

log = logging.getLogger(__name__)

__all__ = [
    "ClassifierNPDF",
    "EstimatorNPDF",
    "LearnerNPDF",
    "RegressorNPDF",
    "SupervisedLearnerNPDF",
    "TransformerNPDF",
]


# noinspection PyPep8Naming
@inheritdoc(match="""See superclass.""")
class EstimatorNPDF[T_DelegateEstimatorDF: EstimatorDF](
    EstimatorDF,
):
    """
    Adapter class that delegates to :class:`.EstimatorDF` and accepts numpy arrays.

    Accepts numpy arrays in addition to :mod:`pandas` data frames and series.

    Converts all numpy arrays to pandas series or data frames before deferring to the
    delegate estimator, and passes through pandas objects unchanged.

    For use in meta-estimators that internally hand numpy arrays on to sub-estimators.
    """

    #: The sklearndf estimator to invoke after transforming the incoming numpy arrays to
    #: pandas data frames or series.
    delegate: T_DelegateEstimatorDF

    #: Column names to use for the pandas data frame derived from the features numpy
    #: array.
    column_names: Sequence[str] | Callable[[], Sequence[str]] | None

    def __init__(
        self,
        delegate: T_DelegateEstimatorDF,
        column_names: Sequence[str] | Callable[[], Sequence[str]] | None = None,
    ) -> None:
        """
        :param delegate: the sklearndf estimator to invoke after transforming the
            incoming numpy arrays to pandas data frames or series
        :param column_names: optional column names to use for the pandas data frame
            derived from the features numpy array; passed either as a sequence of
            strings, or as a function that dynamically provides the column names
        """  # noqa: D205
        super().__init__()
        self.delegate = delegate
        self.column_names = column_names

    @property
    def is_fitted(self) -> bool:
        """See superclass."""
        return self.delegate.is_fitted

    def fit(
        self,
        X: npt.NDArray[Any] | sparse.spmatrix | pd.Series | pd.DataFrame,
        y: npt.NDArray[Any] | pd.Series | pd.DataFrame | None = None,
        **fit_params: Any,
    ) -> Self:
        """See superclass."""
        self.delegate.fit(
            self._ensure_X_frame(X), self._ensure_y_series_or_frame(y), **fit_params
        )
        return self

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

    def _ensure_X_frame(
        self, X: npt.NDArray[Any] | sparse.spmatrix | pd.Series | pd.DataFrame
    ) -> pd.DataFrame:
        column_names = self.column_names
        if callable(column_names):
            column_names = column_names()

        if isinstance(X, (pd.Series, pd.DataFrame)):
            return _pandas_X_to_frame(X, column_names=column_names)
        try:
            shape = X.shape
        except AttributeError:
            msg = (
                f"expected numpy array, sparse matrix, pandas series or data frame "
                f"but got a {type(X).__name__}"
            )
            raise TypeError(msg) from None
        ndim = len(shape)
        # PLR2004: the features are a two-dimensional array
        if ndim != 2:  # noqa: PLR2004
            msg = f"expected 2-dimensional array but got {ndim} dimensions"
            raise TypeError(msg)
        if column_names is None:
            columns = None
        else:
            if shape[1] != len(column_names):
                msg = f"expected {len(column_names)} columns but got {shape[1]}"
                raise ValueError(msg)
            columns = list(column_names)
        if isinstance(X, sparse.spmatrix):
            return sparse_frame_from_spmatrix(X, columns=columns)
        return pd.DataFrame(X, columns=columns)

    @overload
    @staticmethod
    def _ensure_y_series_or_frame(
        y: npt.NDArray[Any] | pd.Series | pd.DataFrame,
    ) -> pd.Series | pd.DataFrame: ...

    @overload
    @staticmethod
    def _ensure_y_series_or_frame(
        y: npt.NDArray[Any] | pd.Series | pd.DataFrame | None,
    ) -> pd.Series | pd.DataFrame | None: ...

    @staticmethod
    def _ensure_y_series_or_frame(
        y: npt.NDArray[Any] | pd.Series | pd.DataFrame | None,
    ) -> pd.Series | pd.DataFrame | None:
        if isinstance(y, np.ndarray):
            if y.ndim == 1:
                return pd.Series(y)
            # PLR2004: a two-dimensional target has one column per output
            if y.ndim == 2:  # noqa: PLR2004
                return pd.DataFrame(y)
            msg = f"expected 1- or 2-dimensional array but got {y.ndim} dimensions"
            raise TypeError(msg)
        return y


# noinspection PyPep8Naming
@inheritdoc(match="""See superclass.""")
@subsdoc(pattern="EstimatorDF", replacement="LearnerDF", using=EstimatorNPDF)
class LearnerNPDF[T_DelegateLearnerDF: LearnerDF](
    EstimatorNPDF[T_DelegateLearnerDF], LearnerDF
):
    """See :class:`.EstimatorNPDF`."""

    # repeating attribute declarations of base classes for Sphinx documentation
    delegate: T_DelegateLearnerDF
    column_names: Sequence[str] | Callable[[], Sequence[str]] | None

    def predict(
        self,
        X: npt.NDArray[Any] | sparse.spmatrix | pd.Series | pd.DataFrame,
        **predict_params: Any,
    ) -> pd.Series | pd.DataFrame:
        """See superclass."""
        return self.delegate.predict(self._ensure_X_frame(X), **predict_params)


# noinspection PyPep8Naming
@inheritdoc(match="""See superclass.""")
@subsdoc(pattern="EstimatorDF", replacement="SupervisedLearnerDF", using=EstimatorNPDF)
class SupervisedLearnerNPDF[T_DelegateSupervisedLearnerDF: SupervisedLearnerDF](
    LearnerNPDF[T_DelegateSupervisedLearnerDF],
    SupervisedLearnerDF,
):
    """See :class:`.EstimatorNPDF`."""

    # repeating attribute declarations of base classes for Sphinx documentation
    delegate: T_DelegateSupervisedLearnerDF
    column_names: Sequence[str] | Callable[[], Sequence[str]] | None

    def score(
        self,
        X: npt.NDArray[Any] | sparse.spmatrix | pd.Series | pd.DataFrame,
        y: npt.NDArray[Any] | pd.Series | pd.DataFrame,
        sample_weight: pd.Series | None = None,
    ) -> float:
        """See superclass."""
        return self.delegate.score(
            self._ensure_X_frame(X),
            self._ensure_y_series_or_frame(y),
            sample_weight=sample_weight,
        )


# noinspection PyPep8Naming
@inheritdoc(match="""See superclass.""")
@subsdoc(pattern="EstimatorDF", replacement="ClassifierDF", using=EstimatorNPDF)
class ClassifierNPDF[T_DelegateClassifierDF: ClassifierDF](
    SupervisedLearnerNPDF[T_DelegateClassifierDF],
    ClassifierDF,
):
    """See :class:`.EstimatorNPDF`."""

    # repeating attribute declarations of base classes for Sphinx documentation
    delegate: T_DelegateClassifierDF
    column_names: Sequence[str] | Callable[[], Sequence[str]] | None

    def _get_classes(self) -> npt.NDArray[Any] | list[npt.NDArray[Any]]:
        # SLF001: forward to the private implementation of the delegate (a DF estimator)
        return self.delegate._get_classes()  # noqa: SLF001

    def predict_proba(
        self,
        X: npt.NDArray[Any] | sparse.spmatrix | pd.Series | pd.DataFrame,
        **predict_params: Any,
    ) -> pd.DataFrame | list[pd.DataFrame]:
        """See superclass."""
        return self.delegate.predict_proba(self._ensure_X_frame(X), **predict_params)

    def predict_log_proba(
        self,
        X: npt.NDArray[Any] | sparse.spmatrix | pd.Series | pd.DataFrame,
        **predict_params: Any,
    ) -> pd.DataFrame | list[pd.DataFrame]:
        """See superclass."""
        return self.delegate.predict_log_proba(
            self._ensure_X_frame(X), **predict_params
        )

    def decision_function(
        self,
        X: npt.NDArray[Any] | sparse.spmatrix | pd.Series | pd.DataFrame,
        **predict_params: Any,
    ) -> pd.Series | pd.DataFrame:
        """See superclass."""
        return self.delegate.decision_function(
            self._ensure_X_frame(X), **predict_params
        )


# noinspection PyPep8Naming
@subsdoc(pattern="EstimatorDF", replacement="RegressorDF", using=EstimatorNPDF)
class RegressorNPDF[T_DelegateRegressorDF: RegressorDF](
    SupervisedLearnerNPDF[T_DelegateRegressorDF],
    RegressorDF,
):
    """See :class:`.EstimatorNPDF`."""

    # repeating attribute declarations of base classes for Sphinx documentation
    delegate: T_DelegateRegressorDF
    column_names: Sequence[str] | Callable[[], Sequence[str]] | None


# noinspection PyPep8Naming
@inheritdoc(match="""See superclass.""")
@subsdoc(pattern="EstimatorDF", replacement="TransformerDF", using=EstimatorNPDF)
class TransformerNPDF[T_DelegateTransformerDF: TransformerDF](
    EstimatorNPDF[T_DelegateTransformerDF],
    TransformerDF,
):
    """See superclass."""

    # repeating attribute declarations of base classes for Sphinx documentation
    delegate: T_DelegateTransformerDF
    column_names: Sequence[str] | Callable[[], Sequence[str]] | None

    def transform(
        self, X: npt.NDArray[Any] | sparse.spmatrix | pd.Series | pd.DataFrame
    ) -> pd.DataFrame:
        """See superclass."""
        return self.delegate.transform(self._ensure_X_frame(X))

    def inverse_transform(
        self, X: npt.NDArray[Any] | sparse.spmatrix | pd.Series | pd.DataFrame
    ) -> pd.DataFrame:
        """See superclass."""
        return self.delegate.inverse_transform(self._ensure_X_frame(X))

    def fit_transform(
        self,
        X: npt.NDArray[Any] | sparse.spmatrix | pd.Series | pd.DataFrame,
        y: npt.NDArray[Any] | pd.Series | pd.DataFrame | None = None,
        **fit_params: Any,
    ) -> pd.DataFrame:
        """See superclass."""
        return self.delegate.fit_transform(
            self._ensure_X_frame(X), self._ensure_y_series_or_frame(y), **fit_params
        )

    def _get_features_original(self) -> pd.Series:
        # SLF001: forward to the private implementation of the delegate (a DF estimator)
        return self.delegate._get_features_original()  # noqa: SLF001


#
# Auxiliary functions
#


# noinspection PyPep8Naming
def _pandas_X_to_frame(
    X: pd.Series | pd.DataFrame, *, column_names: Sequence[str] | None
) -> pd.DataFrame:
    # convert a series to a data frame, and validate the column names
    if isinstance(X, pd.Series):
        if column_names and (len(column_names) != 1 or column_names[0] != X.name):
            msg = f"expected column name {column_names[0]} but got {X.name}"
            raise ValueError(msg)
        return X.to_frame()
    if column_names and X.columns.to_list() != column_names:
        msg = f"expected column names {column_names} but got {X.columns.to_list()}"
        raise ValueError(msg)
    return X
