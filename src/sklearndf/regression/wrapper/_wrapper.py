# Copyright (C) 2019-2026 Boston Consulting Group

"""
Core implementation of :mod:`sklearndf.regression.wrapper`.
"""

import logging
from abc import ABCMeta
from typing import Any, Generic, Self, TypeVar, cast

import numpy.typing as npt
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.isotonic import IsotonicRegression
from sklearn.multioutput import MultiOutputRegressor

from sklearndf.transformation.wrapper import (
    ColumnPreservingTransformerWrapperDF,
    NumpyTransformerWrapperDF,
    SingleColumnTransformerWrapperDF,
)
from sklearndf.wrapper import MetaEstimatorWrapperDF, RegressorWrapperDF

log = logging.getLogger(__name__)

__all__ = [
    "IsotonicRegressionWrapperDF",
    "MetaRegressorWrapperDF",
    "MultiOutputRegressorWrapperDF",
    "PartialFitRegressorWrapperDF",
    "RegressorTransformerWrapperDF",
]


#
# type variables
#

T_PartialFitRegressorWrapperDF = TypeVar(
    "T_PartialFitRegressorWrapperDF",
    bound="PartialFitRegressorWrapperDF[RegressorMixin]",
)
T_NativeRegressor = TypeVar("T_NativeRegressor", bound=RegressorMixin)


#
# Class definitions
#


class MetaRegressorWrapperDF(
    MetaEstimatorWrapperDF[T_NativeRegressor],
    RegressorWrapperDF[T_NativeRegressor],
    Generic[T_NativeRegressor],
    metaclass=ABCMeta,
):
    """
    Abstract base class of DF wrappers for meta-estimator regressors.

    The native regressor implements :class:`sklearn.base.MetaEstimatorMixin`.
    """


class PartialFitRegressorWrapperDF(
    RegressorWrapperDF[T_NativeRegressor],
    Generic[T_NativeRegressor],
    metaclass=ABCMeta,
):
    """
    Abstract base class of DF wrappers for regressors implementing ``partial_fit()``.
    """

    # noinspection PyPep8Naming
    def partial_fit(
        self,
        X: pd.Series | pd.DataFrame,
        y: pd.Series | pd.DataFrame,
        sample_weight: pd.Series | None = None,
    ) -> Self:
        """
        Perform incremental fit on a batch of samples.

        This method is meant to be called multiple times for subsets of training
        data which, e.g., couldn't fit in the required memory in full. It can be
        also used for online learning.

        :param X: data frame with observations as rows and features as columns
        :param y: a series or data frame with one or more outputs per observation
        :param sample_weight: optional weights applied to individual samples
        :return: ``self``
        """
        X, y = self._validate_parameter_types(X, y)
        self._partial_fit(X, y, sample_weight=sample_weight)

        return self

    # noinspection PyPep8Naming
    def _partial_fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | pd.DataFrame,
        **partial_fit_params: Any | None,
    ) -> Self:
        return cast(
            "Self",
            self._native_estimator.partial_fit(
                self._prepare_X_for_delegate(X),
                self._prepare_y_for_delegate(y),
                **{
                    arg: value
                    for arg, value in partial_fit_params.items()
                    if value is not None
                },
            ),
        )


class MultiOutputRegressorWrapperDF(
    MetaRegressorWrapperDF[MultiOutputRegressor],
    PartialFitRegressorWrapperDF[MultiOutputRegressor],
):
    """
    Abstract base class of DF wrappers for multi-output regressors.
    """


class RegressorTransformerWrapperDF(
    RegressorWrapperDF[T_NativeRegressor],
    ColumnPreservingTransformerWrapperDF[T_NativeRegressor],
    Generic[T_NativeRegressor],
    metaclass=ABCMeta,
):
    """
    DF wrapper for combined regressors and column preserving transformers.
    """


class IsotonicRegressionWrapperDF(
    RegressorTransformerWrapperDF[IsotonicRegression],
    SingleColumnTransformerWrapperDF[IsotonicRegression],
    NumpyTransformerWrapperDF[IsotonicRegression],
    metaclass=ABCMeta,
):
    """
    DF wrapper for :class:`sklearn.isotonic.IsotonicRegression`.
    """

    # noinspection PyPep8Naming
    def _adjust_X_type_for_delegate(self, X: pd.DataFrame) -> npt.NDArray[Any]:
        arr = super()._adjust_X_type_for_delegate(X)
        return arr.ravel()
