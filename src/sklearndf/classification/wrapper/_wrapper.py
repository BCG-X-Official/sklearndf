# Copyright (C) 2019-2026 Boston Consulting Group

"""
Core implementation of :mod:`sklearndf.classification.wrapper`.
"""

import logging
from abc import ABCMeta
from collections.abc import Sequence
from typing import Any, Self, cast, override

import numpy.typing as npt
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.multioutput import ClassifierChain, MultiOutputClassifier

from sklearndf.transformation.wrapper import NComponentsDimensionalityReductionWrapperDF
from sklearndf.wrapper import ClassifierWrapperDF, MetaEstimatorWrapperDF

log = logging.getLogger(__name__)

__all__ = [
    "ClassifierChainWrapperDF",
    "LinearDiscriminantAnalysisWrapperDF",
    "MetaClassifierWrapperDF",
    "MultiOutputClassifierWrapperDF",
    "PartialFitClassifierWrapperDF",
    "ThresholdClassifierWrapperDF",
]

#
# Wrapper classes
#


class LinearDiscriminantAnalysisWrapperDF(
    ClassifierWrapperDF[LinearDiscriminantAnalysis],
    NComponentsDimensionalityReductionWrapperDF[LinearDiscriminantAnalysis],
    metaclass=ABCMeta,
):
    """
    DF wrapper for linear discriminant analysis.

    Wraps :class:`sklearn.discriminant_analysis.LinearDiscriminantAnalysis`.
    """


class MetaClassifierWrapperDF[T_NativeClassifier: ClassifierMixin](
    ClassifierWrapperDF[T_NativeClassifier],
    MetaEstimatorWrapperDF[T_NativeClassifier],
    metaclass=ABCMeta,
):
    """
    Abstract base class of DF wrappers for meta-estimator classifiers.

    The native classifier implements :class:`sklearn.base.MetaEstimatorMixin`.
    """


class PartialFitClassifierWrapperDF[T_NativeClassifier: ClassifierMixin](
    ClassifierWrapperDF[T_NativeClassifier],
    metaclass=ABCMeta,
):
    """
    Abstract base class of DF wrappers for classifiers implementing ``partial_fit()``.
    """

    # noinspection PyPep8Naming
    def partial_fit(
        self,
        X: pd.Series | pd.DataFrame,
        y: pd.Series | pd.DataFrame,
        classes: Sequence[Any] | None = None,
        sample_weight: pd.Series | None = None,
    ) -> Self:
        """
        Perform incremental fit on a batch of samples.

        This method is meant to be called multiple times for subsets of training
        data which, e.g., couldn't fit in the required memory in full. It can be
        also used for online learning.

        :param X: data frame with observations as rows and features as columns
        :param y: a series or data frame with one or more outputs per observation
        :param classes: all classes present across all calls to ``partial_fit``;
            only required for the first call of this method
        :param sample_weight: optional weights applied to individual samples
        :return: ``self``
        """
        X, y = self._validate_parameter_types(X, y)
        self._partial_fit(X, y, classes=classes, sample_weight=sample_weight)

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


class MultiOutputClassifierWrapperDF(
    MetaClassifierWrapperDF[MultiOutputClassifier],
    PartialFitClassifierWrapperDF[MultiOutputClassifier],
    metaclass=ABCMeta,
):
    """
    DF wrapper for :class:`sklearn.multioutput.MultiOutputClassifier`.
    """

    # noinspection PyPep8Naming
    @override
    def _prediction_with_class_labels(
        self,
        X: pd.DataFrame,
        prediction: (
            pd.Series | pd.DataFrame | list[npt.NDArray[Any]] | npt.NDArray[Any]
        ),
        classes: pd.Index | npt.NDArray[Any] | range | None = None,
    ) -> pd.Series | pd.DataFrame | list[pd.DataFrame]:
        # if we have a multi-output classifier, prediction of probabilities
        # yields a list of NumPy arrays
        if not isinstance(prediction, list):
            msg = (
                "prediction of multi-output classifier expected to be a list of NumPy "
                f"arrays, but got type {type(prediction)}"
            )
            raise TypeError(msg)

        delegate_estimator = self.native_estimator

        # get the method of the superclass, as super() is not available within a
        # generator (SLF001: _super is super(), cast for the type checker)
        _super = cast("ClassifierWrapperDF[MultiOutputClassifier]", super())
        with_class_labels = _super._prediction_with_class_labels  # noqa: SLF001

        # estimators attribute of abstract class MultiOutputEstimator
        # usually the delegate estimator will provide a list of estimators used
        # to predict each output. If present, use these estimators to get
        # individual class labels for each output; otherwise we cannot assign class
        # labels
        estimators = getattr(delegate_estimator, "estimators_", None)
        # the prediction for each output is a 2-d array, which yields a data frame
        if estimators is None:
            return [
                cast("pd.DataFrame", with_class_labels(X=X, prediction=output))
                for output in prediction
            ]
        return [
            cast(
                "pd.DataFrame",
                with_class_labels(
                    X=X,
                    prediction=output,
                    classes=getattr(estimator, "classes_", None),
                ),
            )
            for estimator, output in zip(estimators, prediction, strict=True)
        ]


class ClassifierChainWrapperDF(
    MetaEstimatorWrapperDF[ClassifierChain],
    ClassifierWrapperDF[ClassifierChain],
    metaclass=ABCMeta,
):
    """
    DF wrapper for :class:`sklearn.multioutput.ClassifierChain`.
    """

    # noinspection PyPep8Naming
    @override
    def _prediction_with_class_labels(
        self,
        X: pd.DataFrame,
        prediction: (
            pd.Series | pd.DataFrame | list[npt.NDArray[Any]] | npt.NDArray[Any]
        ),
        classes: pd.Index | npt.NDArray[Any] | range | None = None,
    ) -> pd.Series | pd.DataFrame | list[pd.DataFrame]:
        # the class names of the chained outputs are not known, so we number them
        return super()._prediction_with_class_labels(
            X, prediction, classes=range(self.n_outputs_)
        )


class ThresholdClassifierWrapperDF[T_NativeClassifier: ClassifierMixin](
    MetaClassifierWrapperDF[T_NativeClassifier],
    metaclass=ABCMeta,
):
    """
    DF wrapper for meta-classifiers that manage decision thresholds.
    """
