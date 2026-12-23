# Copyright (C) 2019-2026 Boston Consulting Group

"""
Two-step pipelines with an optional preprocessing step and a learner step.
"""

import logging
from abc import ABCMeta, abstractmethod
from typing import Any, Self, overload

import numpy.typing as npt
import pandas as pd
from pytools.api import inheritdoc

from sklearndf import (
    ClassifierDF,
    ClusterDF,
    EstimatorDF,
    LearnerDF,
    RegressorDF,
    SupervisedLearnerDF,
    TransformerDF,
)

log = logging.getLogger(__name__)

__all__ = [
    "ClassifierPipelineDF",
    "ClusterPipelineDF",
    "LearnerPipelineDF",
    "RegressorPipelineDF",
    "SupervisedLearnerPipelineDF",
]


#
# Class definitions
#


@inheritdoc(match="See superclass.")
class _EstimatorPipelineDF[T_FinalEstimatorDF: EstimatorDF](
    EstimatorDF, metaclass=ABCMeta
):
    """
    A pipeline with an optional preprocessing step and a mandatory estimator step.

    The pipeline accepts and returns data frames.
    """

    def __init__(self, *, preprocessing: TransformerDF | None = None) -> None:
        """
        :param preprocessing: the preprocessing step in the pipeline (default: ``None``)
        """
        super().__init__()

        if preprocessing is not None and not isinstance(preprocessing, TransformerDF):
            msg = (
                "arg preprocessing expected to be a TransformerDF but is a "
                f"{type(preprocessing).__name__}"
            )
            raise TypeError(msg)

        self._preprocessing = preprocessing

    @property
    def preprocessing(self) -> TransformerDF | None:
        """
        The preprocessing step.
        """
        return self._preprocessing

    @property
    @abstractmethod
    def final_estimator(self) -> T_FinalEstimatorDF:
        """
        The final estimator following the preprocessing step.
        """

    @property
    def preprocessing_name(self) -> str:
        """
        The name of the preprocessing step parameter.
        """
        return "preprocessing"

    @property
    @abstractmethod
    def final_estimator_name(self) -> str:
        """
        The name of the estimator step parameter.
        """

    # noinspection PyPep8Naming
    def fit(
        self,
        X: pd.DataFrame | pd.Series,
        y: pd.Series | pd.DataFrame | None = None,
        *,
        sample_weight: pd.Series | None = None,
        **fit_params: Any,
    ) -> Self:
        """
        Fit this pipeline using the given inputs.

        :param X: input data frame with observations as rows and features as columns
        :param y: an optional series or data frame with one or more outputs
        :param sample_weight: sample weights for observations, to be passed to the
            final estimator (optional)
        :param fit_params: additional keyword parameters as required by specific
            estimator implementations
        :return: ``self``
        """
        x_preprocessed = self._pre_fit_transform(X, y, **fit_params)

        if sample_weight is None:
            self.final_estimator.fit(x_preprocessed, y, **fit_params)
        else:
            self.final_estimator.fit(
                x_preprocessed, y, sample_weight=sample_weight, **fit_params
            )

        return self

    @property
    def is_fitted(self) -> bool:
        """See superclass."""
        return (
            self.preprocessing is None or self.preprocessing.is_fitted
        ) and self.final_estimator.is_fitted

    # noinspection PyPep8Naming
    @overload
    def preprocess(self, X: pd.DataFrame) -> pd.DataFrame: ...

    # noinspection PyPep8Naming
    @overload
    def preprocess(self, X: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame: ...

    # noinspection PyPep8Naming
    def preprocess(self, X: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
        """
        Preprocess the given feature values using this pipeline's preprocessing step.

        If the pipeline has no preprocessing step, return the input unchanged.

        :param X: input series or data frame with observations as rows and features as
            columns
        :return: the preprocessed input data frame, or the unchanged input if the
            pipeline has no preprocessing step
        """
        if self.preprocessing is not None:
            return self.preprocessing.transform(X)
        return X

    def _get_features_in(self) -> pd.Index:
        if self.preprocessing is not None:
            return self.preprocessing.feature_names_in_
        return self.final_estimator.feature_names_in_

    def _get_n_features_in(self) -> int:
        if self.preprocessing is not None:
            return self.preprocessing.n_features_in_
        return self.final_estimator.n_features_in_

    def _get_outputs(self) -> list[str] | None:
        # SLF001: forward to the DF estimator of the pipeline step
        if self.preprocessing is not None:
            return self.preprocessing._get_outputs()  # noqa: SLF001
        return self.final_estimator._get_outputs()  # noqa: SLF001

    def _get_n_outputs(self) -> int:
        # SLF001: forward to the DF estimator of the pipeline step
        if self.preprocessing is not None:
            return self.preprocessing._get_n_outputs()  # noqa: SLF001
        return self.final_estimator._get_n_outputs()  # noqa: SLF001

    # noinspection PyPep8Naming
    def _pre_fit_transform(
        self,
        X: pd.Series | pd.DataFrame,
        y: pd.Series | pd.DataFrame | None,
        **fit_params: Any,
    ) -> pd.Series | pd.DataFrame:
        if self.preprocessing is not None:
            return self.preprocessing.fit_transform(X, y, **fit_params)
        return X


@inheritdoc(match="See superclass.")
class LearnerPipelineDF[T_FinalLearnerDF: LearnerDF](
    _EstimatorPipelineDF[T_FinalLearnerDF],
    LearnerDF,
    metaclass=ABCMeta,
):
    """
    A pipeline with an optional preprocessing step and a mandatory learner step.

    The pipeline accepts and returns data frames.
    """

    # noinspection PyPep8Naming
    def predict(
        self, X: pd.Series | pd.DataFrame, **predict_params: Any
    ) -> pd.Series | pd.DataFrame:
        """See superclass."""
        return self.final_estimator.predict(self.preprocess(X), **predict_params)


@inheritdoc(match="See superclass.")
class SupervisedLearnerPipelineDF[T_FinalSupervisedLearnerDF: SupervisedLearnerDF](
    LearnerPipelineDF[T_FinalSupervisedLearnerDF],
    SupervisedLearnerDF,
    metaclass=ABCMeta,
):
    """
    A pipeline with an optional preprocessing step and a supervised learner step.

    The pipeline accepts and returns data frames.
    """

    # noinspection PyPep8Naming
    def score(
        self,
        X: pd.Series | pd.DataFrame,
        y: pd.Series | pd.DataFrame | None = None,
        sample_weight: pd.Series | None = None,
    ) -> float:
        """See superclass."""
        if y is None:
            msg = "arg y must not be None"
            raise ValueError(msg)
        if sample_weight is None:
            return self.final_estimator.score(self.preprocess(X), y)
        return self.final_estimator.score(
            self.preprocess(X), y, sample_weight=sample_weight
        )


@inheritdoc(match="See superclass.")
class RegressorPipelineDF[T_FinalRegressorDF: RegressorDF](
    SupervisedLearnerPipelineDF[T_FinalRegressorDF],
    RegressorDF,
):
    """
    A pipeline with an optional preprocessing step and a mandatory regression step.

    The pipeline accepts and returns data frames.
    """

    def __init__(
        self,
        *,
        preprocessing: TransformerDF | None = None,
        regressor: T_FinalRegressorDF,
    ) -> None:
        """
        :param preprocessing: the preprocessing step in the pipeline (default:``None``)
        :param regressor: the regressor used in the pipeline
        :raises TypeError: arg ``regressor`` is not a :class:`.RegressorDF`
        """  # noqa: D205
        super().__init__(preprocessing=preprocessing)

        if not isinstance(regressor, RegressorDF):
            msg = (
                f"arg regressor expected to be a {RegressorDF.__name__} but is a "
                f"{type(regressor).__name__}"
            )
            raise TypeError(msg)

        self.regressor = regressor

    @property
    def final_estimator(self) -> T_FinalRegressorDF:
        """See superclass."""
        return self.regressor

    @property
    def final_estimator_name(self) -> str:
        """See superclass."""
        return "regressor"


@inheritdoc(match="See superclass.")
class ClassifierPipelineDF[T_FinalClassifierDF: ClassifierDF](
    SupervisedLearnerPipelineDF[T_FinalClassifierDF],
    ClassifierDF,
):
    """
    A pipeline with an optional preprocessing step and a mandatory classification step.

    The pipeline accepts and returns data frames.
    """

    def __init__(
        self,
        *,
        preprocessing: TransformerDF | None = None,
        classifier: T_FinalClassifierDF,
    ) -> None:
        """
        :param preprocessing: the preprocessing step in the pipeline (default: ``None``)
        :param classifier: the classifier used in the pipeline
        :raises TypeError: arg ``classifier`` is not a :class:`.ClassifierDF`
        """  # noqa: D205
        super().__init__(preprocessing=preprocessing)

        if not isinstance(classifier, ClassifierDF):
            msg = (
                f"arg predictor expected to be a {ClassifierDF.__name__} but is a "
                f"{type(classifier).__name__}"
            )
            raise TypeError(msg)
        self.classifier = classifier

    @property
    def final_estimator(self) -> T_FinalClassifierDF:
        """See superclass."""
        return self.classifier

    @property
    def final_estimator_name(self) -> str:
        """See superclass."""
        return "classifier"

    def _get_classes(self) -> npt.NDArray[Any] | list[npt.NDArray[Any]]:
        # SLF001: forward to the DF estimator of the pipeline step
        return self.final_estimator._get_classes()  # noqa: SLF001

    # noinspection PyPep8Naming
    def predict_proba(
        self, X: pd.Series | pd.DataFrame, **predict_params: Any
    ) -> pd.DataFrame | list[pd.DataFrame]:
        """See superclass."""
        return self.classifier.predict_proba(self.preprocess(X), **predict_params)

    # noinspection PyPep8Naming
    def predict_log_proba(
        self, X: pd.Series | pd.DataFrame, **predict_params: Any
    ) -> pd.DataFrame | list[pd.DataFrame]:
        """See superclass."""
        return self.classifier.predict_log_proba(self.preprocess(X), **predict_params)

    # noinspection PyPep8Naming
    def decision_function(
        self, X: pd.Series | pd.DataFrame, **predict_params: Any
    ) -> pd.Series | pd.DataFrame:
        """See superclass."""
        return self.classifier.decision_function(self.preprocess(X), **predict_params)


@inheritdoc(match="See superclass.")
class ClusterPipelineDF[T_FinalClusterDF: ClusterDF](
    LearnerPipelineDF[T_FinalClusterDF],
    ClusterDF,
):
    """
    A pipeline with an optional preprocessing step and a mandatory clustering step.

    The pipeline accepts and returns data frames.
    """

    def __init__(
        self,
        *,
        preprocessing: TransformerDF | None = None,
        clusterer: T_FinalClusterDF,
    ) -> None:
        """
        :param preprocessing: the preprocessing step in the pipeline (default: ``None``)
        :param clusterer: the clusterer used in the pipeline
        :raises TypeError: arg ``clusterer`` is not a :class:`.ClusterDF`
        """  # noqa: D205
        super().__init__(preprocessing=preprocessing)

        if not isinstance(clusterer, ClusterDF):
            msg = (
                f"arg predictor expected to be a {ClusterDF.__name__} but is a "
                f"{type(clusterer).__name__}"
            )
            raise TypeError(msg)
        self.clusterer = clusterer

    @property
    def final_estimator(self) -> T_FinalClusterDF:
        """See superclass."""
        return self.clusterer

    @property
    def final_estimator_name(self) -> str:
        """See superclass."""
        return "cluster"

    def _get_labels(self) -> pd.Series:
        # SLF001: forward to the DF estimator of the pipeline step
        return self.final_estimator._get_labels()  # noqa: SLF001

    # noinspection PyPep8Naming
    def fit_predict(
        self,
        X: pd.Series | pd.DataFrame,
        y: pd.Series | pd.DataFrame | None = None,
        **fit_predict_params: Any,
    ) -> pd.Series | pd.DataFrame:
        """See superclass."""
        return self.clusterer.fit_predict(self.preprocess(X), y, **fit_predict_params)
