# Copyright (C) 2019-2026 Boston Consulting Group

"""
Core implementation of :mod:`sklearndf`.
"""

import inspect
import logging
from abc import ABCMeta, abstractmethod
from collections.abc import Callable, Mapping
from typing import Any, Self, cast

import numpy.typing as npt
import pandas as pd
from pytools.api import inheritdoc
from pytools.expression import Expression, HasExpressionRepr, make_expression
from pytools.expression.atomic import Id
from pytools.fit import fitted_only
from sklearn.base import (
    BaseEstimator,
    ClassifierMixin,
    ClusterMixin,
    RegressorMixin,
    TransformerMixin,
    clone,
)

from ._util import is_scalar_nan

log = logging.getLogger(__name__)

__all__ = [
    "ClassifierDF",
    "ClusterDF",
    "EstimatorDF",
    "LearnerDF",
    "RegressorDF",
    "SupervisedLearnerDF",
    "TransformerDF",
]

#
# Constants
#

UNDEFINED = object()


#
# Class definitions
#


@inheritdoc(match="""See superclass.""")
class EstimatorDF(
    HasExpressionRepr,
    BaseEstimator,  # type: ignore[misc]
    metaclass=ABCMeta,
):
    """
    Base class for augmented `scikit-learn` estimators.

    Provides enhanced support for data frames.
    """

    #: Name assigned to an :class:`~pandas.Index` or a :class:`~pandas.Series`
    #: with the names of the features used to fit a :class:`.EstimatorDF`.
    #:
    #: See :meth:`.feature_names_in_` and
    #: :meth:`~.TransformerDF.feature_names_original_`.
    COL_FEATURE = "feature"

    @property
    def native_estimator(self) -> BaseEstimator:
        """
        The native estimator underlying this estimator.

        This can be another estimator that this estimator delegates to, otherwise the
        native estimator is ``self``.
        """
        return cast("BaseEstimator", self)

    # noinspection PyPep8Naming
    @abstractmethod
    def fit(
        self,
        X: pd.DataFrame | pd.Series,
        y: pd.Series | pd.DataFrame | None = None,
        **fit_params: Any,
    ) -> Self:
        """
        Fit this estimator using the given inputs.

        :param X: input data frame with observations as rows and features as columns
        :param y: an optional series or data frame with one or more outputs
        :param fit_params: additional keyword parameters as required by specific
            estimator implementations
        :return: ``self``
        """

    @property
    @abstractmethod
    def is_fitted(self) -> bool:
        """
        ``True`` if this object is fitted, ``False`` otherwise.
        """

    @property
    @fitted_only(not_fitted_error=AttributeError)
    def feature_names_in_(self) -> pd.Index:
        """
        The names of the features used to fit this estimator, as a pandas column index.

        :raises AttributeError: this estimator is not fitted
        """
        return self._get_features_in().rename(self.COL_FEATURE)

    @property
    @fitted_only(not_fitted_error=AttributeError)
    def output_names_(self) -> list[str] | None:
        """
        The name(s) of the output(s) this estimator was fitted to.

        ``None`` if this estimator was not fitted to any outputs.

        :raises AttributeError: this estimator is not fitted
        """
        return self._get_outputs()

    @property
    @fitted_only(not_fitted_error=AttributeError)
    def n_features_in_(self) -> int:
        """
        The number of features used to fit this estimator.

        :raises AttributeError: this estimator is not fitted
        """
        return self._get_n_features_in()

    @property
    @fitted_only(not_fitted_error=AttributeError)
    def n_outputs_(self) -> int:
        """
        The number of outputs used to fit this estimator.

        :raises AttributeError: this estimator is not fitted
        """
        return self._get_n_outputs()

    # FBT001, FBT002: the signature of scikit-learn's get_params(), which callers may
    # invoke with a positional argument
    def get_params(self, deep: bool = True) -> Mapping[str, Any]:  # noqa: FBT001, FBT002
        """
        Get the parameters for this estimator.

        :param deep: if ``True``, return the parameters for this estimator, and
            for any sub-estimators contained in this estimator
        :return: a mapping of parameter names to their values
        """
        # noinspection PyUnresolvedReferences
        return cast("Mapping[str, Any]", super().get_params(deep=deep))

    def set_params(self, **params: Any) -> Self:
        """
        Set the parameters of this estimator.

        Valid parameter keys can be obtained by calling
        :meth:`~sklearndf.EstimatorDF.get_params`.

        :param params: the estimator parameters to set
        :return: ``self``
        """
        # noinspection PyUnresolvedReferences
        return super().set_params(**params)  # type: ignore[no-any-return]

    def clone(self) -> Self:
        """
        Make an unfitted clone of this estimator.

        :return: the unfitted clone
        """
        return cast("Self", clone(self))

    @abstractmethod
    def _get_features_in(self) -> pd.Index:
        # get the input columns as a pandas Index
        pass

    def _get_n_features_in(self) -> int:
        # get the number of inputs this estimator has been fitted to
        return len(self._get_features_in())

    @abstractmethod
    def _get_outputs(self) -> list[str] | None:
        # get the output columns as a list of strings, or None if this estimator
        # was not fitted to any outputs
        pass

    def _get_n_outputs(self) -> int:
        # get the number of outputs this estimator has been fitted to
        return len(self._get_outputs() or [])

    def _repr_html_(self) -> str:
        try:
            # class HasExpressionRepr defines a _repr_html_ method; we want to
            # skip that one and call the _repr_html_ method of the superclass
            sklearn_repr_html: Callable[[], str] = super(
                HasExpressionRepr, self
            )._repr_html_
        except AttributeError:
            return super()._repr_html_()
        else:
            return sklearn_repr_html()

    def to_expression(self) -> Expression:
        """See superclass."""
        # create a dictionary with all parameters of the estimator, mapping them
        # to their default values if defined (and otherwise to Signature.empty)
        estimator_parameters = {
            name: parameter.default
            for name, parameter in inspect.signature(
                self.__init__  # type: ignore[misc]
            ).parameters.items()
        }

        def _kwarg_to_expression(name: str, value: object) -> Expression | None:
            expression = make_expression(value)

            # are we dealing with a default value?
            default_value = estimator_parameters.get(name, UNDEFINED)

            if (
                (
                    # there is a parameter with the given name
                    default_value is not UNDEFINED
                )
                and (
                    # the parameter has a default value
                    default_value != inspect.Signature.empty
                )
                and (
                    # if the value is an estimator ...
                    not isinstance(value, BaseEstimator)
                    # ... then it has the same class as the default value
                    or value.__class__ == default_value.__class__
                )
                and (
                    # both value and default value are np.nan ...
                    (is_scalar_nan(value) and is_scalar_nan(default_value))
                    or (
                        # ... or both have the same expression.
                        # We cannot compare for equality since we don't know
                        # if the classes of the values implement this.
                        # Therefore, we compare the expressions but do this last,
                        # as it might be computationally more costly in the
                        # unlikely case that the default value is a very complex
                        # object.
                        expression.eq_(make_expression(default_value))
                    )
                )
            ):
                # we can confirm the given value is the default value - no need
                # to include in the expression representation of this estimator
                return None

            # custom value: we return the expression
            return expression

        kwarg_expressions: dict[str, Expression | None] = {
            name: _kwarg_to_expression(name, value)
            for name, value in self.get_params(deep=False).items()
        }

        return Id(type(self))(
            **{
                name: expression
                for name, expression in kwarg_expressions.items()
                if expression is not None
            }
        )

    def __sklearn_is_fitted__(self) -> bool:
        """
        Check if this estimator is fitted.

        This method is used by `scikit-learn` to determine if this estimator is
        fitted.

        Delegates to the :attr:`is_fitted` property.

        :return: ``True`` if the estimator is fitted, ``False`` otherwise
        """
        return self.is_fitted


class LearnerDF(EstimatorDF, metaclass=ABCMeta):
    """
    Base class for augmented `scikit-learn` learners.

    Provides enhanced support for data frames.
    """

    # noinspection PyPep8Naming
    @abstractmethod
    def predict(
        self, X: pd.Series | pd.DataFrame, **predict_params: Any
    ) -> pd.Series | pd.DataFrame:
        """
        Predict outputs for the given inputs.

        The inputs must have the same features as the inputs used to fit
        this learner.
        The features can be provided in any order since they are identified by their
        column names.

        :param X: input data frame with observations as rows and features as columns
        :param predict_params: optional keyword parameters as required by specific
            learner implementations
        :return: predictions per observation as a series, or as a data frame in case
            of multiple outputs
        """


class SupervisedLearnerDF(LearnerDF, metaclass=ABCMeta):
    """
    Base class for augmented `scikit-learn` supervised learners.

    Provides enhanced support for data frames.
    """

    # noinspection PyPep8Naming
    @abstractmethod
    def score(
        self,
        X: pd.Series | pd.DataFrame,
        y: pd.Series | pd.DataFrame,
        sample_weight: pd.Series | None = None,
    ) -> float:
        """
        Score this learner using the given inputs and outputs.

        :param X: data frame with observations as rows and features as columns
        :param y: a series or data frame with the true outputs per observation
        :param sample_weight: optional series of scalar weights, for calculating the
            resulting score as the weighted mean of the scores for the individual
            predictions
        :return: the score
        :raises ValueError: arg ``y`` is ``None``
        :raises TypeError: arg ``sample_weight`` is neither ``None`` nor a series
        """

    @property
    def output_names_(self) -> list[str]:
        """
        The name(s) of the output(s) this supervised learner was fitted to.

        :raises sklearn.exceptions.NotFittedError: this estimator is not fitted
        :raises RuntimeError: this supervised learner was fitted without outputs
        """
        output_names = super().output_names_
        if output_names is None:
            msg = "supervised learners must be fitted to outputs"
            raise RuntimeError(msg)
        return output_names


class TransformerDF(
    TransformerMixin,  # type: ignore[misc]
    EstimatorDF,
    metaclass=ABCMeta,
):
    """
    Base class for augmented `scikit-learn` transformers.

    Provides enhanced support for data frames.
    """

    #: Name assigned to a :class:`~pandas.Series` with the original feature names
    #: before transformation.
    #:
    #: See :meth:`.feature_names_original_`.
    COL_FEATURE_ORIGINAL = "feature_original"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """
        :param args: transformer parameters
        :param kwargs: transformer keyword parameters
        """  # noqa: D205
        super().__init__(*args, **kwargs)
        self._features_original: pd.Series | None = None

    @property
    @fitted_only(not_fitted_error=AttributeError)
    def feature_names_original_(self) -> pd.Series:
        # noinspection GrazieInspection
        """
        A pandas series, mapping the output features to the original input features.

        The index of the resulting series consists of the names of the output features;
        the corresponding values are the names of the original input features.

        :raises AttributeError: this transformer is not fitted
        """
        if self._features_original is None:
            self._features_original = (
                self._get_features_original()
                .rename(TransformerDF.COL_FEATURE_ORIGINAL)
                .rename_axis(index=EstimatorDF.COL_FEATURE)
            )
        return self._features_original

    @property
    @fitted_only(not_fitted_error=AttributeError)
    def feature_names_out_(self) -> pd.Index:
        """
        The names of the features produced by this transformer, as a pandas index.

        :raises AttributeError: this transformer is not fitted
        """
        return self._get_features_out().rename(EstimatorDF.COL_FEATURE)

    # noinspection PyPep8Naming
    @abstractmethod
    def transform(self, X: pd.Series | pd.DataFrame) -> pd.DataFrame:
        """
        Transform the given inputs.

        The inputs must have the same features as the inputs used to fit
        this transformer.
        The features can be provided in any order since they are identified by their
        column names.

        :param X: input data frame with observations as rows and features as columns
        :return: the transformed inputs
        """

    # noinspection PyPep8Naming
    def fit_transform(
        self,
        X: pd.Series | pd.DataFrame,
        y: pd.Series | pd.DataFrame | None = None,
        **fit_params: Any,
    ) -> pd.DataFrame:
        """
        Fit this transformer using the given inputs, then transform the inputs.

        :param X: input data frame with observations as rows and features as columns
        :param y: an optional series or data frame with one or more outputs
        :param fit_params: additional keyword parameters as required by specific
            transformer implementations
        :return: the transformed inputs
        """
        return self.fit(X, y, **fit_params).transform(X)

    # noinspection PyPep8Naming
    @abstractmethod
    def inverse_transform(self, X: pd.Series | pd.DataFrame) -> pd.DataFrame:
        """
        Inverse-transform the given inputs.

        The inputs must have the same features as the inputs used to fit
        this transformer.
        The features can be provided in any order since they are identified by their
        column names.

        :param X: input data frame with observations as rows and features as columns
        :return: the reverse-transformed inputs
        """

    @abstractmethod
    def _get_features_original(self) -> pd.Series:
        # return a mapping from this transformer's output columns to the original
        # columns as a series
        pass

    def _get_features_out(self) -> pd.Index:
        # return a pandas index with this transformer's output columns
        # default behaviour: get index returned by feature_names_original_
        return self._get_features_original().index


class RegressorDF(
    RegressorMixin,  # type: ignore[misc]
    SupervisedLearnerDF,
    metaclass=ABCMeta,
):
    """
    Base class for augmented `scikit-learn` regressors.

    Provides enhanced support for data frames.
    """

    # noinspection PyPep8Naming
    @abstractmethod
    def score(
        self,
        X: pd.Series | pd.DataFrame,
        y: pd.Series | pd.DataFrame,
        sample_weight: pd.Series | None = None,
    ) -> float:
        """See :meth:`.SupervisedLearnerDF.score`."""

    # we cannot get the docstring via the @inheritdoc mechanism because
    # RegressorMixin precedes SupervisedLearnerDF in the MRO
    score.__doc__ = SupervisedLearnerDF.score.__doc__


class ClassifierDF(
    ClassifierMixin,  # type: ignore[misc]
    SupervisedLearnerDF,
    metaclass=ABCMeta,
):
    """
    Base class for augmented `scikit-learn` classifiers.

    Provides enhanced support for data frames.
    """

    @property
    @fitted_only(not_fitted_error=AttributeError)
    def classes_(self) -> npt.NDArray[Any] | list[npt.NDArray[Any]]:
        """
        The classes predicted by this classifier.

        A numpy array of class labels for single-output problems, or a list of such
        arrays for multi-output problems.

        :raises AttributeError: this classifier is not fitted
        """
        return self._get_classes()

    # noinspection PyPep8Naming
    @abstractmethod
    def predict_proba(
        self, X: pd.Series | pd.DataFrame, **predict_params: Any
    ) -> pd.DataFrame | list[pd.DataFrame]:
        """
        Predict class probabilities for the given inputs.

        The inputs must have the same features as the inputs used to fit
        this learner.
        The features can be provided in any order since they are identified by their
        column names.

        :param X: input data frame with observations as rows and features as columns
        :param predict_params: optional keyword parameters as required by specific
            learner implementations
        :return: a data frame with observations as rows and classes as columns, and
            values as probabilities per observation and class; for multi-output
            classifiers, a list of one observation/class data frames per output
        """

    # noinspection PyPep8Naming
    @abstractmethod
    def predict_log_proba(
        self, X: pd.Series | pd.DataFrame, **predict_params: Any
    ) -> pd.DataFrame | list[pd.DataFrame]:
        """
        Predict class log-probabilities for the given inputs.

        The inputs must have the same features as the inputs used to fit
        this learner.
        The features can be provided in any order since they are identified by their
        column names.

        :param X: input data frame with observations as rows and features as columns
        :param predict_params: optional keyword parameters as required by specific
            learner implementations
        :return: a data frame with observations as rows and classes as columns, and
            values as log-probabilities per observation and class; for multi-output
            classifiers, a list of one observation/class data frames per output
        """

    # noinspection PyPep8Naming
    @abstractmethod
    def decision_function(
        self, X: pd.Series | pd.DataFrame, **predict_params: Any
    ) -> pd.Series | pd.DataFrame:
        """
        Compute the decision function for the given inputs.

        The inputs must have the same features as the inputs used to fit
        this learner.
        The features can be provided in any order since they are identified by their
        column names.

        :param X: input data frame with observations as rows and features as columns
        :param predict_params: optional keyword parameters as required by specific
            learner implementations
        :return: a data frame with observations as rows and classes as columns, and
            values as the raw values predicted per observation and class;
            for multi-output classifiers, a list of one observation/class data frames
            per output
        """

    # noinspection PyPep8Naming
    @abstractmethod
    def score(
        self,
        X: pd.Series | pd.DataFrame,
        y: pd.Series | pd.DataFrame,
        sample_weight: pd.Series | None = None,
    ) -> float:
        """See :meth:`.SupervisedLearnerDF.score`."""

    # we cannot get the docstring via the @inheritdoc mechanism because
    # ClassifierMixin precedes SupervisedLearnerDF in the MRO
    score.__doc__ = SupervisedLearnerDF.score.__doc__

    @abstractmethod
    def _get_classes(self) -> npt.NDArray[Any] | list[npt.NDArray[Any]]:
        pass


class ClusterDF(
    ClusterMixin,  # type: ignore[misc]
    LearnerDF,
    metaclass=ABCMeta,
):
    """
    Base class for augmented `scikit-learn` clusterers.

    Provides enhanced support for data frames.
    """

    @property
    @fitted_only(not_fitted_error=AttributeError)
    def labels_(self) -> pd.Series:
        # noinspection GrazieInspection
        """
        A pandas series, mapping the index of the input data frame to cluster labels.

        :raises AttributeError: this clusterer is not fitted
        """
        return self._get_labels()

    # noinspection PyPep8Naming
    @abstractmethod
    def fit_predict(
        self,
        X: pd.Series | pd.DataFrame,
        y: pd.Series | pd.DataFrame | None = None,
        **fit_predict_params: Any,
    ) -> pd.Series | pd.DataFrame:
        """
        Fit this clusterer using the given inputs, then predict the cluster labels.

        :param X: data frame with observations as rows and features as columns
        :param y: a series or data frame with one or more outputs per observation
        :param fit_predict_params: optional keyword parameters as required by specific
            clusterer implementations
        :return: predicted cluster labels for all observations as a series,
            or as a data frame in case of multiple outputs
        """

    @abstractmethod
    def _get_labels(self) -> pd.Series:
        pass
