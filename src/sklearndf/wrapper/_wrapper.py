# Copyright (C) 2019-2026 Boston Consulting Group

"""
Wrappers around native `scikit-learn` estimators.

`sklearndf` wrappers accept and return data frames (while `scikit-learn` transformers
usually return a numpy arrays, and may not accept data frames as input).
Otherwise, the wrappers are designed to precisely mirror the API and behavior of the
native estimators they wrap.

The wrappers also implement the additional column attributes introduced by `sklearndf`,
:attr:`~sklearndf.EstimatorDF.feature_names_in_`,
:attr:`~sklearndf.TransformerDF.feature_names_out_`, and
:attr:`~sklearndf.TransformerDF.feature_names_original_`.
"""

from __future__ import annotations

import inspect
import logging
import re
import warnings
from abc import ABCMeta
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import update_wrapper
from typing import TYPE_CHECKING, Any, Literal, Self, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import sklearn.utils.metaestimators as sklearn_meta
from pytools.api import inheritdoc, public_module_prefix
from scipy import sparse
from sklearn.base import (
    BaseEstimator,
    ClassifierMixin,
    ClusterMixin,
    MetaEstimatorMixin,
    RegressorMixin,
    TransformerMixin,
)
from sklearn.exceptions import NotFittedError

from ._missing import MissingEstimator
from sklearndf import (
    ClassifierDF,
    ClusterDF,
    EstimatorDF,
    LearnerDF,
    RegressorDF,
    SupervisedLearnerDF,
    TransformerDF,
    __sklearn_1_6__,
    __sklearn_version__,
)
from sklearndf._util import sparse_frame_from_spmatrix

if TYPE_CHECKING:
    from pandas.api.extensions import ExtensionArray

if __sklearn_version__ >= __sklearn_1_6__:
    # TC002: imported at runtime, not only under TYPE_CHECKING, because every DF
    # estimator inherits __sklearn_tags__, so typing.get_type_hints() must resolve
    # its annotation without pytools' import hook (e.g. for beartype, typeguard or
    # pydantic); as in sklearndf.pipeline.wrapper
    from sklearn.utils import Tags  # noqa: TC002

log = logging.getLogger(__name__)

__all__ = [
    "BaseLearner",
    "ClassifierWrapperDF",
    "ClusterWrapperDF",
    "EstimatorWrapperDF",
    "EstimatorWrapperDFMeta",
    "LearnerWrapperDF",
    "MetaEstimatorWrapperDF",
    "RegressorWrapperDF",
    "SupervisedLearnerWrapperDF",
    "TransformerWrapperDF",
]


#
# type aliases
#

#: A learner that a meta-estimator can delegate to: a native scikit-learn regressor or
#: classifier, or a DF wrapper of one.
type BaseLearner = (
    RegressorMixin
    | ClassifierMixin
    | EstimatorWrapperDF[RegressorMixin]
    | EstimatorWrapperDF[ClassifierMixin]
)


#
# base wrapper classes
#


class EstimatorWrapperDFMeta[T_NativeEstimator: BaseEstimator](ABCMeta):
    """
    Metaclass of DF wrappers.

    Provides a reference to the type of the wrapped native estimator.
    """

    #: the native class wrapped by the DF wrapper class
    __wrapped__: type[T_NativeEstimator]

    def __new__(
        mcs: type[EstimatorWrapperDFMeta[T_NativeEstimator]],
        name: str,
        bases: tuple[type, ...],
        namespace: dict[str, Any],
        native: T_NativeEstimator | None = None,
        **kwargs: Any,
    ) -> EstimatorWrapperDFMeta[T_NativeEstimator]:
        if native in bases:
            msg = (
                f"wrapper class {name} must not state native class "
                f"{native.__name__} as a base class"
            )
            raise TypeError(msg)

        # This metaclass is generic, so its own __dict__ holds its type parameters as
        # __type_params__, which hides the __type_params__ descriptor of type for
        # every class it creates: a class without type parameters of its own would
        # report those of its nearest generic base class. A class declared with type
        # parameters already has them in its namespace; give every other class an
        # empty tuple, as type does.
        namespace = {"__type_params__": (), **namespace}

        # noinspection PyArgumentList,PyTypeChecker
        cls: EstimatorWrapperDFMeta[T_NativeEstimator] = super().__new__(
            mcs, name, bases, namespace, **kwargs
        )

        if native is None:
            return cls

        wrapper_cls = cast("type[EstimatorWrapperDF[T_NativeEstimator]]", cls)

        if not issubclass(native, wrapper_cls.__native_base_class__):
            msg = (
                f"native class {native.__name__} "
                f"cannot be used with wrapper class {wrapper_cls.__name__} "
                f"because it does not implement "
                f"{wrapper_cls.__native_base_class__.__name__}"
            )
            raise TypeError(msg)

        wrapper_cls.__wrapped__ = native
        wrapper_cls.__signature__ = inspect.signature(native)
        wrapper_init = _make_init(wrapper_cls)
        wrapper_init.__signature__ = inspect.signature(native.__init__)  # type: ignore[attr-defined]
        wrapper_cls.__init__ = wrapper_init  # type: ignore[method-assign]
        wrapper_module = namespace["__module__"]

        _mirror_attributes(
            wrapper_class=wrapper_cls,
            native_estimator=native,
            wrapper_module=wrapper_module,
        )
        # adopt the initializer signature of the wrapped sklearn estimator
        _update_wrapper(
            wrapper=wrapper_init,
            wrapped=native.__init__,
            wrapper_module=wrapper_module,
            wrapper_parent=name,
        )
        # adopt the class docstring of the wrapped sklearn estimator
        _update_class_docstring(
            df_estimator_type=wrapper_cls,
            sklearn_native_estimator_type=native,
        )

        return wrapper_cls

    @property
    def native_estimator_type(cls) -> type[T_NativeEstimator]:
        """
        The type of native estimator that instances of this wrapper class delegate to.
        """
        return cls.__wrapped__


def _make_init(cls: type) -> Callable[..., None]:
    # the function becomes the __init__ method of the wrapper class, and must be named
    # accordingly
    def __init__(self: type, *args: Any, **kwargs: Any) -> None:  # noqa: N807
        """"""  # noqa: D419 (empty, so that the docs do not inherit a docstring)
        cast("EstimatorWrapperDF", super(cls, self)).__init__(  # type: ignore[misc, type-arg]
            *args, **kwargs
        )

    return __init__


@inheritdoc(match="See superclass.")
class EstimatorWrapperDF[T_NativeEstimator: BaseEstimator](
    EstimatorDF, metaclass=EstimatorWrapperDFMeta
):
    """
    Base class of DF wrappers for native estimators.

    The native estimators conform with the `scikit-learn` API.
    """

    __native_base_class__ = BaseEstimator
    __ARG_FITTED_DELEGATE_CONTEXT = "__EstimatorWrapperDF_fitted"

    #: The native estimator that this wrapper delegates to.
    _native_estimator: T_NativeEstimator

    #: The input feature names recorded when the estimator was fitted, or
    #:  ``None`` if the estimator is not fitted yet.
    _features_in: pd.Index | None

    #: The name(s) of the output(s) this estimator was fitted to, or ``None`` if this
    #: estimator was not fitted to any outputs.
    _outputs: list[str] | None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """
        :param args: positional arguments to use when initializing a new delegate
            estimator
        :param kwargs: keyword arguments to use when initializing a new delegate
            estimator
        """  # noqa: D205
        super().__init__()
        self._features_in: pd.Index | None = None
        self._outputs: list[str] | None = None

        # check if a fitted estimator was passed by class method is_fitted
        fitted_delegate_context = cast(
            "tuple[T_NativeEstimator, pd.Index, list[str] | None] | None",
            kwargs.get(EstimatorWrapperDF.__ARG_FITTED_DELEGATE_CONTEXT),
        )

        _native_estimator: T_NativeEstimator

        if fitted_delegate_context is None:
            # create a new delegate estimator with the given parameters
            # noinspection PyProtectedMember
            _native_estimator = type(self).__wrapped__(*args, **kwargs)
            self._reset_fit()
        else:
            (
                _native_estimator,
                self._features_in,
                self._outputs,
            ) = fitted_delegate_context

        self._native_estimator = _native_estimator

        self._validate_delegate_estimator()

    # ARG004: __new__ receives the arguments of the constructor call, which are used
    # by __init__
    def __new__(cls, *args: Any, **kwargs: Any) -> Self:  # noqa: ARG004
        if not hasattr(cls, "__wrapped__"):
            msg = (
                f"cannot instantiate wrapper class {cls.__name__}: "
                "need to specify class argument 'native' in class definition"
            )
            raise TypeError(msg)
        return cast("Self", super().__new__(cls))

    @property
    def is_fitted(self) -> bool:
        """See superclass."""
        return self._features_in is not None

    @property
    def native_estimator(self) -> T_NativeEstimator:
        """
        The native estimator that this wrapper delegates to.
        """
        return self._native_estimator

    @property
    def feature_names_in_(self) -> pd.Index:
        """See superclass."""
        return self._check_feature_names_in(
            super().feature_names_in_, warning_stacklevel=2
        )

    @property
    def n_features_in_(self) -> int:
        """See superclass."""
        return self._check_n_features_in(super().n_features_in_, warning_stacklevel=2)

    def _check_feature_names_in(
        self, wrapper_feature_names_in: pd.Index, *, warning_stacklevel: int
    ) -> pd.Index:
        # Check that the given feature names are the same as the ingoing feature names
        # recorded by the native estimator, if present. Issue a warning if the feature
        # names differ.
        # Return the same feature names that were passed to this method.

        # noinspection PyBroadException
        try:
            feature_names_in_native = self.native_estimator.feature_names_in_
        # BLE001: if the native estimator cannot provide its feature names for any
        # reason, there is nothing to check
        except Exception:  # noqa: BLE001
            return wrapper_feature_names_in

        if not np.array_equal(wrapper_feature_names_in.values, feature_names_in_native):
            warnings.warn(
                "conflicting input feature names: "
                "the input feature names recorded by this estimator are "
                f"{wrapper_feature_names_in}, but the input feature names recorded by "
                f"the wrapped native estimator are {feature_names_in_native}",
                stacklevel=warning_stacklevel + 1,
            )
        return wrapper_feature_names_in

    def _check_n_features_in(
        self, wrapper_n_features: int, *, warning_stacklevel: int
    ) -> int:
        # Check that the given number of features is the same as the number of features
        # recorded by the native estimator, if present. Issue a warning if the number of
        # features differ.
        # Return the same number of features that were passed to this method.

        # noinspection PyBroadException
        try:
            n_features_native = self.native_estimator.n_features_in_
        # BLE001: if the native estimator cannot provide its number of features for any
        # reason, there is nothing to check
        except Exception:  # noqa: BLE001
            return wrapper_n_features

        if wrapper_n_features != n_features_native:
            warnings.warn(
                "conflicting number of features: "
                "the number of features recorded by this estimator is "
                f"{wrapper_n_features}, but the number of features recorded by "
                f"the wrapped native estimator is {n_features_native}",
                stacklevel=warning_stacklevel + 1,
            )
        return wrapper_n_features

    @property
    def _estimator_type(self) -> str | None:
        try:
            # SLF001: scikit-learn's estimator type is a private attribute
            return cast("str", self.native_estimator._estimator_type)  # noqa: SLF001
        except AttributeError:
            return None

    if __sklearn_version__ >= __sklearn_1_6__:

        def __sklearn_tags__(self) -> Tags:
            return self.native_estimator.__sklearn_tags__()

    @classmethod
    def from_fitted(
        cls,
        estimator: T_NativeEstimator,
        features_in: pd.Index,
        output_names: list[str] | None = None,
    ) -> Self:
        """
        Make a new DF estimator that delegates to a given, fitted native estimator.

        :param estimator: the fitted native estimator to use as the delegate
        :param features_in: the column names of X used for fitting the estimator
        :param output_names: the number of outputs in y used for fitting the estimator
        :return: the wrapped data frame estimator
        """
        return cls(
            **{
                EstimatorWrapperDF.__ARG_FITTED_DELEGATE_CONTEXT: (
                    estimator,
                    features_in,
                    output_names,
                )
            }
        )

    # FBT001, FBT002: the signature of scikit-learn's get_params(), which callers may
    # invoke with a positional argument
    def get_params(self, deep: bool = True) -> Mapping[str, Any]:  # noqa: FBT001, FBT002
        """See superclass."""
        return cast("Mapping[str, Any]", self._native_estimator.get_params(deep=deep))

    def set_params(self, **params: Any) -> Self:
        """See superclass."""
        self._native_estimator.set_params(**params)
        return self

    # noinspection PyPep8Naming
    def fit(
        self,
        X: pd.DataFrame | pd.Series,
        y: pd.Series | pd.DataFrame | None = None,
        **fit_params: Any,
    ) -> Self:
        """See superclass."""
        self._reset_fit()

        try:
            X, y = self._validate_parameter_types(X, y)
            self._fit(X, y, **fit_params)
            self._post_fit(X, y, **fit_params)

        except Exception as cause:
            self._reset_fit()
            raise self._make_verbose_exception(self.fit.__name__, cause) from cause

        return self

    def _validate_delegate_estimator(self) -> None:
        # Called as the last step of the estimator wrapper's constructor.
        # No validation required by default; to be overloaded as needed.
        pass

    def _get_features_in(self) -> pd.Index:
        # NotFittedError is a subclass of AttributeError: if this method were called
        # from a public property not guarded by @fitted_only, the error would be
        # swallowed, and EstimatorWrapperDF.__getattr__ would look up the property's
        # name on the native estimator instead
        if self._features_in is None:
            msg = f"{type(self).__name__} is not fitted"
            raise NotFittedError(msg)
        return self._features_in

    def _get_outputs(self) -> list[str] | None:
        return self._outputs

    def _reset_fit(self) -> None:
        self._features_in = None
        self._outputs = None

    # noinspection PyPep8Naming
    def _fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | pd.DataFrame | None,
        **fit_params: Any,
    ) -> T_NativeEstimator:
        # noinspection PyUnresolvedReferences
        return cast(
            "T_NativeEstimator",
            self._native_estimator.fit(
                self._prepare_X_for_delegate(X),
                self._prepare_y_for_delegate(y),
                **fit_params,
            ),
        )

    # noinspection PyPep8Naming,PyUnusedLocal
    # ARG002: the fit parameters are not needed here, but by overriding methods
    def _post_fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | pd.DataFrame | None = None,
        **fit_params: Any,  # noqa: ARG002
    ) -> None:
        self._features_in = X.columns.rename(self.COL_FEATURE)
        if y is None:
            self._outputs = None
        elif isinstance(y, pd.Series):
            self._outputs = [str(y.name)]
        else:
            self._outputs = y.columns.tolist()

    # noinspection PyPep8Naming
    def _validate_parameter_types[T_Target: pd.Series | pd.DataFrame | None](
        self,
        X: pd.Series | pd.DataFrame,
        y: T_Target,
        *,
        expected_columns: pd.Index | None = None,
    ) -> tuple[pd.DataFrame, T_Target]:
        # Check that the X and y parameters are valid data frames and series,
        # and return X as a data frame and y as a series or data frame.
        #
        # If X is a series, convert it to a data frame with a single column.
        #
        # If expected_columns is not None, check that the columns of X match
        # the expected columns.

        if isinstance(X, pd.Series):
            if X.name is None:
                msg = "the name of the series passed as arg X must not be None"
                raise ValueError(msg)
            X = X.to_frame()
        elif not isinstance(X, pd.DataFrame):
            msg = "arg X must be a DataFrame or a Series"
            raise TypeError(msg)

        if self.is_fitted:
            EstimatorWrapperDF._verify_df(
                df_name="arg X",
                df=X,
                expected_columns=(
                    self.feature_names_in_
                    if expected_columns is None
                    else expected_columns
                ),
            )

        if y is not None and not isinstance(y, (pd.Series, pd.DataFrame)):
            msg = "arg y must be None, or a pandas series or data frame"
            raise TypeError(msg)

        return X, y

    @staticmethod
    def _verify_df(
        df_name: str,
        df: pd.DataFrame,
        expected_columns: pd.Index,
        expected_index: pd.Index | None = None,
    ) -> None:
        def _verify_labels(axis: str, actual: pd.Index, expected: pd.Index) -> None:
            missing_columns = expected.difference(actual)
            extra_columns = actual.difference(expected)
            error_detail: list[str] = []

            # check that we have the expected number of columns
            if len(actual) != len(expected):
                error_detail.append(
                    f"expected {len(expected)} elements but got {len(actual)}"
                )

            # check that all the expected columns are in place
            if len(missing_columns) > 0:
                error_detail.append(
                    f"missing elements: "
                    f"{', '.join(str(item) for item in missing_columns)}"
                )

            # check that there are no unexpected columns
            if len(extra_columns) > 0:
                error_detail.append(
                    f"extra elements: {', '.join(str(item) for item in extra_columns)}"
                )

            # raise an exception if we have encountered any errors
            if error_detail:
                msg = (
                    f"{df_name} data frame does not have expected {axis} index "
                    f"({'; '.join(error_detail)})"
                )
                raise ValueError(msg)

        _verify_labels(axis="column", actual=df.columns, expected=expected_columns)
        if expected_index is not None:
            _verify_labels(axis="row", actual=df.index, expected=expected_index)

    def _validate_delegate_attribute(self, attribute_name: str) -> None:
        if not hasattr(self.native_estimator, attribute_name):
            msg = (
                f"delegate estimator of type {type(self.native_estimator).__name__} "
                f"does not have attribute {attribute_name}"
            )
            raise AttributeError(msg)

    # noinspection PyPep8Naming
    def _prepare_X_for_delegate(
        self, X: pd.DataFrame
    ) -> pd.DataFrame | npt.NDArray[Any] | sparse.csr_matrix:
        # convert X before passing it to the delegate estimator
        return self._adjust_X_type_for_delegate(self._adjust_X_columns_for_delegate(X))

    def _prepare_y_for_delegate(
        self, y: pd.Series | pd.DataFrame | None
    ) -> (
        pd.Series
        | pd.DataFrame
        | npt.NDArray[Any]
        | ExtensionArray
        | sparse.csr_matrix
        | None
    ):
        return self._adjust_y_type_for_delegate(y)

    # noinspection PyPep8Naming
    def _adjust_X_columns_for_delegate(self, X: pd.DataFrame) -> pd.DataFrame:
        # make sure columns of X are aligned with frame used to fit this estimator

        if not self.is_fitted:
            # return X unchanged if estimator is not fitted yet
            return X

        features_in = self._get_features_in()
        if X.columns.is_(features_in) or X.columns.equals(features_in):
            # pass X on as is: reindexing would copy X under pandas < 3
            return X
        return X.reindex(columns=features_in)

    # noinspection PyPep8Naming
    def _adjust_X_type_for_delegate(
        self, X: pd.DataFrame
    ) -> pd.DataFrame | npt.NDArray[Any] | sparse.csr_matrix:
        # Convert X before passing it to the delegate estimator.
        # By default, does nothing, but can be overridden.
        return X

    def _adjust_y_type_for_delegate(
        self, y: pd.Series | pd.DataFrame | None
    ) -> (
        pd.Series
        | pd.DataFrame
        | npt.NDArray[Any]
        | ExtensionArray
        | sparse.csr_matrix
        | None
    ):
        # convert y before passing it to the delegate estimator
        return y

    def _make_verbose_exception(self, method: str, cause: Exception) -> Exception:
        verbose_message = f"{type(self).__name__}.{method}: {cause}"
        # noinspection PyBroadException
        try:
            return type(cause)(verbose_message)
        # BLE001: the constructor of the exception type may require other arguments
        except Exception:  # noqa: BLE001
            return RuntimeError(verbose_message)

    def __dir__(self) -> Iterable[str]:
        # include non-private attributes of delegate estimator in directory
        return {
            *super().__dir__(),
            *(
                attr
                for attr in self._native_estimator.__dir__()
                if not attr.startswith("_")
            ),
        }

    # ANN401: returns attributes of the native estimator, which can be of any type
    def __getattr__(self, name: str) -> Any:  # noqa: ANN401
        # This method is only called if the attribute name is not found in the
        # instance's dictionary, and __getattribute__() has raised an AttributeError.

        # For public attributes, try to get the attribute from the delegate
        # estimator.
        if not name.startswith("_"):
            try:
                return getattr(self._native_estimator, name)
            except AttributeError:
                pass

        # For private attributes, and public attributes that the delegate estimator
        # does not have either: raise the AttributeError of this wrapper object
        return self.__getattribute__(name)

    def __setattr__(self, name: str, value: object) -> None:
        # This method is called whenever an attribute assignment is attempted.

        # For private attributes, set the attribute in this wrapper object.
        if name.startswith("_"):
            super().__setattr__(name, value)
        else:
            # For public attributes, set the attribute in this wrapper object only
            # if it is already defined. Otherwise, set the attribute in the delegate
            # estimator.

            try:
                self.__getattribute__(name)
            except AttributeError:
                # The attribute is not defined in this wrapper object, so set it in
                # the delegate estimator.
                setattr(self._native_estimator, name, value)
            else:
                # The attribute is defined in this wrapper object, so set it here.
                super().__setattr__(name, value)


@inheritdoc(match="See superclass.")
class TransformerWrapperDF[T_NativeTransformer: TransformerMixin](
    TransformerDF,
    EstimatorWrapperDF[T_NativeTransformer],
    metaclass=ABCMeta,
):
    """
    Base class of DF wrappers for native transformers.

    The native transformers conform with the `scikit-learn` API.
    """

    __native_base_class__ = TransformerMixin

    @property
    def feature_names_out_(self) -> pd.Index:
        """See superclass."""
        return self._check_feature_names_out(
            super().feature_names_out_, warning_stacklevel=2
        )

    @property
    def feature_names_original_(self) -> pd.Series:
        """See superclass."""
        feature_names_original_ = super().feature_names_original_
        self._check_feature_names_out(
            feature_names_original_.index, warning_stacklevel=2
        )
        return feature_names_original_

    # noinspection PyPep8Naming
    def transform(self, X: pd.Series | pd.DataFrame) -> pd.DataFrame:
        """See superclass."""
        X, _ = self._validate_parameter_types(X, None)

        transformed = self._transform(X)

        return self._transformed_to_df(
            transformed=transformed, index=X.index, columns=self.feature_names_out_
        )

    # noinspection PyPep8Naming
    def fit_transform(
        self,
        X: pd.Series | pd.DataFrame,
        y: pd.Series | pd.DataFrame | None = None,
        **fit_params: Any,
    ) -> pd.DataFrame:
        """See superclass."""
        self._reset_fit()

        try:
            X, y = self._validate_parameter_types(X, y)
            transformed = self._fit_transform(X, y, **fit_params)
            self._post_fit(X, y, **fit_params)

        except Exception as cause:
            self._reset_fit()
            raise self._make_verbose_exception(
                self.fit_transform.__name__, cause
            ) from cause

        return self._transformed_to_df(
            transformed=transformed, index=X.index, columns=self.feature_names_out_
        )

    # noinspection PyPep8Naming
    def inverse_transform(self, X: pd.Series | pd.DataFrame) -> pd.DataFrame:
        """See superclass."""
        X, _ = self._validate_parameter_types(
            X, None, expected_columns=self.feature_names_out_
        )

        transformed = self._inverse_transform(X)

        return self._transformed_to_df(
            transformed=transformed, index=X.index, columns=self.feature_names_in_
        )

    def _check_feature_names_out(
        self, wrapper_feature_names_out: pd.Index, *, warning_stacklevel: int
    ) -> pd.Index:
        # noinspection PyBroadException
        try:
            native_feature_names_out = self.native_estimator.get_feature_names_out(
                self._get_features_in().values
            )
        # BLE001: if the native estimator cannot provide its output feature names for
        # any reason, there is nothing to check
        except Exception:  # noqa: BLE001
            return wrapper_feature_names_out
        if not np.all(native_feature_names_out == wrapper_feature_names_out):
            warnings.warn(
                "conflicting output feature names: "
                "the output feature names recorded by this transformer are "
                f"{wrapper_feature_names_out} but the input feature names recorded "
                f"by the wrapped native transformer are {native_feature_names_out}",
                stacklevel=warning_stacklevel + 1,
            )
        return wrapper_feature_names_out

    def _reset_fit(self) -> None:
        try:
            # noinspection PyProtectedMember
            super()._reset_fit()
        finally:
            self._features_original = None

    # noinspection PyPep8Naming
    def _prepare_X_for_delegate(
        self, X: pd.DataFrame, *, inverse: bool = False
    ) -> pd.DataFrame | npt.NDArray[Any] | sparse.csr_matrix:
        x_adjusted = self._adjust_X_columns_for_delegate(X, inverse=inverse)
        if inverse:
            # when doing an inverse transform, we need X as a numpy array
            return x_adjusted.to_numpy()
        return self._adjust_X_type_for_delegate(x_adjusted)

    # noinspection PyPep8Naming
    def _adjust_X_columns_for_delegate(
        self, X: pd.DataFrame, *, inverse: bool | None = None
    ) -> pd.DataFrame:
        if inverse:
            # when converting X for an inverse transform, ensure the data frame is
            # aligned with the output features, and convert the data frame to a
            # numpy array
            features_out = self.feature_names_out_
            if X.columns.is_(features_out) or X.columns.equals(features_out):
                # pass X on as is: reindexing would copy X under pandas < 3
                return X
            return X.reindex(columns=features_out)
        return super()._adjust_X_columns_for_delegate(X)

    @staticmethod
    def _transformed_to_df(
        transformed: pd.DataFrame | npt.NDArray[Any] | sparse.spmatrix,
        index: pd.Index,
        columns: pd.Index,
    ) -> pd.DataFrame:
        if isinstance(transformed, pd.DataFrame):
            if transformed.columns.name != EstimatorDF.COL_FEATURE:
                transformed = transformed.rename_axis(columns=EstimatorDF.COL_FEATURE)
            # noinspection PyProtectedMember
            TransformerWrapperDF._verify_df(
                df_name="transformed",
                df=transformed,
                expected_columns=columns,
                expected_index=index,
            )
            return transformed
        if isinstance(transformed, sparse.spmatrix):
            return sparse_frame_from_spmatrix(transformed, index=index, columns=columns)
        return pd.DataFrame(data=transformed, index=index, columns=columns)

    # noinspection PyPep8Naming
    def _transform(
        self, X: pd.DataFrame
    ) -> npt.NDArray[Any] | sparse.csr_matrix | pd.DataFrame:
        return cast(
            "npt.NDArray[Any] | sparse.csr_matrix | pd.DataFrame",
            self.native_estimator.transform(self._prepare_X_for_delegate(X)),
        )

    # noinspection PyPep8Naming
    def _fit_transform(
        self, X: pd.DataFrame, y: pd.Series | pd.DataFrame | None, **fit_params: Any
    ) -> npt.NDArray[Any] | sparse.csr_matrix | pd.DataFrame:
        return cast(
            "npt.NDArray[Any] | sparse.csr_matrix | pd.DataFrame",
            self.native_estimator.fit_transform(
                self._prepare_X_for_delegate(X),
                self._prepare_y_for_delegate(y),
                **fit_params,
            ),
        )

    # noinspection PyPep8Naming
    def _inverse_transform(self, X: pd.DataFrame) -> npt.NDArray[Any]:
        try:
            inverse_transform_fn = cast(
                "Callable[[npt.NDArray[Any]], npt.NDArray[Any]]",
                self.native_estimator.inverse_transform,
            )
        except AttributeError:
            msg = f"{type(self).__name__} does not implement method inverse_transform()"
            raise NotImplementedError(msg) from None

        # when doing an inverse transform, we need X as a numpy array
        return inverse_transform_fn(
            self._adjust_X_columns_for_delegate(X, inverse=True).to_numpy()
        )


@inheritdoc(match="See superclass.")
class LearnerWrapperDF[
    T_NativeLearner: RegressorMixin | ClassifierMixin | ClusterMixin
](
    LearnerDF,
    EstimatorWrapperDF[T_NativeLearner],
):
    """
    Base class of DF wrappers for native learners.

    The native learners conform with the `scikit-learn` API.

    Learners in `scikit-learn` typically are regressors, classifiers, or clusterers.
    """

    #: Name of :class:`~pandas.Series` objects containing the predictions of
    #: single-output learners.
    #:
    #: See :meth:`~.LearnerDF.predict`.
    COL_PREDICTION = "prediction"

    # noinspection PyPep8Naming
    def predict(
        self, X: pd.Series | pd.DataFrame, **predict_params: Any
    ) -> pd.Series | pd.DataFrame:
        """See superclass."""
        X, _ = self._validate_parameter_types(X, None)

        # noinspection PyUnresolvedReferences
        return self._prediction_to_series_or_frame(
            X,
            self.native_estimator.predict(
                self._prepare_X_for_delegate(X), **predict_params
            ),
        )

    # noinspection PyPep8Naming
    def _prediction_to_series_or_frame(
        self, X: pd.DataFrame, y: npt.NDArray[Any] | pd.Series | pd.DataFrame
    ) -> pd.Series | pd.DataFrame:
        if len(y) != len(X):
            msg = (
                f"length of prediction ({len(y)}) does not match length of X ({len(X)})"
            )
            raise ValueError(msg)

        outputs = self._prediction_output_names(y)

        if isinstance(y, pd.Series):
            return y.rename(outputs[0])
        if isinstance(y, pd.DataFrame):
            return y.set_axis(outputs, axis=1)
        if isinstance(y, np.ndarray):
            # predictions are usually provided as a numpy array the same length as X,
            # with 1 or 2 dimensions as validated above
            if y.ndim == 1:
                # single-output predictions yield a numpy array of shape (n_samples)
                return pd.Series(data=y, name=outputs[0], index=X.index)
            # multi-output predictions yield a numpy array of shape (n_samples,
            # n_outputs)
            return pd.DataFrame(data=y, columns=outputs, index=X.index)
        msg = f"unexpected data type returned as prediction: {type(y).__name__}"
        raise TypeError(msg)

    def _prediction_output_names(
        self, y: npt.NDArray[Any] | pd.Series | pd.DataFrame
    ) -> list[str]:
        # get the names of the outputs of a prediction, and validate the number of
        # outputs of the prediction against the number of outputs seen in fit()
        outputs: list[str] | None = self._get_outputs()

        if y.ndim == 1:
            if outputs is None:
                # in case predict() was called without first calling fit(),
                # no outputs are known, so we use the default output name
                return [self.COL_PREDICTION]
            if len(outputs) != 1:
                msg = f"expected {len(outputs)} predictions, but got 1 prediction"
                raise ValueError(msg)
            return outputs

        # PLR2004: a two-dimensional prediction has one column per output
        if y.ndim == 2:  # noqa: PLR2004
            n_predictions: int = y.shape[1]
            if outputs is None:
                # in case predict() was called without first calling fit(),
                # no outputs are known, so we use default output names
                return [
                    f"{self.COL_PREDICTION}_{output}" for output in range(n_predictions)
                ]
            if n_predictions != len(outputs):
                msg = (
                    f"expected {len(outputs)} predictions, but got {n_predictions} "
                    f"prediction{'' if n_predictions == 1 else 's'}"
                )
                raise ValueError(msg)
            return outputs

        msg = (
            f"got {y.ndim}-dimensional prediction, "
            f"but expected 1- or 2-dimensional prediction"
        )
        raise ValueError(msg)


@inheritdoc(match="See superclass.")
class SupervisedLearnerWrapperDF[
    T_NativeSupervisedLearner: RegressorMixin | ClassifierMixin
](
    SupervisedLearnerDF,
    LearnerWrapperDF[T_NativeSupervisedLearner],
    metaclass=ABCMeta,
):
    """
    Base class of DF wrappers for native supervised learners.

    The native supervised learners conform with the `scikit-learn` API.

    Supervised learners in `scikit-learn` typically are regressors or classifiers.
    """

    # noinspection PyPep8Naming
    def score(
        self,
        X: pd.Series | pd.DataFrame,
        y: pd.Series | pd.DataFrame,
        sample_weight: pd.Series | None = None,
    ) -> float:
        """See superclass."""
        X, y = self._validate_parameter_types(X, y)
        if y is None:
            msg = "arg y must not be None"
            raise ValueError(msg)
        if sample_weight is not None and not isinstance(sample_weight, pd.Series):
            msg = "arg sample_weight must be None or a Series"
            raise TypeError(msg)

        return cast(
            "float",
            self.native_estimator.score(
                self._prepare_X_for_delegate(X),
                self._prepare_y_for_delegate(y),
                sample_weight,
            ),
        )


@inheritdoc(match="See superclass.")
class RegressorWrapperDF[T_NativeRegressor: RegressorMixin](
    RegressorDF,
    SupervisedLearnerWrapperDF[T_NativeRegressor],
    metaclass=ABCMeta,
):
    """
    Base class of DF wrappers for native regressors.

    The native regressors conform with the `scikit-learn` API.
    """

    __native_base_class__ = RegressorMixin

    # noinspection PyPep8Naming
    def score(
        self,
        X: pd.Series | pd.DataFrame,
        y: pd.Series | pd.DataFrame,
        sample_weight: pd.Series | None = None,
    ) -> float:
        """See superclass."""
        return SupervisedLearnerWrapperDF.score(self, X, y, sample_weight=sample_weight)


@inheritdoc(match="See superclass.")
class ClassifierWrapperDF[T_NativeClassifier: ClassifierMixin](
    ClassifierDF,
    SupervisedLearnerWrapperDF[T_NativeClassifier],
    metaclass=ABCMeta,
):
    """
    Base class of DF wrappers for native classifiers.

    The native classifiers conform with the `scikit-learn` API.
    """

    __native_base_class__ = ClassifierMixin

    def _get_classes(self) -> npt.NDArray[Any] | list[npt.NDArray[Any]]:
        return cast(
            "npt.NDArray[Any] | list[npt.NDArray[Any]]",
            self._native_estimator.classes_,
        )

    # noinspection PyPep8Naming
    def predict_proba(
        self, X: pd.Series | pd.DataFrame, **predict_params: Any
    ) -> pd.DataFrame | list[pd.DataFrame]:
        """See superclass."""
        self._ensure_delegate_method("predict_proba")

        X, _ = self._validate_parameter_types(X, None)

        # scikit-learn returns probabilities as a 2-d array, or as a list of 2-d
        # arrays for multi-output classifiers, so we get a data frame or a list of
        # data frames, never a series
        # noinspection PyUnresolvedReferences
        return cast(
            "pd.DataFrame | list[pd.DataFrame]",
            self._prediction_with_class_labels(
                X,
                self.native_estimator.predict_proba(
                    self._prepare_X_for_delegate(X), **predict_params
                ),
            ),
        )

    # noinspection PyPep8Naming
    def predict_log_proba(
        self, X: pd.Series | pd.DataFrame, **predict_params: Any
    ) -> pd.DataFrame | list[pd.DataFrame]:
        """See superclass."""
        self._ensure_delegate_method("predict_log_proba")

        X, _ = self._validate_parameter_types(X, None)

        # scikit-learn returns probabilities as a 2-d array, or as a list of 2-d
        # arrays for multi-output classifiers, so we get a data frame or a list of
        # data frames, never a series
        # noinspection PyUnresolvedReferences
        return cast(
            "pd.DataFrame | list[pd.DataFrame]",
            self._prediction_with_class_labels(
                X,
                self.native_estimator.predict_log_proba(
                    self._prepare_X_for_delegate(X), **predict_params
                ),
            ),
        )

    # noinspection PyPep8Naming
    def decision_function(
        self, X: pd.Series | pd.DataFrame, **predict_params: Any
    ) -> pd.Series | pd.DataFrame:
        """See superclass."""
        self._ensure_delegate_method("decision_function")

        X, _ = self._validate_parameter_types(X, None)

        # scikit-learn returns the decision function as a 1-d or 2-d array, never as
        # a list, so we get a series or a data frame
        # noinspection PyUnresolvedReferences
        return cast(
            "pd.Series | pd.DataFrame",
            self._prediction_with_class_labels(
                X,
                self.native_estimator.decision_function(
                    self._prepare_X_for_delegate(X), **predict_params
                ),
            ),
        )

    def _ensure_delegate_method(self, method: str) -> None:
        if not hasattr(self.native_estimator, method):
            msg = (
                f"{type(self.native_estimator).__name__} does not implement method "
                f"{method}"
            )
            raise NotImplementedError(msg)

    # noinspection PyPep8Naming
    def _prediction_with_class_labels(
        self,
        X: pd.DataFrame,
        prediction: (
            pd.Series | pd.DataFrame | list[npt.NDArray[Any]] | npt.NDArray[Any]
        ),
        classes: pd.Index | npt.NDArray[Any] | range | None = None,
    ) -> pd.Series | pd.DataFrame | list[pd.DataFrame]:
        if classes is None:
            classes = getattr(self.native_estimator, "classes_", None)
            if classes is None:
                classes = pd.RangeIndex(self._get_n_outputs())

        if isinstance(prediction, pd.DataFrame):
            return prediction.set_axis(classes, axis=1)

        if isinstance(prediction, np.ndarray):
            if len(prediction) == len(X):
                # predictions of probabilities are usually provided as a NumPy array
                # the same length as X
                if prediction.ndim == 1:
                    # for a binary classifier, we get a series with probabilities
                    # for the second class
                    return pd.Series(data=prediction, index=X.index, name=classes[1])
                # for a multi-class classifiers, we get a two-dimensional NumPy
                # array with probabilities for each class
                if prediction.ndim == 2:  # noqa: PLR2004
                    return pd.DataFrame(data=prediction, index=X.index, columns=classes)
            msg = (
                f"ndarray with unexpected shape returned as prediction: "
                f"{prediction.shape}"
            )
            raise TypeError(msg)

        msg = f"unexpected type or prediction result: {type(prediction).__name__}"
        raise TypeError(msg)

    # noinspection PyPep8Naming
    def score(
        self,
        X: pd.Series | pd.DataFrame,
        y: pd.Series | pd.DataFrame,
        sample_weight: pd.Series | None = None,
    ) -> float:
        """See superclass."""
        return SupervisedLearnerWrapperDF.score(self, X, y, sample_weight=sample_weight)


# noinspection PyPep8Naming
@inheritdoc(match="See superclass.")
class ClusterWrapperDF[T_NativeCluster: ClusterMixin](
    ClusterDF,
    LearnerWrapperDF[T_NativeCluster],
    metaclass=ABCMeta,
):
    """
    Base class of DF wrappers for native clusterers.

    The native clusterers conform with the `scikit-learn` API.
    """

    __native_base_class__ = ClusterMixin

    #: The name of the series of cluster labels returned by the prediction methods.
    COL_LABELS = "labels"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """See superclass."""
        super().__init__(*args, **kwargs)
        self._x_index: pd.Index | None = None

    def _get_labels(self) -> pd.Series:
        return pd.Series(
            data=self._native_estimator.labels_,
            name=self.COL_LABELS,
            index=self._x_index,
        )

    def fit_predict(
        self,
        X: pd.Series | pd.DataFrame,
        y: pd.Series | pd.DataFrame | None = None,
        **fit_predict_params: Any,
    ) -> pd.Series | pd.DataFrame:
        """See superclass."""
        self._reset_fit()

        try:
            X, y = self._validate_parameter_types(X, y)

            # fitting a clusterer produces a single output column for labels
            self._outputs = [ClusterWrapperDF.COL_LABELS]

            # Ignore a PyCharm warning that is caused by scikit-learn incorrectly
            # omitting optional arguments from the abstract method declaration
            # of ClassifierMixin.fit_predict():
            # noinspection PyArgumentList
            result = self._prediction_to_series_or_frame(
                X,
                self.native_estimator.fit_predict(
                    self._prepare_X_for_delegate(X),
                    self._prepare_y_for_delegate(y),
                    **fit_predict_params,
                ),
            )

            self._post_fit(X, y, **fit_predict_params)

        except Exception as cause:
            self._reset_fit()
            raise self._make_verbose_exception(
                self.fit_predict.__name__, cause
            ) from cause

        return result

    def _post_fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | pd.DataFrame | None = None,
        **fit_params: Any,
    ) -> None:
        super()._post_fit(X, y, **fit_params)
        self._x_index = X.index

    def _reset_fit(self) -> None:
        super()._reset_fit()
        self._x_index = None


#
# Meta estimator wrappers
#


@inheritdoc(match="See superclass.")
class MetaEstimatorWrapperDF[T_NativeEstimator: BaseEstimator](
    MetaEstimatorMixin,  # type: ignore[misc]
    EstimatorWrapperDF[T_NativeEstimator],
    metaclass=ABCMeta,
):
    """
    Abstract base class of wrappers for meta-estimators.

    The native meta-estimators implement :class:`sklearn.base.MetaEstimatorMixin`.

    A meta-estimator will call the methods of the embedded estimator using a modified
    copy of the `X` and `y` parameters, so we need to make sure that these are converted
    back to data frames.

    We also ensure that the embedded estimator is a native sci-kit learn estimator.
    If it is a DF estimator, we replace it with its wrapped native estimator and
    re-assign it to the attribute `estimator`, `base_estimator` or `estimators`
    (depending on the meta-estimator).
    The DF estimators are retained, and returned by the corresponding properties.

    This class covers three variants used in scikit-learn:

    - one delegate estimator in attribute `estimator`
    - one delegate estimator in attribute `base_estimator`
    - multiple delegate estimators in attribute `estimators`
    """

    _df_wrapper: BaseLearner | Sequence[BaseLearner | None] | None

    _ATTR_ESTIMATOR = "estimator"
    _ATTR_BASE_ESTIMATOR = "base_estimator"
    _ATTR_ESTIMATORS = "estimators"

    _ATTRS_ESTIMATOR = frozenset(
        {_ATTR_ESTIMATOR, _ATTR_BASE_ESTIMATOR, _ATTR_ESTIMATORS}
    )
    # sorted, so that error messages do not depend on the iteration order of the set
    _ATTRS_ESTIMATOR_STR = ", ".join(sorted(_ATTRS_ESTIMATOR))

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """
        :param args: positional arguments to use when initializing a new delegate
            estimator
        :param kwargs: keyword arguments to use when initializing a new delegate
            estimator
        """  # noqa: D205
        self._df_wrapper = None
        super().__init__(*args, **kwargs)

    @property
    def estimator(self) -> BaseLearner:
        """
        The embedded base learner.

        A DF estimator, if the meta-estimator was initialized with a DF base learner.

        :raises AttributeError: the native meta-estimator has no single base learner
        """
        native_estimator = self.native_estimator
        estimator: RegressorMixin | ClassifierMixin | None = getattr(
            native_estimator, self._ATTR_ESTIMATOR, None
        )
        if estimator is None:
            estimator = getattr(native_estimator, self._ATTR_BASE_ESTIMATOR, None)
        if estimator is None:
            msg = (
                f"meta-estimator of type {type(self).__name__} does not have "
                f"attribute {self._ATTR_ESTIMATOR} or {self._ATTR_BASE_ESTIMATOR}"
            )
            raise AttributeError(msg)
        df_wrapper = cast("BaseLearner", self._df_wrapper)
        if df_wrapper is None:
            # we had initialized with a native estimator, so return it as is
            return cast("BaseLearner", estimator)
        if self.is_fitted:
            return type(
                cast(
                    "EstimatorWrapperDF[RegressorMixin | ClassifierMixin]",
                    df_wrapper,
                )
            ).from_fitted(
                estimator,
                features_in=self.feature_names_in_,
                output_names=self.output_names_,
            )
        return df_wrapper

    @property
    def estimators(self) -> Sequence[tuple[str, BaseLearner]]:
        """
        The embedded base learners.

        DF estimators, if the meta-estimator was initialized with DF base learners.

        :raises AttributeError: the native meta-estimator has no list of base learners
        """
        native_estimator = self.native_estimator
        estimators: (
            Sequence[tuple[str, RegressorMixin]] | Sequence[tuple[str, ClassifierMixin]]
        ) = getattr(native_estimator, self._ATTR_ESTIMATORS, [])
        if not estimators:
            msg = (
                f"meta-estimator of type {type(self).__name__} does not have "
                f"attribute {self._ATTR_ESTIMATORS}"
            )
            raise AttributeError(msg)
        df_wrapper = self._df_wrapper
        if df_wrapper is None:
            # we had initialized with native estimators, so return them as is
            return estimators

        # wrappers are None for estimators that were initialized as native estimators
        wrappers = cast("Sequence[BaseLearner | None]", df_wrapper)
        if self.is_fitted:
            return [
                (
                    name,
                    (
                        estimator
                        if wrapper is None
                        else type(
                            cast(
                                "EstimatorWrapperDF[RegressorMixin | ClassifierMixin]",
                                wrapper,
                            )
                        ).from_fitted(
                            estimator,
                            features_in=self.feature_names_in_,
                            output_names=self.output_names_,
                        )
                    ),
                )
                for (name, estimator), wrapper in zip(estimators, wrappers, strict=True)
            ]
        return [
            (name, estimator if wrapper is None else wrapper)
            for (name, estimator), wrapper in zip(estimators, wrappers, strict=True)
        ]

    def set_params(self, **params: Any) -> Self:
        """See superclass."""
        super().set_params(**params)
        # the parameters may replace the delegate estimator(s), either as a whole
        # (estimator, base_estimator, estimators) or by name (for meta-estimators
        # with multiple delegate estimators); re-validate the delegate estimators so
        # that the DF wrappers always match the current native delegate estimators
        self._validate_delegate_estimator()
        return self

    def _validate_delegate_estimator(self) -> None:
        native_meta_estimator: T_NativeEstimator = self.native_estimator
        estimator_attributes: list[str] = []

        # when re-validating after a call to set_params, native delegate estimators
        # that were not replaced keep their DF wrappers
        known_wrappers = self._get_wrappers_by_native_id()
        self._df_wrapper = None

        estimator: BaseLearner | None = getattr(
            native_meta_estimator, self._ATTR_ESTIMATOR, None
        )
        if estimator is not None:
            native_meta_estimator.estimator, self._df_wrapper = self._native_learner(
                estimator, known_wrappers
            )
            estimator_attributes.append(self._ATTR_ESTIMATOR)

        base_estimator: BaseLearner | Literal["deprecated"] | None = getattr(
            self, self._ATTR_BASE_ESTIMATOR, None
        )
        # attribute base_estimator is deprecated as of scikit-learn 1.2, with the
        # default value of "deprecated"
        if base_estimator is not None and base_estimator != "deprecated":
            native_meta_estimator.base_estimator, self._df_wrapper = (
                self._native_learner(base_estimator, known_wrappers)
            )
            estimator_attributes.append(self._ATTR_BASE_ESTIMATOR)

        estimators = getattr(self, self._ATTR_ESTIMATORS, None)
        if estimators is not None:
            self._validate_delegate_estimators(estimators, known_wrappers)
            if estimators:
                estimator_attributes.append(self._ATTR_ESTIMATORS)

        if not estimator_attributes:
            msg = (
                f"meta-estimator of type {type(self).__name__} must have one of "
                f"attributes {self._ATTRS_ESTIMATOR_STR}, but none found"
            )
            raise ValueError(msg)
        if len(estimator_attributes) > 1:
            msg = (
                f"meta-estimator of type {type(self).__name__} must not have more "
                f"than one of attributes {self._ATTRS_ESTIMATOR_STR}, "
                f"but got: {', '.join(map(repr, estimator_attributes))}"
            )
            raise ValueError(msg)

    def _validate_delegate_estimators(
        self,
        estimators: Sequence[tuple[str, BaseLearner]],
        known_wrappers: Mapping[int, BaseLearner],
    ) -> None:
        estimators_native: list[
            tuple[str, tuple[RegressorMixin | ClassifierMixin, BaseLearner | None]]
        ] = [
            (name, self._native_learner(estimator, known_wrappers))
            for name, estimator in estimators
        ]
        # keep the list of estimators if it holds only native estimators, so that the
        # constructor does not modify its parameters, as required by
        # sklearn.base.clone
        if any(
            native is not estimator
            for (_, estimator), (_, (native, _)) in zip(
                estimators, estimators_native, strict=True
            )
        ):
            self.native_estimator.estimators = [
                (name, estimator) for name, (estimator, _) in estimators_native
            ]
        wrappers = [wrapper for _, (_, wrapper) in estimators_native]
        if any(wrapper is not None for wrapper in wrappers):
            self._df_wrapper = wrappers

    def _get_wrappers_by_native_id(self) -> dict[int, BaseLearner]:
        # the current DF wrappers, by the object id of their native estimators
        df_wrapper = self._df_wrapper
        wrappers = df_wrapper if isinstance(df_wrapper, Sequence) else [df_wrapper]
        return {
            id(cast("EstimatorWrapperDF[Any]", wrapper).native_estimator): wrapper
            for wrapper in wrappers
            if wrapper is not None
        }

    @staticmethod
    def _native_learner(
        estimator: BaseLearner,
        known_wrappers: Mapping[int, BaseLearner],
    ) -> tuple[
        RegressorMixin | ClassifierMixin,
        BaseLearner | None,
    ]:
        # known_wrappers: DF wrappers to use for native estimators, by object id
        estimator_wrapper: BaseLearner | None = (
            estimator
            if isinstance(estimator, EstimatorWrapperDF)
            else known_wrappers.get(id(estimator))
        )

        native_estimator: RegressorMixin | ClassifierMixin = (
            estimator
            if estimator_wrapper is None
            else estimator_wrapper.native_estimator
        )

        # SLF001: scikit-learn's base class of composite estimators is private
        if isinstance(
            native_estimator,
            (EstimatorDF, sklearn_meta._BaseComposition),  # noqa: SLF001
        ) or not isinstance(native_estimator, (RegressorMixin, ClassifierMixin)):
            msg = (
                "sklearndf meta-estimators only accept simple regressors and "
                f"classifiers, but got: {type(estimator).__name__}"
            )
            raise TypeError(msg)

        return native_estimator, estimator_wrapper


#
# private factory implementation
#


def _mirror_attributes[T_NativeEstimator: BaseEstimator](
    wrapper_class: type[EstimatorWrapperDF[T_NativeEstimator]],
    native_estimator: type[T_NativeEstimator],
    wrapper_module: str,
) -> None:
    wrapper_name = wrapper_class.__name__
    wrapper_attributes: set[str] = set(dir(wrapper_class))

    for name, member in vars(native_estimator).items():
        if member is None or name in wrapper_attributes:
            continue

        alias = _make_alias(
            wrapper_module=wrapper_module,
            wrapper_name=wrapper_name,
            name=name,
            delegate_cls=native_estimator,
            delegate=member,
        )

        if alias is not None:
            setattr(wrapper_class, name, alias)


def _make_alias(
    wrapper_module: str,
    wrapper_name: str,
    name: str,
    delegate_cls: type,
    delegate: object,
) -> Callable[..., Any] | property | None:
    if inspect.isfunction(delegate):
        return _make_method_alias(
            wrapper_module=wrapper_module,
            wrapper_name=wrapper_name,
            name=name,
            delegate_cls=delegate_cls,
            delegate_method=delegate,
        )
    if inspect.isdatadescriptor(delegate):
        return _make_descriptor_alias(
            delegate_cls=delegate_cls, delegate_descriptor=delegate
        )
    return None


def _make_method_alias[T_Callable: Callable[..., Any]](
    wrapper_module: str,
    wrapper_name: str,
    name: str,
    delegate_cls: type,
    delegate_method: T_Callable,
) -> T_Callable:
    # create a method that forwards calls to a native delegate estimator
    wrapper_method = _make_forwarder(delegate_method)
    _update_wrapper(
        wrapper=wrapper_method,
        wrapped=delegate_method,
        wrapper_module=wrapper_module,
        wrapper_parent=wrapper_name,
    )
    class_name = _full_class_name(cls=delegate_cls)
    wrapper_method.__doc__ = f"See :meth:`{class_name}.{name}`"
    return wrapper_method


# ANN401: the descriptor is accessed through the descriptor protocol, which object does
# not declare
def _make_descriptor_alias(
    delegate_cls: type,
    delegate_descriptor: Any,  # noqa: ANN401
) -> property:
    # create a property that forwards attribute access to a native delegate estimator
    class_name = _full_class_name(cls=delegate_cls)
    return property(
        fget=lambda self: delegate_descriptor.__get__(self._native_estimator),
        fset=lambda self, value: cast(
            "Callable[..., None]", delegate_descriptor.__set__
        )(self._native_estimator, value),
        fdel=lambda self: cast("Callable[..., None]", delegate_descriptor.__delete__)(
            self._native_estimator
        ),
        doc=f"See documentation of :class:`{class_name}`.",
    )


def _make_forwarder[T_Callable: Callable[..., Any]](
    delegate_method: T_Callable,
) -> T_Callable:
    # noinspection PyShadowingNames
    # ANN401: returns the result of the native method, which can be of any type
    def _forwarder(
        self: EstimatorWrapperDF[BaseEstimator], *args: Any, **kwargs: Any
    ) -> Any:  # noqa: ANN401
        return delegate_method(self._native_estimator, *args, **kwargs)

    return cast("T_Callable", _forwarder)


def _update_wrapper(
    wrapper: Callable[..., object],
    wrapped: Callable[..., object],
    wrapper_module: str,
    wrapper_parent: str,
) -> None:
    update_wrapper(
        wrapper, wrapped, assigned=("__name__", "__annotations__"), updated=()
    )
    if not hasattr(wrapped, "__annotations__"):
        # The wrapped callable is not a Python function, e.g. the slot wrapper
        # object.__init__ of a native estimator without an __init__ of its own, so the
        # wrapper keeps its own annotations. get_type_hints would evaluate them in the
        # global namespace of the wrapped callable (found via __wrapped__), which it
        # does not have: drop them, as the wrapped callable has no annotations either.
        wrapper.__annotations__ = {}
    wrapper.__module__ = wrapper_module
    if wrapper_parent:
        wrapper.__qualname__ = f"{wrapper_parent}.{wrapper.__name__}"
    else:
        wrapper.__qualname__ = wrapper.__name__


def _update_class_docstring[T_NativeEstimator: BaseEstimator](
    df_estimator_type: type[EstimatorWrapperDF[T_NativeEstimator]],
    sklearn_native_estimator_type: type[T_NativeEstimator],
) -> None:
    if issubclass(sklearn_native_estimator_type, MissingEstimator):
        # the native estimator is a mock-up for an estimator that cannot be imported:
        # keep the docstring of the wrapper class, which names the native estimator
        return

    base_doc = sklearn_native_estimator_type.__doc__

    if not base_doc:
        return

    base_doc_lines = base_doc.split("\n")

    # use the first paragraph as the tag line
    tag_lines: list[str] = []
    for line in base_doc_lines:
        # end of paragraph reached?
        stripped = line.strip()
        if stripped:
            # no: append line to tag lines
            tag_lines.append(stripped)
        elif tag_lines:
            # empty line, and we already have tag lines: stop here
            break

    estimator_name = _full_class_name(cls=sklearn_native_estimator_type)

    df_estimator_type.__doc__ = "\n".join(
        [
            *map(_adopt_tag_line, tag_lines),
            "",
            (
                f"""
.. note:: This class is a wrapper around class :class:`{estimator_name}`.
    It provides enhanced support for :mod:`pandas` data frames, and otherwise
    delegates all attribute access and method calls to an associated
    :class:`~{estimator_name}` instance.
"""
            ),
        ]
    )


# a :doc: role, e.g. :doc:`/python/sklearn_estimator` or :doc:`title <target>`,
# including a domain or intersphinx prefix, e.g. :std:doc:`...` or
# :external+xgboost:doc:`...`
_RE_DOC_ROLE = re.compile(r"(?::[\w+.-]+)*:doc:`(?P<content>[^`]*)`")

# the content of a :doc: role with an explicit title
_RE_DOC_ROLE_TITLE = re.compile(r"(?P<title>.*?)\s*<(?P<target>[^<>]*)>")


# a reference to a footnote or citation, e.g., [1]_ or [Smith2004]_, with the
# preceding whitespace; not directly after a word or a closing bracket, nor
# directly before a word character, so that indexing expressions in literals or
# math, e.g., ``x[i]_``, are kept
_RE_FOOTNOTE_REFERENCE = re.compile(r"\s*(?<![\w\]])\[[^\]\s]+\]_(?!\w)")


def _adopt_tag_line(line: str) -> str:
    # Adapt a line of the first paragraph of a native docstring for the docstring of
    # its DF wrapper: the documentation of sklearndf can refer neither to documents of
    # the native package, so render them as literals, nor to footnotes and citations
    # outside the first paragraph, so remove references to them.
    return _RE_FOOTNOTE_REFERENCE.sub("", _RE_DOC_ROLE.sub(_doc_role_to_literal, line))


def _doc_role_to_literal(match: re.Match[str]) -> str:
    # replace a :doc: role with its explicit title, or with its target as a literal
    content = match["content"]
    title_match = _RE_DOC_ROLE_TITLE.fullmatch(content)
    if title_match is None:
        return f"``{content}``"
    return title_match["title"] or f"``{title_match['target']}``"


def _full_class_name(cls: type) -> str:
    # get the full name of the class, including the module prefix

    try:
        module_name = cls.__module__
    except AttributeError as e:
        msg = f"cannot get module for {cls}"
        raise RuntimeError(msg) from e

    if module_name != "__main__":
        module_name = public_module_prefix(module_name)

    return f"{module_name}.{cls.__qualname__}"
