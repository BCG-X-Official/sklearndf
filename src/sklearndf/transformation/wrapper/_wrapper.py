# Copyright (C) 2019-2026 Boston Consulting Group

"""
Core implementation of :mod:`sklearndf.transformation.wrapper`.
"""

import itertools
import logging
from abc import ABCMeta, abstractmethod
from collections.abc import Iterable, Sequence
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
from pandas.api.extensions import ExtensionArray
from scipy import sparse
from sklearn.base import TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.impute._iterative import IterativeImputer
from sklearn.kernel_approximation import AdditiveChi2Sampler
from sklearn.manifold import Isomap
from sklearn.preprocessing import FunctionTransformer, KBinsDiscretizer, OneHotEncoder

from sklearndf import TransformerDF
from sklearndf._util import (
    hstack_frames,
    is_sparse_frame,
    sparse_frame_density,
    sparse_frame_to_coo,
)
from sklearndf.wrapper import TransformerWrapperDF

log = logging.getLogger(__name__)

__all__ = [
    "AdditiveChi2SamplerWrapperDF",
    "BaseMultiOutputWrapperDF",
    "BaseMultipleInputsPerOutputTransformerWrapperDF",
    "ColumnPreservingTransformerWrapperDF",
    "ColumnSubsetTransformerWrapperDF",
    "ColumnTransformerSparseFrames",
    "ColumnTransformerWrapperDF",
    "ComponentsDimensionalityReductionWrapperDF",
    "EmbeddingWrapperDF",
    "FeatureSelectionWrapperDF",
    "ImputerWrapperDF",
    "IsomapWrapperDF",
    "KBinsDiscretizerWrapperDF",
    "MissingIndicatorWrapperDF",
    "NComponentsDimensionalityReductionWrapperDF",
    "NumpyTransformerWrapperDF",
    "OneHotEncoderWrapperDF",
    "PCAWrapperDF",
    "PolynomialTransformerWrapperDF",
    "SingleColumnTransformerWrapperDF",
    "VectorizerWrapperDF",
]


#
# wrapper classes for transformers
#


class NumpyTransformerWrapperDF[T_Transformer: TransformerMixin](
    TransformerWrapperDF[T_Transformer], metaclass=ABCMeta
):
    """
    Abstract base class of DF wrappers for transformers that only accept numpy arrays.

    Converts data frames to numpy arrays before handing off to the native transformer.

    Implementations must define method ``_get_features_original``.
    """

    # noinspection PyPep8Naming
    def _adjust_X_type_for_delegate(
        self,
        X: pd.DataFrame,
    ) -> npt.NDArray[Any] | sparse.csr_matrix:
        return self._frame_to_array(X)

    def _adjust_y_type_for_delegate(
        self, y: pd.Series | pd.DataFrame | None
    ) -> npt.NDArray[Any] | ExtensionArray | sparse.csr_matrix | None:
        if y is None:
            return None
        if isinstance(y, pd.Series):
            # PD011: a sparse series must remain a sparse array, which .to_numpy() would
            # convert to a dense array
            return y.values  # noqa: PD011
        return self._frame_to_array(y)

    def _frame_to_array(self, df: pd.DataFrame) -> npt.NDArray[Any] | sparse.csr_matrix:
        sparse_threshold = self._get_sparse_threshold()

        if sparse_threshold > 0.0 and sparse_frame_density(df) < sparse_threshold:
            return sparse.hstack(
                [
                    (
                        sparse_frame_to_coo(sr.to_frame())
                        if isinstance(sr.dtype, pd.SparseDtype)
                        else sparse.coo_matrix(sr.to_numpy().reshape(-1, 1))
                    )
                    for _, sr in df.items()
                ]
            ).tocsr()

        return df.to_numpy()

    def _get_sparse_threshold(self) -> float:
        # return the density below which _frame_or_series_to_array will
        # convert series and data frames to sparse matrices instead of
        # dense arrays
        return 0.3


class SingleColumnTransformerWrapperDF[T_Transformer: TransformerMixin](
    TransformerWrapperDF[T_Transformer], metaclass=ABCMeta
):
    """
    Abstract base class of DF wrappers for transformers of a single input column.
    """

    # noinspection PyPep8Naming
    def _validate_parameter_types[T_Target: pd.Series | pd.DataFrame | None](
        self,
        X: pd.Series | pd.DataFrame,
        y: T_Target,
        *,
        expected_columns: pd.Index | None = None,
    ) -> tuple[pd.DataFrame, T_Target]:
        X, y = super()._validate_parameter_types(
            X, y, expected_columns=expected_columns
        )
        if X.shape[1] != 1:
            msg = (
                f"arg X expected to have exactly 1 column but has {X.shape[1]} columns"
            )
            raise ValueError(msg)
        return X, y


class ColumnSubsetTransformerWrapperDF[T_Transformer: TransformerMixin](
    TransformerWrapperDF[T_Transformer], metaclass=ABCMeta
):
    """
    Abstract base class of DF wrappers for transformers that select columns.

    The transformers do not change column names, but may remove one or more columns.

    Implementations must define method ``_get_features_out``.
    """

    @abstractmethod
    def _get_features_out(self) -> pd.Index:
        # return column labels for arrays returned by the fitted transformer.
        pass

    def _get_features_original(self) -> pd.Series:
        # return the series with output columns in index and output columns as values
        features_out = self._get_features_out()
        return pd.Series(index=features_out, data=features_out.values)


class ColumnPreservingTransformerWrapperDF[T_Transformer: TransformerMixin](
    ColumnSubsetTransformerWrapperDF[T_Transformer],
):
    """
    DF wrapper for transformers whose output columns match the input columns.

    The native transformer must not add, remove, reorder, or rename any of the input
    columns.
    """

    def _get_features_out(self) -> pd.Index:
        return self.feature_names_in_


class BaseMultipleInputsPerOutputTransformerWrapperDF[T_Transformer: TransformerMixin](
    TransformerWrapperDF[T_Transformer], metaclass=ABCMeta
):
    """
    DF wrapper for transformers mapping each input column to one output column.
    """

    @abstractmethod
    def _get_features_out(self) -> pd.Index:
        # make this method abstract to ensure subclasses override the default
        # behaviour, which usually relies on method ``_get_features_original``
        pass

    def _get_features_original(self) -> pd.Series:
        msg = (
            f"{type(self.native_estimator).__name__} transformers map multiple "
            "inputs to individual output columns; current sklearndf implementation "
            "only supports many-to-1 mappings from output columns to input columns"
        )
        raise TypeError(msg)


class BaseMultiOutputWrapperDF[T_Transformer: TransformerMixin](
    BaseMultipleInputsPerOutputTransformerWrapperDF[T_Transformer],
    metaclass=ABCMeta,
):
    """
    Base class of DF wrappers for dimensionality-reducing transformers.

    The native transformer is considered to map all input columns to each output column.
    """

    @property
    @abstractmethod
    def _n_components_(self) -> int:
        pass

    def _get_features_out(self) -> pd.Index:
        return pd.Index([f"x_{i}" for i in range(self._n_components_)])


class NComponentsDimensionalityReductionWrapperDF[T_Transformer: TransformerMixin](
    BaseMultiOutputWrapperDF[T_Transformer],
    metaclass=ABCMeta,
):
    """
    Base class of DF wrappers for dimensionality-reducing transformers.

    The transformers support the ``n_components`` attribute.

    Subclasses must implement method ``_get_features_original``.
    """

    _ATTR_N_COMPONENTS = "n_components"

    def _validate_delegate_estimator(self) -> None:
        self._validate_delegate_attribute(
            attribute_name=(
                NComponentsDimensionalityReductionWrapperDF._ATTR_N_COMPONENTS
            )
        )

    @property
    def _n_components_(self) -> int:
        return cast(
            "int",
            getattr(
                self.native_estimator,
                NComponentsDimensionalityReductionWrapperDF._ATTR_N_COMPONENTS,
            ),
        )


class PCAWrapperDF(NComponentsDimensionalityReductionWrapperDF[PCA]):
    """
    DF wrapper for :class:`sklearn.decomposition.PCA`.

    Uses attribute ``n_components_`` of :class:`~sklearn.decomposition.PCA` to get the
    number of components, which may be determined by the estimator during fitting.
    """

    @property
    def _n_components_(self) -> int:
        return cast("int", self._native_estimator.n_components_)


class ComponentsDimensionalityReductionWrapperDF[T_Transformer: TransformerMixin](
    BaseMultiOutputWrapperDF[T_Transformer],
    metaclass=ABCMeta,
):
    """
    Base class of DF wrappers for transformers with a ``components_`` attribute.

    The native transformer must provide a ``components_`` attribute once fitted,
    as an array of shape (n_components, n_features).
    """

    _ATTR_COMPONENTS = "components_"

    # noinspection PyPep8Naming
    def _post_fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | pd.DataFrame | None = None,
        **fit_params: Any,
    ) -> None:
        # noinspection PyProtectedMember
        super()._post_fit(X, y, **fit_params)
        self._validate_delegate_attribute(attribute_name=self._ATTR_COMPONENTS)

    @property
    def _n_components_(self) -> int:
        return len(getattr(self.native_estimator, self._ATTR_COMPONENTS))


class FeatureSelectionWrapperDF[T_Transformer: TransformerMixin](
    ColumnSubsetTransformerWrapperDF[T_Transformer],
    metaclass=ABCMeta,
):
    """
    DF wrapper for feature selection transformers.

    The native transformer must implement a ``get_support`` method, providing the
    indices of the selected input columns
    """

    _ATTR_GET_SUPPORT = "get_support"

    def _validate_delegate_estimator(self) -> None:
        self._validate_delegate_attribute(attribute_name=self._ATTR_GET_SUPPORT)

    def _get_features_out(self) -> pd.Index:
        get_support = getattr(self.native_estimator, self._ATTR_GET_SUPPORT)
        support: npt.NDArray[np.bool_] = get_support()
        return self.feature_names_in_[support]

    # noinspection PyPep8Naming


class ColumnTransformerSparseFrames(
    ColumnTransformer,  # type: ignore[misc]
):
    """
    A column transformer that can return sparse data frames.

    Returns sparse data frames instead of arrays if one or more of its transformers
    return a sparse data frame.
    """

    # noinspection PyPep8Naming
    def _hstack(
        self,
        Xs: list[npt.NDArray[Any] | sparse.spmatrix | pd.DataFrame],
        *,
        n_samples: int | None = None,
    ) -> npt.NDArray[Any] | sparse.spmatrix | pd.DataFrame:
        frames = [X for X in Xs if isinstance(X, pd.DataFrame)]
        if len(frames) == len(Xs):
            stacked: pd.DataFrame

            if self.verbose_feature_names_out:
                # Process all transformers in the ColumnTransformer
                prefixes = [
                    name
                    for name, _, _ in self.transformers
                    if _slice_not_empty(self.output_indices_[name])
                ]
                if self._remainder[2] and self.remainder != "drop":
                    # Remainder columns exist and are not being dropped
                    prefixes.append("remainder")
                stacked = hstack_frames(frames, prefixes=prefixes)
            else:
                stacked = hstack_frames(frames)
            self.sparse_output_ = is_sparse_frame(stacked)
            return stacked
        if n_samples is None:
            # Do not pass n_samples if we did not receive it, for backwards
            # compatibility
            # noinspection PyArgumentList
            return cast(
                "npt.NDArray[Any] | sparse.spmatrix | pd.DataFrame", super()._hstack(Xs)
            )
        # Only pass n_samples if we receive it
        return cast(
            "npt.NDArray[Any] | sparse.spmatrix | pd.DataFrame",
            super()._hstack(Xs, n_samples=n_samples),
        )


class ColumnTransformerWrapperDF(
    TransformerWrapperDF[ColumnTransformer], metaclass=ABCMeta
):
    """
    DF wrapper for :class:`sklearn.compose.ColumnTransformer`.

    Requires all transformers passed as the ``transformers`` parameter to implement
    :class:`.TransformerDF`.
    """

    #: Special transformer argument for use with parameters ``transformers`` and
    #: ``remainder``.
    DROP = "drop"

    #: Special transformer argument for use with parameters ``transformers`` and
    #: ``remainder``.
    PASSTHROUGH = "passthrough"

    __SPECIAL_TRANSFORMERS = (DROP, PASSTHROUGH)

    def _validate_delegate_estimator(self) -> None:
        column_transformer: ColumnTransformer = self.native_estimator

        if (
            column_transformer.remainder
            not in ColumnTransformerWrapperDF.__SPECIAL_TRANSFORMERS
        ):
            msg = (
                f"unsupported value for arg remainder: {column_transformer.remainder!r}"
            )
            raise ValueError(msg)

        non_compliant_transformers: list[str] = [
            type(transformer).__name__
            for _, transformer, _ in column_transformer.transformers
            if not (
                isinstance(transformer, TransformerDF)
                or transformer in ColumnTransformerWrapperDF.__SPECIAL_TRANSFORMERS
            )
        ]
        if non_compliant_transformers:
            # PLC0415: sklearndf.transformation imports this module, so its classes
            # can only be imported when needed
            from sklearndf.transformation import ColumnTransformerDF  # noqa: PLC0415

            msg = (
                f"{ColumnTransformerDF.__name__} only accepts instances of "
                f"{TransformerDF.__name__} or special values "
                f'"{" and ".join(ColumnTransformerWrapperDF.__SPECIAL_TRANSFORMERS)}" '
                "as valid transformers, but "
                f"also got: {', '.join(non_compliant_transformers)}"
            )
            raise ValueError(msg)

    def _get_features_original(self) -> pd.Series:
        """
        Return the series mapping output column names to original columns names.

        :return: the series with index the column names of the output dataframe and
        values the corresponding input column names.
        """
        # If True, get_feature_names_out will prefix all feature names with the name of
        # the transformer that generated that feature
        verbose_feature_names_out: bool = getattr(
            self.native_estimator, "verbose_feature_names_out", False
        )

        # noinspection PyShadowingNames
        def _features_original(
            transformer_name: str,
            df_transformer: TransformerDF | str,
            columns: Iterable[Any],
        ) -> pd.Series:
            input_column_names: npt.NDArray[Any]
            output_column_names: npt.NDArray[Any]

            if df_transformer == ColumnTransformerWrapperDF.PASSTHROUGH or (
                # scikit-learn 1.4+ replaces 'passthrough' with a FunctionTransformer
                # using the identity function (represented by `None`), so we need to
                # check for that.
                isinstance(df_transformer, FunctionTransformer)
                and df_transformer.func is None
            ):
                # we may get positional indices for columns selected by the
                # 'passthrough' transformer, and in that case need to look up the
                # associated column names
                if all(isinstance(column, int) for column in columns):
                    output_column_names = self._get_features_in().to_numpy()[
                        list(columns)
                    ]
                else:
                    output_column_names = np.array(columns)
                input_column_names = output_column_names

            else:
                if not isinstance(df_transformer, TransformerDF):
                    msg = (
                        "expected TransformerDF but got a "
                        f"{type(df_transformer).__name__}: {df_transformer!r}"
                    )
                    raise TypeError(msg)
                feature_names_original_: pd.Series = (
                    # SLF001: use the private implementation of the DF transformer
                    df_transformer._get_features_original()  # noqa: SLF001
                )
                if verbose_feature_names_out:
                    input_column_names = feature_names_original_.to_numpy()
                    output_column_names = feature_names_original_.index.to_numpy()
                else:
                    return feature_names_original_

            if verbose_feature_names_out:
                output_column_names = np.array(
                    [f"{transformer_name}__{column}" for column in output_column_names]
                )

            return pd.Series(index=output_column_names, data=input_column_names)

        # pandas-stubs cannot infer the type of a concatenation of series of Any
        features_original: pd.Series = pd.concat(
            [
                _features_original(transformer_name, df_transformer, columns)
                for transformer_name, df_transformer, columns in (
                    self.native_estimator.transformers_
                )
                if (
                    len(columns) > 0
                    and df_transformer != ColumnTransformerWrapperDF.DROP
                )
            ]
        )
        return features_original


class ImputerWrapperDF[T_Imputer: (SimpleImputer, IterativeImputer)](
    TransformerWrapperDF[T_Imputer], metaclass=ABCMeta
):
    """
    DF wrapper for imputation transformers, e.g., :class:`sklearn.impute.SimpleImputer`.
    """

    def _get_features_original(self) -> pd.Series:
        # get the columns that were dropped during imputation
        delegate_estimator = self.native_estimator

        nan_mask: list[bool] | npt.NDArray[Any] = []

        def _nan_mask_from_statistics(
            stats: npt.NDArray[Any],
        ) -> list[bool] | npt.NDArray[np.bool_]:
            if issubclass(stats.dtype.type, float):
                return cast("npt.NDArray[np.bool_]", np.isnan(stats))
            return [
                x is None or (isinstance(x, float) and bool(np.isnan(x))) for x in stats
            ]

        # implementation for SimpleImputer
        if hasattr(delegate_estimator, "statistics_"):
            nan_mask = _nan_mask_from_statistics(stats=delegate_estimator.statistics_)

        # implementation for IterativeImputer
        elif hasattr(delegate_estimator, "initial_imputer_"):
            initial_imputer: SimpleImputer = delegate_estimator.initial_imputer_
            nan_mask = _nan_mask_from_statistics(stats=initial_imputer.statistics_)

        # implementation for KNNImputer
        elif hasattr(delegate_estimator, "_mask_fit_X"):
            # SLF001: KNNImputer stores the missing value mask in a private attribute
            nan_mask = np.all(delegate_estimator._mask_fit_X, axis=0)  # noqa: SLF001

        # the imputed columns are all ingoing columns, except the ones that were dropped
        imputed_columns = self.feature_names_in_.delete(np.flatnonzero(nan_mask))
        features_original = pd.Series(
            index=imputed_columns, data=imputed_columns.values
        )

        # if the add_indicator flag is set, we will get additional "missing" columns
        if delegate_estimator.add_indicator:
            # PLC0415: sklearndf.transformation imports this module, so its classes
            # can only be imported when needed
            from sklearndf.transformation import MissingIndicatorDF  # noqa: PLC0415

            missing_indicator = MissingIndicatorDF.from_fitted(
                estimator=delegate_estimator.indicator_,
                features_in=self.feature_names_in_,
                output_names=self.output_names_,
            )
            # pandas-stubs cannot infer the type of a concatenation of series of Any
            features_with_indicator: pd.Series = pd.concat(
                [features_original, missing_indicator.feature_names_original_]
            )
            return features_with_indicator
        return features_original


class MissingIndicatorWrapperDF(
    TransformerWrapperDF[MissingIndicator], metaclass=ABCMeta
):
    """
    DF wrapper for :class:`sklearn.impute.MissingIndicator`.
    """

    def _get_features_original(self) -> pd.Series:
        features_original: pd.Index = self.feature_names_in_[
            self.native_estimator.features_
        ]
        # noinspection SpellCheckingInspection
        features_out = pd.Index(
            [f"missingindicator_{name}" for name in features_original]
        )
        return pd.Series(index=features_out, data=features_original)


class IsomapWrapperDF(BaseMultiOutputWrapperDF[Isomap], metaclass=ABCMeta):
    """
    DF wrapper for :class:`sklearn.manifold.Isomap`.
    """

    @property
    def _n_components_(self) -> int:
        return cast("int", self.native_estimator.embedding_.shape[1])


class AdditiveChi2SamplerWrapperDF(
    BaseMultiOutputWrapperDF[AdditiveChi2Sampler], metaclass=ABCMeta
):
    """
    DF wrapper for :class:`sklearn.kernel_approximation.AdditiveChi2Sampler`.
    """

    @property
    def _n_components_(self) -> int:
        return len(self._get_features_in()) * (
            2 * cast("int", self.native_estimator.sample_steps) + 1
        )


class PolynomialTransformerWrapperDF[T_Polynomial: TransformerMixin](
    BaseMultipleInputsPerOutputTransformerWrapperDF[T_Polynomial],
    metaclass=ABCMeta,
):
    """
    DF wrapper for polynomial and spline feature transformers.

    Wraps :class:`sklearn.preprocessing.PolynomialFeatures` and
    :class:`sklearn.preprocessing.SplineTransformer`.
    """

    def _get_features_out(self) -> pd.Index:
        feature_names_out: npt.NDArray[np.object_] = (
            self.native_estimator.get_feature_names_out(
                self.feature_names_in_.to_numpy().astype(str)
            )
        )
        # with some versions of numpy, pandas-stubs cannot infer the type of an index of
        # an object array
        features_out: pd.Index = pd.Index(feature_names_out)
        return features_out


class OneHotEncoderWrapperDF(TransformerWrapperDF[OneHotEncoder], metaclass=ABCMeta):
    """
    DF wrapper for :class:`sklearn.preprocessing.OneHotEncoder`.
    """

    def _get_features_original(self) -> pd.Series:
        # Return the series mapping output column names to original column names.

        native_estimator: OneHotEncoder = self.native_estimator
        feature_names_in: pd.Index = self.feature_names_in_
        feature_names_out: pd.Index = pd.Index(
            native_estimator.get_feature_names_out(
                feature_names_in.to_numpy().astype(str)
            )
        )

        def _adjust_n_features_in(n: npt.NDArray[np.int_]) -> None:
            drop = self.drop
            if drop is None:
                return
            if isinstance(drop, str):
                if drop == "first":
                    # drop one category for all features
                    n -= 1
                    return
                if drop == "if_binary":
                    # drop one category only for binary features (PLR2004: two
                    # categories)
                    n[n == 2] = 1  # noqa: PLR2004
                    return
            elif isinstance(drop, (Sequence, np.ndarray)):
                # drop is an array-like
                n -= 1
                return

            msg = f"unexpected value for arg drop: {drop!r}"
            raise ValueError(msg)

        n_features_in: npt.NDArray[np.int_] = np.array(
            [len(categories) for categories in native_estimator.categories_],
            dtype=np.int_,
        )

        if self.max_categories is not None or self.min_frequency is not None:
            # count number of infrequent categories per column
            n_infrequent = np.array(
                [
                    (
                        1
                        if infrequent_categories_for_column is None
                        else len(infrequent_categories_for_column)
                    )
                    for infrequent_categories_for_column in (
                        self.native_estimator.infrequent_categories_
                    )
                ],
                dtype=np.int_,
            )
            # all infrequent categories will be aggregated, so deduct number of
            # infrequent categories, except one for the aggregated category
            n_features_in -= n_infrequent - 1

        _adjust_n_features_in(n_features_in)

        feature_names_in_mapped = itertools.chain(
            *(
                [feature] * n
                for feature, n in zip(feature_names_in, n_features_in, strict=True)
            )
        )

        return pd.Series(index=feature_names_out, data=feature_names_in_mapped)


class KBinsDiscretizerWrapperDF(
    TransformerWrapperDF[KBinsDiscretizer], metaclass=ABCMeta
):
    """
    DF wrapper for :class:`sklearn.preprocessing.KBinsDiscretizer`.
    """

    def _validate_delegate_estimator(self) -> None:
        if self.native_estimator.encode == "onehot":
            msg = (
                'property encode="onehot" is not supported due to sparse matrices;'
                'consider using "onehot-dense" instead'
            )
            raise NotImplementedError(msg)

    def _get_features_original(self) -> pd.Series:
        """
        Return the series mapping output column names to original columns names.

        :return: the series with index the column names of the output dataframe and
        values the corresponding input column names.
        """
        if self.native_estimator.encode == "onehot-dense":
            n_bins_per_feature = self.native_estimator.n_bins_
            features_in, features_out = zip(
                *(
                    (feature_name, f"{feature_name}_bin_{bin_index}")
                    for feature_name, n_bins in zip(
                        self.feature_names_in_, n_bins_per_feature, strict=True
                    )
                    for bin_index in range(n_bins)
                ),
                strict=True,
            )

            return pd.Series(index=features_out, data=features_in)

        if self.native_estimator.encode == "ordinal":
            return pd.Series(
                index=self.feature_names_in_.astype(str) + "_bin",
                data=self.feature_names_in_,
            )
        msg = f"unexpected value for property encode={self.native_estimator.encode}"
        raise ValueError(msg)


class EmbeddingWrapperDF[T_Transformer: TransformerMixin](
    BaseMultiOutputWrapperDF[T_Transformer],
    metaclass=ABCMeta,
):
    """
    Base class of DF wrappers for dimensionality-reducing transformers.

    The native transformer is considered to map all input columns to each output column.
    """

    def _get_n_outputs(self) -> int:
        return cast("int", self.native_estimator.n_outputs_)

    @property
    def _n_components_(self) -> int:
        return self.n_outputs_


#
# Helper functions
#


class VectorizerWrapperDF[T_Transformer: TransformerMixin](
    SingleColumnTransformerWrapperDF[T_Transformer]
):
    """
    DF wrapper for text vectorizers.

    Wraps :class:`~sklearn.feature_extraction.text.CountVectorizer` and
    :class:`~sklearn.feature_extraction.text.TfidfVectorizer`.
    """

    def _get_features_original(self) -> pd.Series:
        return pd.Series(
            index=self._get_features_out(), data=self._get_features_in()[0]
        )

    def _get_features_out(self) -> pd.Index:
        try:
            feature_names: npt.NDArray[np.object_] = (
                self.native_estimator.get_feature_names_out()
            )
        except AttributeError:
            try:
                n_features = self.native_estimator.n_features
            except AttributeError:
                msg = (
                    f"native vectorizer {type(self.native_estimator).__name__} "
                    "has no method get_feature_names_out() or attribute n_features"
                )
                raise TypeError(msg) from None
            else:
                return pd.RangeIndex(n_features)
        else:
            # see PolynomialTransformerWrapperDF._get_features_out
            features_out: pd.Index = pd.Index(feature_names)
            return features_out

    # noinspection PyPep8Naming
    def _adjust_X_type_for_delegate(self, X: pd.DataFrame) -> npt.NDArray[Any]:
        if len(X.columns) != 1:
            msg = f"arg X expected to have exactly 1 column but has {len(X.columns)}"
            raise ValueError(msg)
        return cast("npt.NDArray[Any]", X.iloc[:, 0].values)


#
# Auxiliary functions
#


def _slice_not_empty(s: slice) -> bool:
    if s.start is None:
        return s.stop is None or s.stop > 0
    if s.stop is None:
        return True
    return s.stop > s.start  # type: ignore[no-any-return]
