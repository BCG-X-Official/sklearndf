# Copyright (C) 2019-2026 Boston Consulting Group

"""
Tests of the bugs found by type checking against the real types of the dependencies.
"""

import warnings
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from sklearndf.clustering import KMeansDF
from sklearndf.pipeline import (
    ClusterPipelineDF,
    FeatureUnionDF,
    RegressorPipelineDF,
)
from sklearndf.regression import IsotonicRegressionDF, LinearRegressionDF
from sklearndf.transformation import StandardScalerDF
from sklearndf.wrapper.numpy import TransformerNPDF


@pytest.fixture
def x_frame() -> pd.DataFrame:
    """
    Provide a data frame with four rows and two feature columns.
    """
    return pd.DataFrame({"a": [1.0, 2.0, 3.0, 5.0], "b": [4.0, 5.0, 7.0, 6.0]})


@pytest.fixture
def y_series() -> pd.Series:
    """
    Provide a target series for the features of :func:`x_frame`.
    """
    return pd.Series([1.0, 2.0, 3.0, 4.0], name="y")


def test_transformer_np_df_transform(x_frame: pd.DataFrame) -> None:
    """
    Test that ``TransformerNPDF.transform`` transforms with its delegate.

    It used to call the delegate's ``predict`` method, which transformers lack.
    """
    adapter = TransformerNPDF(StandardScalerDF(), column_names=["a", "b"])
    x = x_frame.to_numpy()
    adapter.fit(x)
    pd.testing.assert_frame_equal(
        adapter.transform(x), adapter.delegate.transform(x_frame)
    )


def test_cluster_pipeline_labels(x_frame: pd.DataFrame) -> None:
    """
    Test the ``labels_`` property of a fitted ``ClusterPipelineDF``.

    It used to raise a :class:`TypeError`, as the pipeline declared ``_get_labels``
    as a property instead of a method.
    """
    pipeline = ClusterPipelineDF(
        preprocessing=StandardScalerDF(),
        clusterer=KMeansDF(n_clusters=2, n_init=1, random_state=42),
    ).fit(x_frame)
    pd.testing.assert_series_equal(pipeline.labels_, pipeline.clusterer.labels_)


def test_feature_union_all_dropped(x_frame: pd.DataFrame) -> None:
    """
    Test the output features of a ``FeatureUnionDF`` whose transformers are dropped.

    They used to raise a :class:`TypeError`, as ``pandas.Index`` requires data.
    """
    feature_union = FeatureUnionDF([("scaled", "drop")]).fit(x_frame)
    assert feature_union.feature_names_out_.empty


def test_reordered_columns_no_warning(
    x_frame: pd.DataFrame, y_series: pd.Series
) -> None:
    """
    Test that reordering the columns of the input of a fitted wrapper does not warn.

    Wrappers reorder the columns with ``DataFrame.reindex``, whose ``copy`` argument
    they used to pass, which is deprecated in pandas 3.
    """
    regressor = LinearRegressionDF().fit(x_frame, y_series)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        prediction = regressor.predict(x_frame.loc[:, ["b", "a"]])
    np.testing.assert_allclose(prediction, regressor.predict(x_frame))


def test_equal_columns_not_copied(x_frame: pd.DataFrame, y_series: pd.Series) -> None:
    """
    Test that a fitted wrapper passes on an input with equal columns without a copy.

    The columns are equal to the features the wrapper was fitted with, but not the
    identical index object. Reindexing such an input copied it with pandas < 3.
    """
    regressor = LinearRegressionDF().fit(x_frame, y_series)
    x_equal = pd.DataFrame(x_frame.to_numpy(), columns=list(x_frame.columns))
    assert not x_equal.columns.is_(regressor.feature_names_in_)

    passed_on: list[pd.DataFrame] = []
    native_predict = regressor.native_estimator.predict

    def _predict(X: pd.DataFrame) -> npt.NDArray[Any]:
        passed_on.append(X)
        return cast("npt.NDArray[Any]", native_predict(X))

    regressor.native_estimator.predict = _predict
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        regressor.predict(x_equal)
    assert passed_on[0] is x_equal


def test_equal_columns_not_copied_inverse(x_frame: pd.DataFrame) -> None:
    """
    Test that the input of an inverse transform with equal columns is not copied.

    The columns are equal to the output features of the transformer, but not the
    identical index object. Reindexing such an input copied it with pandas < 3.
    """
    scaler = StandardScalerDF().fit(x_frame)
    x_equal = pd.DataFrame(x_frame.to_numpy(), columns=list(x_frame.columns))
    assert not x_equal.columns.is_(scaler.feature_names_out_)

    passed_on: list[npt.NDArray[Any]] = []
    native_inverse_transform = scaler.native_estimator.inverse_transform

    def _inverse_transform(X: npt.NDArray[Any]) -> npt.NDArray[Any]:
        passed_on.append(X)
        return cast("npt.NDArray[Any]", native_inverse_transform(X))

    scaler.native_estimator.inverse_transform = _inverse_transform
    scaler.inverse_transform(x_equal)
    assert np.shares_memory(passed_on[0], x_equal.to_numpy())


def test_isotonic_regression_sparse_column() -> None:
    """
    Test fitting an isotonic regression on a single sparse column.

    It used to raise an :class:`AttributeError`, as the wrapper called ``ravel`` on
    the sparse matrix it converted the column to.
    """
    values = [0.0] * 8 + [1.0, 2.0]
    x_sparse = pd.DataFrame({"a": pd.arrays.SparseArray(values, fill_value=0.0)})
    x_dense = pd.DataFrame({"a": values})
    y = pd.Series(np.arange(10.0), name="y")
    prediction = IsotonicRegressionDF().fit(x_sparse, y).predict(x_sparse)
    np.testing.assert_allclose(
        prediction, IsotonicRegressionDF().fit(x_dense, y).predict(x_dense)
    )


def test_supervised_pipeline_score_requires_y(x_frame: pd.DataFrame) -> None:
    """
    Test that scoring a supervised learner pipeline without a target fails early.

    The pipeline raises the error itself, before running the preprocessing step,
    instead of leaving it to the final estimator.
    """
    pipeline = RegressorPipelineDF(
        preprocessing=StandardScalerDF(), regressor=LinearRegressionDF()
    )
    # the pipeline is not fitted: preprocessing the input would fail
    with pytest.raises(ValueError, match=r"^arg y must not be None$"):
        pipeline.score(x_frame)
