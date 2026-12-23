# Copyright (C) 2019-2026 Boston Consulting Group

"""
Tests of the bugs found by type checking against the real types of the dependencies.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from sklearndf.clustering import KMeansDF
from sklearndf.pipeline import (
    ClusterPipelineDF,
    FeatureUnionDF,
    RegressorPipelineDF,
)
from sklearndf.regression import LinearRegressionDF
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


def test_supervised_pipeline_score_requires_y(x_frame: pd.DataFrame) -> None:
    """
    Test that scoring a supervised learner pipeline without a target fails.
    """
    pipeline = RegressorPipelineDF(regressor=LinearRegressionDF())
    with pytest.raises(ValueError, match=r"^arg y must not be None$"):
        pipeline.score(x_frame)
