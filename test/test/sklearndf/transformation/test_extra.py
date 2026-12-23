# Copyright (C) 2019-2026 Boston Consulting Group

"""
Tests of the feature selectors in :mod:`sklearndf.transformation.extra`.
"""

import contextlib
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor
from packaging.version import Version

from sklearndf import TransformerDF
from sklearndf.pipeline import PipelineDF
from sklearndf.regression import RandomForestRegressorDF
from sklearndf.regression.extra import LGBMRegressorDF
from sklearndf.transformation import SimpleImputerDF
from sklearndf.transformation.extra import BoostAGrootaDF, BorutaDF, GrootCVDF, LeshyDF
from sklearndf.wrapper import MetaEstimatorWrapperDF, MissingEstimator

# get the version of the arfs package
__arfs_version__: Version | None
try:
    import arfs

    # get the version of the arfs package
    __arfs_version__ = Version(arfs.__version__)
except ImportError:
    __arfs_version__ = None

__arfs_1_1__ = Version("1.1")

# set up a regressors for use in the feature selection tests

regressor_params: dict[str, Any] = {
    "max_depth": 5,
    "n_jobs": -3,
    "random_state": 42,
    "n_estimators": 100,
}
lgbm_regressor = LGBMRegressor(**regressor_params)
lgbm_regressor_df = LGBMRegressorDF(**regressor_params)

parametrize_feature_selector_cls: Callable[
    [Callable[..., None]], Callable[..., None]
] = pytest.mark.parametrize(
    # the class/parameter combinations to test for feature selection
    argnames=("feature_selector_cls", "feature_selector_params"),
    argvalues=[
        (cls, params)
        for cls, params in [
            # Boruta selector
            (
                BorutaDF,
                {
                    "estimator": RandomForestRegressorDF(
                        max_depth=5, n_jobs=-3, random_state=42, n_estimators=100
                    )
                },
            ),
            # Various ARFS selectors
            (LeshyDF, {"estimator": lgbm_regressor, "random_state": 42, "perc": 90}),
            (LeshyDF, {"estimator": lgbm_regressor_df, "random_state": 42, "perc": 90}),
            (
                BoostAGrootaDF,
                (
                    {"est": lgbm_regressor, "cutoff": 1.1}
                    if __arfs_version__ is None or __arfs_version__ < __arfs_1_1__
                    else {"estimator": lgbm_regressor, "cutoff": 1.1}
                ),
            ),
            (GrootCVDF, {}),
        ]
        if not issubclass(cls.__wrapped__, MissingEstimator)
    ],
)


#
# Test the feature selection classes
#


def test_arfs_meta_estimators() -> None:
    """
    Test that only the ARFS selectors with a delegate estimator are meta-estimators.
    """
    assert issubclass(LeshyDF, MetaEstimatorWrapperDF)
    assert issubclass(BoostAGrootaDF, MetaEstimatorWrapperDF)
    # GrootCV has no delegate estimator
    assert not issubclass(GrootCVDF, MetaEstimatorWrapperDF)


@parametrize_feature_selector_cls
def test_feature_selection_df(
    feature_selector_cls: type[TransformerDF], feature_selector_params: dict[str, Any]
) -> None:
    """
    Test feature selection with Boruta or ARFS on a synthetic dataset.

    :param feature_selector_cls: The feature selector class to test.
    :param feature_selector_params: The parameters to use for the feature selector.
    """
    rng = np.random.default_rng(seed=42)
    df = pd.DataFrame(data=rng.standard_normal((100, 5)), columns=list("abcde"))
    x = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    feature_selector = feature_selector_cls(**feature_selector_params)
    feature_selector.fit(x, y)
    assert set(feature_selector.feature_names_out_) <= {"a", "b", "c", "d", "e"}


@parametrize_feature_selector_cls
def test_feature_selection_pipeline_df(
    feature_selector_cls: type[TransformerDF],
    feature_selector_params: dict[str, Any],
    diabetes_df: pd.DataFrame,
    diabetes_target: str,
) -> None:
    """
    Test feature selection with Boruta or ARFS in a pipeline, on the diabetes dataset.

    The key features ``bmi``, ``bp`` and ``s5`` must be selected, and at most two
    other features.

    :param feature_selector_cls: The feature selector class to test.
    :param feature_selector_params: The parameters to use for the feature selector.
    :param diabetes_df: The diabetes dataset.
    :param diabetes_target: The diabetes target column.
    """
    feature_selector = feature_selector_cls(**feature_selector_params)

    diabetes_df = diabetes_df.sample(frac=0.5, random_state=42)

    feature_selection_pipeline = PipelineDF(
        steps=[
            (
                "preprocess",
                PipelineDF(
                    steps=[
                        ("imputer", SimpleImputerDF()),
                    ]
                ),
            ),
            ("selector", feature_selector),
        ]
    )

    x = diabetes_df.drop(columns=diabetes_target)
    y = diabetes_df.loc[:, diabetes_target]

    feature_selection_pipeline.fit(x, y)

    selected_features = set(feature_selection_pipeline.feature_names_out_)
    # not all feature selectors have attribute selected_features_
    with contextlib.suppress(AttributeError):
        assert selected_features == set(feature_selector.selected_features_)

    assert {"bmi", "bp", "s5"}.issubset(selected_features), (
        "key features have been selected"
    )

    assert len(selected_features) <= 5, "no more than 5 features were selected"

    assert (selected_features - {"bmi", "bp", "s5"}).issubset(
        {"sex", "s1", "s2", "s3", "s6"}
    ), "additional selected features were not completely irrelevant"
