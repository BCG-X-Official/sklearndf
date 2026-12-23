# Copyright (C) 2019-2026 Boston Consulting Group

"""
Shared fixtures for the sklearndf unit tests.

The fixtures provide the diabetes and iris datasets, and a small data set with
categorical features.
"""

import logging

import numpy as np
import pandas as pd

# noinspection PyPackageRequirements
import pytest
import sklearn
from sklearn import datasets
from sklearn.utils import Bunch

from sklearndf.transformation import OneHotEncoderDF

logging.basicConfig(level=logging.DEBUG)
log = logging.getLogger(__name__)

UNSUPPORTED_SKLEARN_PACKAGES = [
    sklearn.manifold,
    sklearn.neighbors,
    sklearn.feature_extraction.image,
]


@pytest.fixture
def diabetes_target() -> str:
    """
    Return the name of the target column of the diabetes dataset.
    """
    return "disease_progression_1yr"


@pytest.fixture
def iris_target_name() -> str:
    """
    Return the name of the target column of the iris dataset.
    """
    return "species"


@pytest.fixture
def n_jobs() -> int:
    """
    Return the number of parallel jobs to use in tests: all CPUs but two.
    """
    return -3


@pytest.fixture
def diabetes_df(diabetes_target: str) -> pd.DataFrame:
    """
    Provide the scikit-learn diabetes dataset as a data frame.

    The target is the last column, and the ``sex`` feature is categorical.
    """
    #  load sklearn test-data and convert to pd
    diabetes: Bunch
    diabetes = datasets.load_diabetes(scaled=False)

    return pd.DataFrame(
        data=np.c_[diabetes.data, diabetes.target],
        columns=[*map(str, diabetes.feature_names), diabetes_target],
    ).astype(dtype={"sex": "category"})


@pytest.fixture
def diabetes_features(diabetes_df: pd.DataFrame, diabetes_target: str) -> pd.DataFrame:
    """
    Provide the features of the diabetes dataset, without the target column.
    """
    return diabetes_df.drop(labels=[diabetes_target], axis=1)


@pytest.fixture
def diabetes_target_sr(diabetes_df: pd.DataFrame, diabetes_target: str) -> pd.Series:
    """
    Provide the target of the diabetes dataset as a series.
    """
    return diabetes_df.loc[:, diabetes_target]


@pytest.fixture
def diabetes_target_df(diabetes_df: pd.DataFrame, diabetes_target: str) -> pd.DataFrame:
    """
    Provide a target with two columns for the diabetes dataset.

    The second column is the original target multiplied by two, for tests of
    multi-output regressors.
    """
    target = diabetes_df.loc[:, [diabetes_target]]
    target.loc[:, f"{diabetes_target}_2"] = target.loc[:, diabetes_target] * 2
    return target


@pytest.fixture
def iris_dataset() -> Bunch:
    """
    Return the iris dataset as loaded by scikit-learn.
    """
    return datasets.load_iris()


@pytest.fixture
def iris_df(iris_dataset: Bunch, iris_target_name: str) -> pd.DataFrame:
    """
    Provide the iris dataset as a data frame.

    The target is the last column, holding the numerical index of each class.
    """
    #  convert sklearn iris data set to data frame
    return pd.DataFrame(
        data=np.c_[iris_dataset.data, iris_dataset.target],
        columns=[*map(str, iris_dataset.feature_names), iris_target_name],
    )


@pytest.fixture
def iris_features(iris_df: pd.DataFrame, iris_target_name: str) -> pd.DataFrame:
    """
    Provide the features of the iris dataset, without the target column.
    """
    return iris_df.drop(labels=[iris_target_name], axis=1)


@pytest.fixture
def iris_target_sr(
    iris_dataset: Bunch, iris_df: pd.DataFrame, iris_target_name: str
) -> pd.Series:
    """
    Provide the target of the iris dataset as a series of class names.
    """
    # replace numerical targets with actual class labels
    target: pd.Series = iris_df.loc[:, iris_target_name].apply(
        lambda x: iris_dataset.target_names[int(x)]
    )
    return target


@pytest.fixture
def iris_targets_df(iris_df: pd.DataFrame, iris_target_name: str) -> pd.DataFrame:
    """
    Provide a multi-output target for the iris dataset.

    The data frame has the numerical target column twice.
    """
    return iris_df.loc[:, [iris_target_name, iris_target_name]]


@pytest.fixture
def iris_targets_binary_df(iris_target_sr: pd.Series) -> pd.DataFrame:
    """
    Provide the one-hot encoded iris class names, with one binary column per class.
    """
    return (
        OneHotEncoderDF(sparse_output=False)
        .fit_transform(X=iris_target_sr.to_frame())
        .astype(int)
    )


@pytest.fixture
def test_data_categorical() -> pd.DataFrame:
    """
    Provide a small data frame with three categorical columns and three rows.
    """
    return pd.DataFrame(
        data=[
            ["yes", "red", "child"],
            ["yes", "blue", "father"],
            ["no", "green", "mother"],
        ],
        columns=["a", "b", "c"],
    )
