# Copyright (C) 2019-2026 Boston Consulting Group

"""
Tests of the exceptions raised by the DF wrappers and their helper functions.
"""

import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import Ridge

from sklearndf._util import hstack_frames
from sklearndf.regression import RandomForestRegressorDF, RidgeDF
from sklearndf.wrapper import RegressorWrapperDF


def test_attribute_access() -> None:
    """
    Test that wrappers forward public attributes to the native estimator.

    Attributes that neither the wrapper nor the native estimator have raise an
    :class:`AttributeError`, both for public and for private names.
    """
    regressor = RandomForestRegressorDF(n_estimators=3)

    # a public attribute of the native estimator
    assert regressor.n_estimators == 3
    assert regressor.criterion == RandomForestRegressor().criterion

    for name in ["no_such_attribute", "_no_such_attribute"]:
        with pytest.raises(AttributeError, match=name):
            getattr(regressor, name)
        assert not hasattr(regressor, name)


def test_missing_native_class() -> None:
    """
    Test that a wrapper class without a native class cannot be instantiated.
    """
    with pytest.raises(
        TypeError,
        match=(
            r"^cannot instantiate wrapper class RegressorWrapperDF: need to specify "
            r"class argument 'native' in class definition$"
        ),
    ):
        RegressorWrapperDF()


def test_features_in_not_fitted() -> None:
    """
    Test that the input features of an unfitted wrapper are not available.

    The public property raises an :class:`AttributeError`; the private accessor
    used by the wrapper implementations raises a
    :class:`~sklearn.exceptions.NotFittedError`, which is also an
    :class:`AttributeError`.
    """
    regressor = RandomForestRegressorDF()

    with pytest.raises(AttributeError):
        _ = regressor.feature_names_in_

    with pytest.raises(
        NotFittedError, match=r"^RandomForestRegressorDF is not fitted$"
    ):
        regressor._get_features_in()  # noqa: SLF001 (testing the private accessor)


def test_output_names_without_outputs() -> None:
    """
    Test that a supervised learner fitted without outputs has no output names.
    """
    features = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [0.0, 1.0, 0.0]})
    native = Ridge().fit(features.to_numpy(), [1.0, 2.0, 3.0])

    regressor = RidgeDF.from_fitted(native, features_in=features.columns)
    with pytest.raises(
        RuntimeError, match=r"^supervised learners must be fitted to outputs$"
    ):
        _ = regressor.output_names_

    regressor = RidgeDF.from_fitted(
        native, features_in=features.columns, output_names=["y"]
    )
    assert regressor.output_names_ == ["y"]


def test_hstack_frames_prefixes() -> None:
    """
    Test that :func:`.hstack_frames` requires one prefix per frame.
    """
    frames = [pd.DataFrame({"a": [1, 2]}), pd.DataFrame({"b": [3, 4]})]

    stacked = hstack_frames(frames, prefixes=["x", "y"])
    assert list(stacked.columns) == ["x__a", "y__b"]

    with pytest.raises(
        ValueError,
        match=r"^number of prefixes \(1\) must match number of frames \(2\)$",
    ):
        hstack_frames(frames, prefixes=["x"])
