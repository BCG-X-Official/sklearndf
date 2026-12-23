# Copyright (C) 2019-2026 Boston Consulting Group

"""
Characterisation tests of the conversions of predictions and inputs by the wrappers.

The tests cover every branch of the conversion of native predictions to series and
data frames, and of the conversion of numpy inputs to data frames by the numpy
adapters, so that these conversions can be restructured safely.
"""

import re

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sklearndf.regression import LinearRegressionDF
from sklearndf.wrapper.numpy import RegressorNPDF

# the tests call the private conversion methods directly
# ruff: noqa: SLF001


@pytest.fixture
def x_frame() -> pd.DataFrame:
    """
    Provide a data frame with three rows and two feature columns.
    """
    return pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]}, index=[7, 8, 9])


def _fitted_regressor(
    x: pd.DataFrame, y: pd.Series | pd.DataFrame
) -> LinearRegressionDF:
    return LinearRegressionDF().fit(x, y)


def test_prediction_unfitted(x_frame: pd.DataFrame) -> None:
    """
    Test that predictions of an unfitted learner get default output names.
    """
    regressor = LinearRegressionDF()

    single = regressor._prediction_to_series_or_frame(x_frame, np.array([1, 2, 3]))
    assert isinstance(single, pd.Series)
    assert single.name == "prediction"
    assert single.index.equals(x_frame.index)

    multi = regressor._prediction_to_series_or_frame(
        x_frame, np.array([[1, 2], [3, 4], [5, 6]])
    )
    assert isinstance(multi, pd.DataFrame)
    assert multi.columns.to_list() == ["prediction_0", "prediction_1"]
    assert multi.index.equals(x_frame.index)


def test_prediction_single_output(x_frame: pd.DataFrame) -> None:
    """
    Test the conversion of single-output predictions of a fitted learner.

    Numpy arrays, series and data frames are named after the output; predictions with
    the wrong number of outputs are rejected.
    """
    regressor = _fitted_regressor(x_frame, pd.Series([1.0, 2.0, 4.0], name="target"))

    from_array = regressor._prediction_to_series_or_frame(x_frame, np.array([1, 2, 3]))
    assert isinstance(from_array, pd.Series)
    assert from_array.name == "target"
    assert from_array.index.equals(x_frame.index)

    from_series = regressor._prediction_to_series_or_frame(
        x_frame, pd.Series([1, 2, 3], name="other")
    )
    assert isinstance(from_series, pd.Series)
    assert from_series.name == "target"

    from_frame = regressor._prediction_to_series_or_frame(
        x_frame, pd.DataFrame({"other": [1, 2, 3]})
    )
    assert isinstance(from_frame, pd.DataFrame)
    assert from_frame.columns.to_list() == ["target"]

    with pytest.raises(
        ValueError, match=r"^expected 1 predictions, but got 2 predictions$"
    ):
        regressor._prediction_to_series_or_frame(
            x_frame, np.array([[1, 2], [3, 4], [5, 6]])
        )


def test_prediction_multi_output(x_frame: pd.DataFrame) -> None:
    """
    Test the conversion of multi-output predictions of a fitted learner.
    """
    regressor = _fitted_regressor(
        x_frame, pd.DataFrame({"t1": [1.0, 2.0, 4.0], "t2": [0.0, 1.0, 0.0]})
    )

    from_array = regressor._prediction_to_series_or_frame(
        x_frame, np.array([[1, 2], [3, 4], [5, 6]])
    )
    assert isinstance(from_array, pd.DataFrame)
    assert from_array.columns.to_list() == ["t1", "t2"]
    assert from_array.index.equals(x_frame.index)

    with pytest.raises(
        ValueError, match=r"^expected 2 predictions, but got 1 prediction$"
    ):
        regressor._prediction_to_series_or_frame(x_frame, np.array([1, 2, 3]))

    with pytest.raises(
        ValueError, match=r"^expected 2 predictions, but got 1 prediction$"
    ):
        regressor._prediction_to_series_or_frame(x_frame, np.array([[1], [2], [3]]))

    with pytest.raises(
        ValueError, match=r"^expected 2 predictions, but got 3 predictions$"
    ):
        regressor._prediction_to_series_or_frame(x_frame, np.ones((3, 3)))


def test_prediction_invalid(x_frame: pd.DataFrame) -> None:
    """
    Test that predictions of the wrong length, dimensions or type are rejected.
    """
    regressor = LinearRegressionDF()

    with pytest.raises(
        ValueError,
        match=re.escape("length of prediction (2) does not match length of X (3)"),
    ):
        regressor._prediction_to_series_or_frame(x_frame, np.array([1, 2]))

    with pytest.raises(
        ValueError,
        match=(
            r"^got 3-dimensional prediction, but expected 1- or 2-dimensional "
            r"prediction$"
        ),
    ):
        regressor._prediction_to_series_or_frame(x_frame, np.ones((3, 1, 1)))

    class _ArrayLike:
        # an object with a length and dimensions, but not an array, series or frame
        ndim = 1

        def __len__(self) -> int:
            return 3

    with pytest.raises(
        TypeError, match=r"^unexpected data type returned as prediction: _ArrayLike$"
    ):
        regressor._prediction_to_series_or_frame(
            x_frame,
            # deliberately pass an unsupported type
            _ArrayLike(),  # type: ignore[arg-type]
        )


def test_ensure_x_frame_pandas(x_frame: pd.DataFrame) -> None:
    """
    Test that the numpy adapters pass on pandas inputs with the expected columns.
    """
    adapter = RegressorNPDF(LinearRegressionDF(), column_names=["a", "b"])
    assert adapter._ensure_X_frame(x_frame) is x_frame

    with pytest.raises(
        ValueError, match=re.escape("expected column names ['a', 'b'] but got ['a']")
    ):
        adapter._ensure_X_frame(x_frame[["a"]])

    series_adapter = RegressorNPDF(LinearRegressionDF(), column_names=lambda: ["a"])
    frame = series_adapter._ensure_X_frame(x_frame["a"])
    assert frame.columns.to_list() == ["a"]

    with pytest.raises(ValueError, match=r"^expected column name a but got b$"):
        series_adapter._ensure_X_frame(x_frame["b"])

    # without column names, any series or data frame is accepted
    unnamed_adapter = RegressorNPDF(LinearRegressionDF())
    assert unnamed_adapter._ensure_X_frame(x_frame) is x_frame
    assert unnamed_adapter._ensure_X_frame(x_frame["b"]).columns.to_list() == ["b"]


def test_ensure_x_frame_arrays() -> None:
    """
    Test that the numpy adapters convert arrays and sparse matrices to data frames.
    """
    adapter = RegressorNPDF(LinearRegressionDF(), column_names=["a", "b"])
    array = np.array([[1.0, 2.0], [3.0, 4.0]])

    frame = adapter._ensure_X_frame(array)
    assert frame.columns.to_list() == ["a", "b"]
    np.testing.assert_array_equal(frame.to_numpy(), array)

    sparse_frame = adapter._ensure_X_frame(sparse.csr_matrix(array))
    assert sparse_frame.columns.to_list() == ["a", "b"]
    assert all(isinstance(dtype, pd.SparseDtype) for dtype in sparse_frame.dtypes)

    unnamed = RegressorNPDF(LinearRegressionDF())._ensure_X_frame(array)
    assert unnamed.columns.equals(pd.RangeIndex(2))

    with pytest.raises(TypeError, match=r"^expected 2-dimensional array but got 1"):
        adapter._ensure_X_frame(np.array([1.0, 2.0]))

    with pytest.raises(ValueError, match=r"^expected 2 columns but got 3$"):
        adapter._ensure_X_frame(np.ones((2, 3)))

    with pytest.raises(
        TypeError,
        match=(
            r"^expected numpy array, sparse matrix, pandas series or data frame but "
            r"got a list$"
        ),
    ):
        # deliberately pass an unsupported type
        adapter._ensure_X_frame([[1.0, 2.0]])  # type: ignore[arg-type]
