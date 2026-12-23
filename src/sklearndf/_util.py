# Copyright (C) 2019-2026 Boston Consulting Group

"""
Auxiliary functions for internal use.
"""

import math
import numbers
from collections.abc import Sequence
from typing import Any, cast

import pandas as pd
from scipy import sparse

# the auxiliary functions are used across sklearndf, but are not part of its public API:
# this module is not imported into any public module
__all__ = [
    "hstack_frames",
    "is_scalar_nan",
    "is_sparse_frame",
    "remove_invalid_lgbm_type_hint",
    "sparse_frame_density",
    "sparse_frame_from_spmatrix",
    "sparse_frame_to_coo",
]


def hstack_frames(
    frames: list[pd.DataFrame],
    *,
    prefixes: list[str] | None = None,
) -> pd.DataFrame:
    """
    Stack data frames horizontally.

    :param frames: the data frames to stack
    :param prefixes: an optional list of prefixes to use for the columns of each data
        frame in arg ``frames``, separated from the column names by ``__``; must have
        the same length as arg ``frames``
    :return: the stacked data frame
    :raises ValueError: the number of prefixes does not match the number of frames
    """
    if prefixes is not None:
        if len(prefixes) != len(frames):
            msg = (
                f"number of prefixes ({len(prefixes)}) must match number of frames "
                f"({len(frames)})"
            )
            raise ValueError(msg)
        frames = [
            frame.add_prefix(f"{prefix}__")
            for frame, prefix in zip(frames, prefixes, strict=True)
        ]
    return pd.concat(frames, axis=1)


def is_sparse_frame(frame: pd.DataFrame) -> bool:
    """
    Check if a data frame contains sparse columns.

    :param frame: the data frame to check
    :return: ``True`` if the data frame contains sparse columns; ``False`` otherwise
    """
    return any(isinstance(dtype, pd.SparseDtype) for dtype in frame.dtypes)


def sparse_frame_density(frame: pd.DataFrame) -> float:
    """
    Compute the density of a data frame.

    The density of a data frame is the average density of its columns.
    The density of a sparse column is the ratio of non-sparse points to total (dense)
    data points.
    The density of a dense column is 1.

    :param frame: a data frame
    :return: the density of the data frame
    """

    def _density(sr: pd.Series) -> float:
        if isinstance(sr.dtype, pd.SparseDtype):
            # pandas-stubs declares the sparse accessor without a type
            return cast("float", sr.sparse.density)  # type: ignore[attr-defined]
        return 1.0

    return sum(_density(sr) for _, sr in frame.items()) / len(frame.columns)


def sparse_frame_from_spmatrix(
    data: sparse.spmatrix,
    *,
    index: pd.Index | None = None,
    columns: pd.Index | Sequence[str] | None = None,
) -> pd.DataFrame:
    """
    Create a data frame with sparse columns from a sparse matrix.

    :param data: the sparse matrix
    :param index: the row index of the data frame (default: a range index)
    :param columns: the column names of the data frame (default: a range index)
    :return: the data frame with sparse columns
    """
    # pandas-stubs declares the sparse accessor without a type
    return cast(
        "pd.DataFrame",
        pd.DataFrame.sparse.from_spmatrix(  # type: ignore[attr-defined]
            data, index=index, columns=columns
        ),
    )


def sparse_frame_to_coo(frame: pd.DataFrame) -> sparse.coo_matrix:
    """
    Convert a data frame with sparse columns to a sparse matrix in COO format.

    :param frame: a data frame whose columns are all sparse
    :return: the sparse matrix
    """
    # pandas-stubs declares the sparse accessor without a type
    return cast(
        "sparse.coo_matrix",
        frame.sparse.to_coo(),  # type: ignore[attr-defined]
    )


def remove_invalid_lgbm_type_hint(lgbm_type: type[Any]) -> None:
    """
    Remove an invalid return annotation from the __sklearn_tags__ of a LightGBM class.

    :param lgbm_type: the LightGBM type to class
    """
    __sklearn_tags__ = getattr(lgbm_type, "__sklearn_tags__", None)
    if __sklearn_tags__ is None:
        return
    __annotations__ = getattr(__sklearn_tags__, "__annotations__", {})
    if __annotations__.get("return") == "_sklearn_Tags":
        # remove an invalid return annotation: _sklearn_Tags is not a valid type
        del __annotations__["return"]


def is_scalar_nan(x: object) -> bool:
    """
    Test if a given value is a scalar that is NaN.

    Example:
    .. code-block:: python

        is_scalar_nan(np.nan)
        # True
        is_scalar_nan(float("nan"))
        # True
        is_scalar_nan(None)
        # False
        is_scalar_nan("")
        # False
        is_scalar_nan([np.nan])
        # False

    :param x: the value to test
    :returns: ``True`` if the value is a scalar NaN, ``False`` otherwise

    """
    return (
        not isinstance(x, numbers.Integral)
        and isinstance(x, numbers.Real)
        and math.isnan(x)
    )
