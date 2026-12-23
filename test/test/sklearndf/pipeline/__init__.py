# Copyright (C) 2019-2026 Boston Consulting Group

"""
Tests of the pipelines in :mod:`sklearndf.pipeline`.
"""

from collections.abc import Sequence

import pandas as pd

from sklearndf import TransformerDF
from sklearndf.transformation import (
    ColumnTransformerDF,
    OneHotEncoderDF,
    SimpleImputerDF,
)

STEP_IMPUTE = "impute"
STEP_ONE_HOT_ENCODE = "one-hot-encode"


def make_simple_transformer(
    impute_median_columns: Sequence[str] | pd.Index | None = None,
    one_hot_encode_columns: Sequence[str] | pd.Index | None = None,
) -> TransformerDF:
    """
    Make a column transformer that imputes and one-hot encodes the given columns.

    Columns in ``impute_median_columns`` are imputed with their median, and columns
    in ``one_hot_encode_columns`` are one-hot encoded.

    :param impute_median_columns: the columns to impute with their median
    :param one_hot_encode_columns: the columns to one-hot encode
    :return: the column transformer
    """
    column_transforms = []

    if impute_median_columns is not None and len(impute_median_columns) > 0:
        column_transforms.append(
            (STEP_IMPUTE, SimpleImputerDF(strategy="median"), impute_median_columns)
        )

    if one_hot_encode_columns is not None and len(one_hot_encode_columns) > 0:
        column_transforms.append(
            (
                STEP_ONE_HOT_ENCODE,
                OneHotEncoderDF(sparse=False, handle_unknown="ignore"),
                one_hot_encode_columns,
            )
        )

    return ColumnTransformerDF(transformers=column_transforms)
