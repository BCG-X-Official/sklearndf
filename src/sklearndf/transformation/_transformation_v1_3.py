# Copyright (C) 2019-2026 Boston Consulting Group

"""
Classes of :mod:`sklearndf.transformation` introduced in scikit-learn 1.3.
"""

import logging

from sklearn.preprocessing import TargetEncoder

from .wrapper import ColumnPreservingTransformerWrapperDF

log = logging.getLogger(__name__)

__all__ = [
    "TargetEncoderDF",
]

#
# preprocessing
#


class TargetEncoderDF(
    ColumnPreservingTransformerWrapperDF[TargetEncoder], native=TargetEncoder
):
    """
    DataFrame wrapper of :class:`~sklearn.preprocessing.TargetEncoder`.
    """
