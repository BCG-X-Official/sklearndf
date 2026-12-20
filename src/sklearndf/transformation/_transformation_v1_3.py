# Copyright (C) 2019-2026 Boston Consulting Group

"""
Core implementation of :mod:`sklearndf.transformation` loaded
from sklearn 1.3 onwards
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
