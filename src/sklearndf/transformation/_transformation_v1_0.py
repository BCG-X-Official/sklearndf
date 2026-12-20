# Copyright (C) 2019-2026 Boston Consulting Group

"""
Core implementation of :mod:`sklearndf.transformation` loaded
from sklearn 1.0 onwards
"""

import logging

from sklearn.preprocessing import SplineTransformer

from .wrapper import PolynomialTransformerWrapperDF

log = logging.getLogger(__name__)

__all__ = ["SplineTransformerDF"]

#
# preprocessing
#


class SplineTransformerDF(
    PolynomialTransformerWrapperDF[SplineTransformer], native=SplineTransformer
):
    """
    DataFrame wrapper of :class:`~sklearn.preprocessing.SplineTransformer`.
    """
