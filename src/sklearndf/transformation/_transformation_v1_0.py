# Copyright (C) 2019-2026 Boston Consulting Group

"""
Classes of :mod:`sklearndf.transformation` introduced in scikit-learn 1.0.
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
