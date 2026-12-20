# Copyright (C) 2019-2026 Boston Consulting Group

"""
Core implementation of :mod:`sklearndf.regression` loaded
from sklearn 0.22 onwards
"""

import logging

from sklearn.ensemble import StackingRegressor

from sklearndf.wrapper.stacking import StackingRegressorWrapperDF

log = logging.getLogger(__name__)

__all__ = ["StackingRegressorDF"]


#
# Class definitions
#


class StackingRegressorDF(
    StackingRegressorWrapperDF[StackingRegressor], native=StackingRegressor
):
    """
    DataFrame wrapper of :class:`~sklearn.ensemble.StackingRegressor`.
    """
