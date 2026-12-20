# Copyright (C) 2019-2026 Boston Consulting Group

"""
Additional implementation of :mod:`sklearndf.regression` loaded
from sklearn 1.0 onwards
"""

import logging

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor

from sklearndf.wrapper import RegressorWrapperDF

log = logging.getLogger(__name__)

__all__ = ["HistGradientBoostingRegressorDF", "QuantileRegressorDF"]


#
# ensemble
#


class HistGradientBoostingRegressorDF(
    RegressorWrapperDF[HistGradientBoostingRegressor],
    native=HistGradientBoostingRegressor,
):
    """
    DataFrame wrapper of :class:`~sklearn.ensemble.HistGradientBoostingRegressor`.
    """


#
# linear model
#


class QuantileRegressorDF(
    RegressorWrapperDF[QuantileRegressor], native=QuantileRegressor
):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.QuantileRegressor`.
    """
