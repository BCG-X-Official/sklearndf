# Copyright (C) 2019-2026 Boston Consulting Group

"""
Core implementation of :mod:`sklearndf.regression` loaded
from sklearn 0.23 onwards
"""

import logging

from sklearn.linear_model import GammaRegressor, PoissonRegressor, TweedieRegressor

from sklearndf.wrapper import RegressorWrapperDF

log = logging.getLogger(__name__)

__all__ = [
    "GammaRegressorDF",
    "PoissonRegressorDF",
    "TweedieRegressorDF",
]

#
# type variables
#


#
# Class definitions
#


class PoissonRegressorDF(RegressorWrapperDF[PoissonRegressor], native=PoissonRegressor):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.PoissonRegressor`.
    """


class GammaRegressorDF(RegressorWrapperDF[GammaRegressor], native=GammaRegressor):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.GammaRegressor`.
    """


class TweedieRegressorDF(RegressorWrapperDF[TweedieRegressor], native=TweedieRegressor):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.TweedieRegressor`.
    """
