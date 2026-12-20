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
    """Stub for DF wrapper of class ``PoissonRegressor``"""


class GammaRegressorDF(RegressorWrapperDF[GammaRegressor], native=GammaRegressor):
    """Stub for DF wrapper of class ``GammaRegressor``"""


class TweedieRegressorDF(RegressorWrapperDF[TweedieRegressor], native=TweedieRegressor):
    """Stub for DF wrapper of class ``TweedieRegressor``"""
