# Copyright (C) 2019-2026 Boston Consulting Group

"""
Classes of :mod:`sklearndf.regression` introduced in scikit-learn 0.23.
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
