# Copyright (C) 2019-2026 Boston Consulting Group

"""
Core implementation of :mod:`sklearndf.transformation` loaded
from sklearn 0.22 onwards
"""

import logging

from sklearn.impute import KNNImputer

from .wrapper import ImputerWrapperDF

log = logging.getLogger(__name__)

__all__ = ["KNNImputerDF"]


#
# impute
#


class KNNImputerDF(ImputerWrapperDF[KNNImputer], native=KNNImputer):
    """
    DataFrame wrapper of :class:`~sklearn.impute.KNNImputer`.
    """
