# Copyright (C) 2019-2026 Boston Consulting Group

"""
Classes of :mod:`sklearndf.transformation` introduced in scikit-learn 0.22.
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
