# Copyright (C) 2019-2026 Boston Consulting Group

"""
Additional implementation of :mod:`sklearndf.classification` loaded
from sklearn 1.0 onwards
"""

import logging

from sklearn.ensemble import HistGradientBoostingClassifier

from sklearndf.wrapper import ClassifierWrapperDF

log = logging.getLogger(__name__)

__all__ = ["HistGradientBoostingClassifierDF"]


#
# ensemble
#


class HistGradientBoostingClassifierDF(
    ClassifierWrapperDF[HistGradientBoostingClassifier],
    native=HistGradientBoostingClassifier,
):
    """
    DataFrame wrapper of :class:`~sklearn.ensemble.HistGradientBoostingClassifier`.
    """
