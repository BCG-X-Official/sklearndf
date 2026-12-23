# Copyright (C) 2019-2026 Boston Consulting Group

"""
Classes of :mod:`sklearndf.classification` introduced in scikit-learn 1.0.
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
