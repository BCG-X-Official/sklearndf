"""
Additional implementation of :mod:`sklearndf.classification` loaded
from sklearn 1.0 onwards
"""

import logging

from sklearn.model_selection import FixedThresholdClassifier, TunedThresholdClassifierCV

from .wrapper import ThresholdClassifierWrapperDF

log = logging.getLogger(__name__)

__all__ = [
    "FixedThresholdClassifierDF",
    "TunedThresholdClassifierCVDF",
]

#
# threshold classifiers
#


class FixedThresholdClassifierDF(
    ThresholdClassifierWrapperDF[FixedThresholdClassifier],
    native=FixedThresholdClassifier,
):
    """
    Stub for DF wrapper of class ``FixedThresholdClassifier``.
    """


class TunedThresholdClassifierCVDF(
    ThresholdClassifierWrapperDF[TunedThresholdClassifierCV],
    native=TunedThresholdClassifierCV,
):
    """
    Stub for DF wrapper of class ``TunedThresholdClassifierCV``.
    """
