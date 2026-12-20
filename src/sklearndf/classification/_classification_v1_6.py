"""
Additional implementation of :mod:`sklearndf.classification` loaded
from sklearn 1.0 onwards
"""

import logging

from sklearn.semi_supervised import SelfTrainingClassifier

from .wrapper import MetaClassifierWrapperDF

log = logging.getLogger(__name__)

__all__ = [
    "SelfTrainingClassifierDF",
]

#
# threshold classifiers
#


class SelfTrainingClassifierDF(
    MetaClassifierWrapperDF[SelfTrainingClassifier],
    native=SelfTrainingClassifier,
):
    """
    Stub for DF wrapper of class ``SelfTrainingClassifier``.
    """
