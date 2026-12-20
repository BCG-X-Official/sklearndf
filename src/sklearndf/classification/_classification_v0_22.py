# Copyright (C) 2019-2026 Boston Consulting Group

"""
Additional implementation of :mod:`sklearndf.classification` loaded
from sklearn 0.22 onwards
"""

import logging

from sklearn.ensemble import StackingClassifier
from sklearn.naive_bayes import CategoricalNB

from .wrapper import PartialFitClassifierWrapperDF
from sklearndf.wrapper.stacking import StackingClassifierWrapperDF

log = logging.getLogger(__name__)

__all__ = ["CategoricalNBDF", "StackingClassifierDF"]


#
# Class definitions
#


#
# naive bayes
#


class CategoricalNBDF(
    PartialFitClassifierWrapperDF[CategoricalNB], native=CategoricalNB
):
    """Stub for DF wrapper of class ``CategoricalNB``"""


class StackingClassifierDF(
    StackingClassifierWrapperDF[StackingClassifier], native=StackingClassifier
):
    """Stub for DF wrapper of class ``StackingClassifier``"""
