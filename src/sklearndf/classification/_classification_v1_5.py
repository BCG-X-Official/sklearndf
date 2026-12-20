# Copyright (C) 2019-2026 Boston Consulting Group

"""
Additional implementation of :mod:`sklearndf.classification` loaded
from sklearn 1.5 onwards
"""

import logging

from .wrapper import ThresholdClassifierWrapperDF
from sklearndf import __sklearn_1_5__, __sklearn_version__

log = logging.getLogger(__name__)

# this module can be imported with every supported scikit-learn version, but only
# declares and exports its DF classes if scikit-learn provides their native classes
__all__: list[str] = []

if __sklearn_version__ >= __sklearn_1_5__:
    from sklearn.model_selection import (
        FixedThresholdClassifier,
        TunedThresholdClassifierCV,
    )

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
        DataFrame wrapper of :class:`~sklearn.model_selection.FixedThresholdClassifier`.
        """

    class TunedThresholdClassifierCVDF(
        ThresholdClassifierWrapperDF[TunedThresholdClassifierCV],
        native=TunedThresholdClassifierCV,
    ):
        """
        DataFrame wrapper of :class:`~sklearn.model_selection.TunedThresholdClassifierCV`.
        """  # noqa: E501 (a cross-reference cannot be wrapped)
