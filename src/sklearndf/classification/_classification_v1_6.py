# Copyright (C) 2019-2026 Boston Consulting Group

"""
Additional implementation of :mod:`sklearndf.classification` loaded
from sklearn 1.6 onwards
"""

import logging

from .wrapper import MetaClassifierWrapperDF
from sklearndf import __sklearn_1_6__, __sklearn_version__

log = logging.getLogger(__name__)

# this module can be imported with every supported scikit-learn version, but only
# declares and exports its DF classes from scikit-learn 1.6 onwards: in earlier
# versions, SelfTrainingClassifier is not a ClassifierMixin, and its delegate
# estimator is named base_estimator instead of estimator
__all__: list[str] = []

if __sklearn_version__ >= __sklearn_1_6__:
    from sklearn.semi_supervised import SelfTrainingClassifier

    __all__ = [
        "SelfTrainingClassifierDF",
    ]

    #
    # semi-supervised classifiers
    #

    class SelfTrainingClassifierDF(
        MetaClassifierWrapperDF[SelfTrainingClassifier],
        native=SelfTrainingClassifier,
    ):
        """
        DataFrame wrapper of :class:`~sklearn.semi_supervised.SelfTrainingClassifier`.
        """
