# Copyright (C) 2019-2026 Boston Consulting Group

"""
Core implementation of :mod:`sklearndf.classification.extra`.
"""

import logging

from sklearn.base import ClassifierMixin

from sklearndf._util import remove_invalid_lgbm_type_hint
from sklearndf.wrapper import ClassifierWrapperDF
from sklearndf.wrapper._missing import _make_missing_estimator

log = logging.getLogger(__name__)

__all__ = ["LGBMClassifierDF", "XGBClassifierDF"]

try:
    # import lightgbm classes only if installed
    from lightgbm.sklearn import LGBMClassifier

    remove_invalid_lgbm_type_hint(LGBMClassifier)
except ImportError as import_error:
    LGBMClassifier = _make_missing_estimator(
        "LGBMClassifier",
        ClassifierMixin,
        module=__name__,
        import_error=import_error,
    )


try:
    # import xgboost classes only if installed
    from xgboost import XGBClassifier
except ImportError as import_error:
    XGBClassifier = _make_missing_estimator(
        "XGBClassifier",
        ClassifierMixin,
        module=__name__,
        import_error=import_error,
    )


#
# Class definitions
#


class LGBMClassifierDF(ClassifierWrapperDF[LGBMClassifier], native=LGBMClassifier):
    """
    DataFrame wrapper of :class:`~lightgbm.LGBMClassifier`.
    """


class XGBClassifierDF(ClassifierWrapperDF[XGBClassifier], native=XGBClassifier):
    """
    DataFrame wrapper of :class:`~xgboost.XGBClassifier`.
    """
