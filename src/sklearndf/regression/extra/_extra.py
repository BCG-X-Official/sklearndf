"""
Core implementation of :mod:`sklearndf.regression.extra`
"""

import logging

from sklearn.base import RegressorMixin

from sklearndf._util import remove_invalid_lgbm_type_hint
from sklearndf.wrapper import RegressorWrapperDF
from sklearndf.wrapper._missing import _make_missing_estimator

log = logging.getLogger(__name__)

__all__ = ["LGBMRegressorDF", "XGBRegressorDF"]

try:
    # import lightgbm classes only if installed
    from lightgbm.sklearn import LGBMRegressor

    lgbm_type = LGBMRegressor

    remove_invalid_lgbm_type_hint(lgbm_type)

except ImportError as import_error:

    LGBMRegressor = _make_missing_estimator(
        "LGBMRegressor",
        RegressorMixin,
        module=__name__,
        import_error=import_error,
    )


try:
    # import xgboost classes only if installed
    from xgboost import XGBRegressor

except ImportError as import_error:

    XGBRegressor = _make_missing_estimator(
        "XGBRegressor",
        RegressorMixin,
        module=__name__,
        import_error=import_error,
    )


#
# Class definitions
#


class LGBMRegressorDF(RegressorWrapperDF[LGBMRegressor], native=LGBMRegressor):
    """Stub for DF wrapper of class ``LGBMRegressorDF``"""


class XGBRegressorDF(RegressorWrapperDF[XGBRegressor], native=XGBRegressor):
    """Stub for DF wrapper of class ``XGBRegressorDF``"""
