# Copyright (C) 2019-2026 Boston Consulting Group

"""
Core implementation of :mod:`sklearndf.regression.extra`.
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
    # misc: mypy sees the class imported above; this mock-up takes its place only
    # if the import fails
    LGBMRegressor = _make_missing_estimator(  # type: ignore[misc]
        "LGBMRegressor",
        RegressorMixin,
        module=__name__,
        import_error=import_error,
    )


try:
    # import xgboost classes only if installed
    from xgboost.sklearn import XGBRegressor

except ImportError as import_error:
    # misc: mypy sees the class imported above; this mock-up takes its place only
    # if the import fails
    XGBRegressor = _make_missing_estimator(  # type: ignore[misc]
        "XGBRegressor",
        RegressorMixin,
        module=__name__,
        import_error=import_error,
    )


#
# Class definitions
#


class LGBMRegressorDF(RegressorWrapperDF[LGBMRegressor], native=LGBMRegressor):
    """
    DataFrame wrapper of :class:`~lightgbm.LGBMRegressor`.
    """


class XGBRegressorDF(RegressorWrapperDF[XGBRegressor], native=XGBRegressor):
    """
    DataFrame wrapper of :class:`~xgboost.XGBRegressor`.
    """
