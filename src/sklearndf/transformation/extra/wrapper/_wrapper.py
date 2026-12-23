# Copyright (C) 2019-2026 Boston Consulting Group

"""
Core implementation of :mod:`sklearndf.transformation.extra.wrapper`.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from sklearn.feature_selection import SelectorMixin

from sklearndf.transformation.wrapper import (
    ColumnSubsetTransformerWrapperDF,
    NumpyTransformerWrapperDF,
)
from sklearndf.wrapper import MetaEstimatorWrapperDF

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt
    import pandas as pd

log = logging.getLogger(__name__)

__all__ = ["ARFSMetaEstimatorWrapperDF", "ARFSWrapperDF", "BorutaPyWrapperDF"]

try:
    # import boruta classes only if installed
    from boruta import BorutaPy
except ImportError:
    BorutaPy = None


#
# Class definitions
#


class BorutaPyWrapperDF(
    MetaEstimatorWrapperDF[BorutaPy],
    NumpyTransformerWrapperDF[BorutaPy],
    ColumnSubsetTransformerWrapperDF[BorutaPy],
):
    """
    DF wrapper for ``boruta.BorutaPy``.
    """

    def _get_features_out(self) -> pd.Index:
        support: npt.NDArray[np.bool_] = self.native_estimator.support_
        return self.feature_names_in_[support]

    def _get_sparse_threshold(self) -> float:
        # don't allow sparse input
        return 0.0


class ARFSWrapperDF[T_FeatureSelector: SelectorMixin](
    ColumnSubsetTransformerWrapperDF[T_FeatureSelector],
):
    """
    DF wrapper for feature selectors of the *arfs* package.

    Use this class for selectors that do not delegate to an embedded estimator, such
    as :class:`~arfs.feature_selection.allrelevant.GrootCV`; for selectors that do,
    use :class:`.ARFSMetaEstimatorWrapperDF`.
    """

    def _get_features_out(self) -> pd.Index:
        support: npt.NDArray[np.bool_] = self.native_estimator.support_
        return self.feature_names_in_[support]

    def _get_sparse_threshold(self) -> float:
        # don't allow sparse input
        return 0.0


class ARFSMetaEstimatorWrapperDF[T_FeatureSelector: SelectorMixin](
    MetaEstimatorWrapperDF[T_FeatureSelector],
    ARFSWrapperDF[T_FeatureSelector],
):
    """
    DF wrapper for *arfs* feature selectors that delegate to an embedded estimator.

    Examples are :class:`~arfs.feature_selection.allrelevant.Leshy`
    and :class:`~arfs.feature_selection.allrelevant.BoostAGroota`.
    """
