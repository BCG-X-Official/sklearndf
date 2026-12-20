# Copyright (C) 2019-2026 Boston Consulting Group

"""
Core implementation of :mod:`sklearndf.transformation` loaded
from sklearn 0.24 onwards
"""

import logging

from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.kernel_approximation import PolynomialCountSketch

from sklearndf.transformation.wrapper import (
    FeatureSelectionWrapperDF,
    NComponentsDimensionalityReductionWrapperDF,
)

log = logging.getLogger(__name__)

__all__ = ["PolynomialCountSketchDF", "SequentialFeatureSelectorDF"]

#
# Transformers which have an n_components attribute
# Implemented through NComponentsDimensionalityReductionWrapperDF
#


class PolynomialCountSketchDF(
    NComponentsDimensionalityReductionWrapperDF[PolynomialCountSketch],
    native=PolynomialCountSketch,
):
    """
    DataFrame wrapper of :class:`~sklearn.kernel_approximation.PolynomialCountSketch`.
    """


#
# feature_selection
#
# Transformers with a get_support method, implemented via FeatureSelectionWrapperDF
#


class SequentialFeatureSelectorDF(
    FeatureSelectionWrapperDF[SequentialFeatureSelector],
    native=SequentialFeatureSelector,
):
    """
    DataFrame wrapper of :class:`~sklearn.feature_selection.SequentialFeatureSelector`.
    """
