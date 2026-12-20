# Copyright (C) 2019-2026 Boston Consulting Group

"""
Core implementation of :mod:`sklearndf.transformation` loaded
from sklearn 1.1 onwards
"""

import logging

from sklearn.decomposition import MiniBatchNMF
from sklearn.ensemble import RandomTreesEmbedding

from .wrapper import ComponentsDimensionalityReductionWrapperDF, EmbeddingWrapperDF

log = logging.getLogger(__name__)

__all__ = ["MiniBatchNMFDF", "RandomTreesEmbeddingDF"]

#
# preprocessing
#


class MiniBatchNMFDF(
    ComponentsDimensionalityReductionWrapperDF[MiniBatchNMF],
    native=MiniBatchNMF,
):
    """
    DataFrame wrapper of :class:`~sklearn.decomposition.MiniBatchNMF`.
    """


class RandomTreesEmbeddingDF(
    EmbeddingWrapperDF[RandomTreesEmbedding],
    native=RandomTreesEmbedding,
):
    """
    DataFrame wrapper of :class:`~sklearn.ensemble.RandomTreesEmbedding`.
    """
