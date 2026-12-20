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
    """Stub for DF wrapper of class ``MiniBatchNMF``"""


class RandomTreesEmbeddingDF(
    EmbeddingWrapperDF[RandomTreesEmbedding],
    native=RandomTreesEmbedding,
):
    """Stub for DF wrapper of class ``RandomTreesEmbedding``"""
