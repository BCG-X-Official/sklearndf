# Copyright (C) 2019-2026 Boston Consulting Group

"""
Core implementation of :mod:`sklearndf.pipeline`
"""

import logging

from sklearn.pipeline import Pipeline

from .wrapper import FeatureUnionSparseFrames, FeatureUnionWrapperDF, PipelineWrapperDF

log = logging.getLogger(__name__)

__all__ = ["FeatureUnionDF", "PipelineDF"]


#
# Class definitions
#


class PipelineDF(PipelineWrapperDF, native=Pipeline):
    """Stub for DF wrapper of class ``Pipeline``"""


class FeatureUnionDF(FeatureUnionWrapperDF, native=FeatureUnionSparseFrames):
    """Stub for DF wrapper of class ``FeatureUnion``"""
