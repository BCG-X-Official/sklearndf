# Copyright (C) 2019-2026 Boston Consulting Group

"""
Core implementation of :mod:`sklearndf.pipeline`.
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
    """
    DataFrame wrapper of :class:`~sklearn.pipeline.Pipeline`.
    """


class FeatureUnionDF(FeatureUnionWrapperDF, native=FeatureUnionSparseFrames):
    """
    DataFrame wrapper of :class:`~sklearn.pipeline.FeatureUnion`.
    """
