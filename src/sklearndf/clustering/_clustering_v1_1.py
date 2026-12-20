# Copyright (C) 2019-2026 Boston Consulting Group

"""
Core implementation of :mod:`sklearndf.clustering`
"""

import logging

from sklearn.cluster import BisectingKMeans

from .wrapper import KMeansBaseWrapperDF

log = logging.getLogger(__name__)

__all__ = [
    "BisectingKMeansDF",
]


#
# Class definitions
#


class BisectingKMeansDF(KMeansBaseWrapperDF[BisectingKMeans], native=BisectingKMeans):
    """
    DataFrame wrapper of :class:`~sklearn.cluster.BisectingKMeans`.
    """
