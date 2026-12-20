# Copyright (C) 2019-2026 Boston Consulting Group

"""
Core implementation of :mod:`sklearndf.clustering`
"""

import logging

from sklearn.cluster import HDBSCAN

from sklearndf.wrapper import ClusterWrapperDF

log = logging.getLogger(__name__)

__all__ = [
    "HDBSCANDF",
]


#
# Class definitions
#


class HDBSCANDF(ClusterWrapperDF[HDBSCAN], native=HDBSCAN):
    """
    DataFrame wrapper of :class:`~sklearn.cluster.HDBSCAN`.
    """
