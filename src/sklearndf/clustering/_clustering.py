# Copyright (C) 2019-2026 Boston Consulting Group

"""
Core implementation of :mod:`sklearndf.clustering`
"""

import logging

from sklearn.cluster import (
    DBSCAN,
    OPTICS,
    AffinityPropagation,
    AgglomerativeClustering,
    Birch,
    FeatureAgglomeration,
    KMeans,
    MeanShift,
    MiniBatchKMeans,
    SpectralClustering,
)

from .wrapper import FeatureAgglomerationWrapperDF, KMeansBaseWrapperDF
from sklearndf.wrapper import ClusterWrapperDF

log = logging.getLogger(__name__)

__all__ = [
    "DBSCANDF",
    "OPTICSDF",
    "AffinityPropagationDF",
    "AgglomerativeClusteringDF",
    "BirchDF",
    "FeatureAgglomerationDF",
    "KMeansDF",
    "MeanShiftDF",
    "MiniBatchKMeansDF",
    "SpectralClusteringDF",
]


#
# Class definitions
#


class AffinityPropagationDF(
    ClusterWrapperDF[AffinityPropagation], native=AffinityPropagation
):
    """Stub for DF wrapper of class ``AffinityPropagation``"""


class AgglomerativeClusteringDF(
    ClusterWrapperDF[AgglomerativeClustering], native=AgglomerativeClustering
):
    """Stub for DF wrapper of class ``AgglomerativeClustering``"""


class BirchDF(ClusterWrapperDF[Birch], native=Birch):
    """Stub for DF wrapper of class ``Birch``"""


class DBSCANDF(ClusterWrapperDF[DBSCAN], native=DBSCAN):
    """Stub for DF wrapper of class ``DBSCAN``"""


class KMeansDF(KMeansBaseWrapperDF[KMeans], native=KMeans):
    """Stub for DF wrapper of class ``KMeans``"""


class MiniBatchKMeansDF(KMeansBaseWrapperDF[MiniBatchKMeans], native=MiniBatchKMeans):
    """Stub for DF wrapper of class ``MiniBatchKMeans``"""


class MeanShiftDF(ClusterWrapperDF[MeanShift], native=MeanShift):
    """Stub for DF wrapper of class ``MeanShift``"""


class OPTICSDF(ClusterWrapperDF[OPTICS], native=OPTICS):
    """Stub for DF wrapper of class ``OPTICS``"""


class SpectralClusteringDF(
    ClusterWrapperDF[SpectralClustering], native=SpectralClustering
):
    """Stub for DF wrapper of class ``SpectralClustering``"""


class FeatureAgglomerationDF(
    FeatureAgglomerationWrapperDF, native=FeatureAgglomeration
):
    """Stub for DF wrapper of class ``FeatureAgglomeration``"""
