# Copyright (C) 2019-2026 Boston Consulting Group

"""
Core implementation of :mod:`sklearndf.clustering`.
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
    """
    DataFrame wrapper of :class:`~sklearn.cluster.AffinityPropagation`.
    """


class AgglomerativeClusteringDF(
    ClusterWrapperDF[AgglomerativeClustering], native=AgglomerativeClustering
):
    """
    DataFrame wrapper of :class:`~sklearn.cluster.AgglomerativeClustering`.
    """


class BirchDF(ClusterWrapperDF[Birch], native=Birch):
    """
    DataFrame wrapper of :class:`~sklearn.cluster.Birch`.
    """


class DBSCANDF(ClusterWrapperDF[DBSCAN], native=DBSCAN):
    """
    DataFrame wrapper of :class:`~sklearn.cluster.DBSCAN`.
    """


class KMeansDF(KMeansBaseWrapperDF[KMeans], native=KMeans):
    """
    DataFrame wrapper of :class:`~sklearn.cluster.KMeans`.
    """


class MiniBatchKMeansDF(KMeansBaseWrapperDF[MiniBatchKMeans], native=MiniBatchKMeans):
    """
    DataFrame wrapper of :class:`~sklearn.cluster.MiniBatchKMeans`.
    """


class MeanShiftDF(ClusterWrapperDF[MeanShift], native=MeanShift):
    """
    DataFrame wrapper of :class:`~sklearn.cluster.MeanShift`.
    """


class OPTICSDF(ClusterWrapperDF[OPTICS], native=OPTICS):
    """
    DataFrame wrapper of :class:`~sklearn.cluster.OPTICS`.
    """


class SpectralClusteringDF(
    ClusterWrapperDF[SpectralClustering], native=SpectralClustering
):
    """
    DataFrame wrapper of :class:`~sklearn.cluster.SpectralClustering`.
    """


class FeatureAgglomerationDF(
    FeatureAgglomerationWrapperDF, native=FeatureAgglomeration
):
    """
    DataFrame wrapper of :class:`~sklearn.cluster.FeatureAgglomeration`.
    """
