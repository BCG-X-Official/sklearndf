# Copyright (C) 2019-2026 Boston Consulting Group

"""
Core implementation of :mod:`sklearndf.transformation.extra`.
"""

from __future__ import annotations

import logging

from sklearn.base import BaseEstimator, TransformerMixin

from .wrapper import ARFSMetaEstimatorWrapperDF as _ARFSMetaEstimatorWrapperDF
from .wrapper import ARFSWrapperDF as _ARFSWrapperDF
from .wrapper import BorutaPyWrapperDF as _BorutaPyWrapperDF
from sklearndf.wrapper._missing import _make_missing_estimator

log = logging.getLogger(__name__)

__all__ = ["BoostAGrootaDF", "BorutaDF", "GrootCVDF", "LeshyDF"]

try:
    # import boruta classes only if installed
    from boruta import BorutaPy

except ImportError as import_error:
    BorutaPy = _make_missing_estimator(
        "BorutaPy",
        TransformerMixin,
        module=__name__,
        import_error=import_error,
    )


try:
    # import boruta classes only if installed
    from arfs.feature_selection.allrelevant import BoostAGroota, GrootCV, Leshy

except ImportError as import_error:
    BoostAGroota = _make_missing_estimator(
        "BoostAGroota",
        TransformerMixin,
        module=__name__,
        import_error=import_error,
    )

    GrootCV = _make_missing_estimator(
        "GrootCV",
        TransformerMixin,
        module=__name__,
        import_error=import_error,
    )

    Leshy = _make_missing_estimator(
        "Leshy",
        TransformerMixin,
        module=__name__,
        import_error=import_error,
    )


#
# Class definitions
#


class BorutaDF(_BorutaPyWrapperDF, native=BorutaPy):
    """
    DataFrame wrapper of :class:`~boruta.BorutaPy`.
    """


class LeshyDF(_ARFSMetaEstimatorWrapperDF[Leshy], native=Leshy):
    """
    DataFrame wrapper of :class:`~arfs.feature_selection.allrelevant.Leshy`.
    """


class BoostAGrootaDF(_ARFSMetaEstimatorWrapperDF[BoostAGroota], native=BoostAGroota):
    """
    DataFrame wrapper of :class:`~arfs.feature_selection.allrelevant.BoostAGroota`.
    """

    @property
    def estimator(self) -> BaseEstimator:
        """
        Alias for the native estimator's :attr:`.est` attribute.

        Conforms with the :class:`~sklearn.base.MetaEstimatorMixin` interface.

        :return: the value of the native estimator's :attr:`.est` attribute
        """
        return self.native_estimator.est

    @estimator.setter
    def estimator(self, est: BaseEstimator) -> None:
        """
        Set the native estimator's :attr:`.est` attribute.

        Conforms with the :class:`~sklearn.base.MetaEstimatorMixin` interface.

        :param est: the new value for the native estimator's :attr:`.est` attribute
        """
        self.native_estimator.est = est

    @estimator.deleter
    def estimator(self) -> None:
        """
        Delete the native estimator's :attr:`.est` attribute.

        Conforms with the :class:`~sklearn.base.MetaEstimatorMixin` interface.
        """
        del self.native_estimator.est


class GrootCVDF(_ARFSWrapperDF[GrootCV], native=GrootCV):
    """
    DataFrame wrapper of :class:`~arfs.feature_selection.allrelevant.GrootCV`.
    """
