# Copyright (C) 2019-2026 Boston Consulting Group

"""
Core implementation of :mod:`sklearndf.regression`.
"""

import logging

from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import CCA, PLSCanonical, PLSRegression
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    AdaBoostRegressor,
    BaggingRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
    VotingRegressor,
)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import (
    ARDRegression,
    BayesianRidge,
    ElasticNet,
    ElasticNetCV,
    HuberRegressor,
    Lars,
    LarsCV,
    Lasso,
    LassoCV,
    LassoLars,
    LassoLarsCV,
    LassoLarsIC,
    LinearRegression,
    MultiTaskElasticNet,
    MultiTaskElasticNetCV,
    MultiTaskLasso,
    MultiTaskLassoCV,
    OrthogonalMatchingPursuit,
    OrthogonalMatchingPursuitCV,
    PassiveAggressiveRegressor,
    RANSACRegressor,
    Ridge,
    RidgeCV,
    SGDRegressor,
    TheilSenRegressor,
)
from sklearn.multioutput import MultiOutputRegressor, RegressorChain
from sklearn.neighbors import KNeighborsRegressor, RadiusNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR, LinearSVR, NuSVR
from sklearn.tree import DecisionTreeRegressor, ExtraTreeRegressor

from .wrapper import (
    IsotonicRegressionWrapperDF,
    MetaRegressorWrapperDF,
    MultiOutputRegressorWrapperDF,
    PartialFitRegressorWrapperDF,
    RegressorTransformerWrapperDF,
)
from sklearndf.wrapper import RegressorWrapperDF

# noinspection PyProtectedMember

log = logging.getLogger(__name__)

__all__ = [
    "CCADF",
    "SVRDF",
    "ARDRegressionDF",
    "AdaBoostRegressorDF",
    "BaggingRegressorDF",
    "BayesianRidgeDF",
    "DecisionTreeRegressorDF",
    "DummyRegressorDF",
    "ElasticNetCVDF",
    "ElasticNetDF",
    "ExtraTreeRegressorDF",
    "ExtraTreesRegressorDF",
    "GaussianProcessRegressorDF",
    "GradientBoostingRegressorDF",
    "HuberRegressorDF",
    "IsotonicRegressionDF",
    "KNeighborsRegressorDF",
    "KernelRidgeDF",
    "LarsCVDF",
    "LarsDF",
    "LassoCVDF",
    "LassoDF",
    "LassoLarsCVDF",
    "LassoLarsDF",
    "LassoLarsICDF",
    "LinearRegressionDF",
    "LinearSVRDF",
    "MLPRegressorDF",
    "MultiOutputRegressorDF",
    "MultiTaskElasticNetCVDF",
    "MultiTaskElasticNetDF",
    "MultiTaskLassoCVDF",
    "MultiTaskLassoDF",
    "NuSVRDF",
    "OrthogonalMatchingPursuitCVDF",
    "OrthogonalMatchingPursuitDF",
    "PLSCanonicalDF",
    "PLSRegressionDF",
    "PassiveAggressiveRegressorDF",
    "RANSACRegressorDF",
    "RadiusNeighborsRegressorDF",
    "RandomForestRegressorDF",
    "RegressorChainDF",
    "RidgeCVDF",
    "RidgeDF",
    "SGDRegressorDF",
    "TheilSenRegressorDF",
    "TransformedTargetRegressorDF",
    "VotingRegressorDF",
]


#
# Class definitions
#


#
# Dummy
#


class DummyRegressorDF(RegressorWrapperDF[DummyRegressor], native=DummyRegressor):
    """
    DataFrame wrapper of :class:`~sklearn.dummy.DummyRegressor`.
    """


#
# SVM
#


class LinearSVRDF(RegressorWrapperDF[LinearSVR], native=LinearSVR):
    """
    DataFrame wrapper of :class:`~sklearn.svm.LinearSVR`.
    """


class SVRDF(RegressorWrapperDF[SVR], native=SVR):
    """
    DataFrame wrapper of :class:`~sklearn.svm.SVR`.
    """


class NuSVRDF(RegressorWrapperDF[NuSVR], native=NuSVR):
    """
    DataFrame wrapper of :class:`~sklearn.svm.NuSVR`.
    """


#
# multi-output
#


class MultiOutputRegressorDF(
    MultiOutputRegressorWrapperDF, native=MultiOutputRegressor
):
    """
    DataFrame wrapper of :class:`~sklearn.multioutput.MultiOutputRegressor`.
    """


class RegressorChainDF(MetaRegressorWrapperDF[RegressorChain], native=RegressorChain):
    """
    DataFrame wrapper of :class:`~sklearn.multioutput.RegressorChain`.
    """


#
# neighbors
#


class KNeighborsRegressorDF(
    RegressorWrapperDF[KNeighborsRegressor], native=KNeighborsRegressor
):
    """
    DataFrame wrapper of :class:`~sklearn.neighbors.KNeighborsRegressor`.
    """


class RadiusNeighborsRegressorDF(
    RegressorWrapperDF[RadiusNeighborsRegressor], native=RadiusNeighborsRegressor
):
    """
    DataFrame wrapper of :class:`~sklearn.neighbors.RadiusNeighborsRegressor`.
    """


#
# neural_network
#


class MLPRegressorDF(PartialFitRegressorWrapperDF[MLPRegressor], native=MLPRegressor):
    """
    DataFrame wrapper of :class:`~sklearn.neural_network.MLPRegressor`.
    """


#
# linear_model
#


class LinearRegressionDF(RegressorWrapperDF[LinearRegression], native=LinearRegression):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.LinearRegression`.
    """


class RidgeDF(RegressorWrapperDF[Ridge], native=Ridge):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.Ridge`.
    """


class RidgeCVDF(RegressorWrapperDF[RidgeCV], native=RidgeCV):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.RidgeCV`.
    """


class SGDRegressorDF(PartialFitRegressorWrapperDF[SGDRegressor], native=SGDRegressor):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.SGDRegressor`.
    """


class HuberRegressorDF(RegressorWrapperDF[HuberRegressor], native=HuberRegressor):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.HuberRegressor`.
    """


class TheilSenRegressorDF(
    RegressorWrapperDF[TheilSenRegressor], native=TheilSenRegressor
):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.TheilSenRegressor`.
    """


class BayesianRidgeDF(RegressorWrapperDF[BayesianRidge], native=BayesianRidge):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.BayesianRidge`.
    """


class ARDRegressionDF(RegressorWrapperDF[ARDRegression], native=ARDRegression):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.ARDRegression`.
    """


class OrthogonalMatchingPursuitDF(
    RegressorWrapperDF[OrthogonalMatchingPursuit], native=OrthogonalMatchingPursuit
):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.OrthogonalMatchingPursuit`.
    """


class OrthogonalMatchingPursuitCVDF(
    RegressorWrapperDF[OrthogonalMatchingPursuitCV], native=OrthogonalMatchingPursuitCV
):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.OrthogonalMatchingPursuitCV`.
    """


class RANSACRegressorDF(RegressorWrapperDF[RANSACRegressor], native=RANSACRegressor):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.RANSACRegressor`.
    """


class ElasticNetDF(RegressorWrapperDF[ElasticNet], native=ElasticNet):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.ElasticNet`.
    """


class LassoCVDF(RegressorWrapperDF[LassoCV], native=LassoCV):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.LassoCV`.
    """


class ElasticNetCVDF(RegressorWrapperDF[ElasticNetCV], native=ElasticNetCV):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.ElasticNetCV`.
    """


class MultiTaskElasticNetCVDF(
    RegressorWrapperDF[MultiTaskElasticNetCV], native=MultiTaskElasticNetCV
):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.MultiTaskElasticNetCV`.
    """


class MultiTaskLassoCVDF(RegressorWrapperDF[MultiTaskLassoCV], native=MultiTaskLassoCV):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.MultiTaskLassoCV`.
    """


class MultiTaskElasticNetDF(
    RegressorWrapperDF[MultiTaskElasticNet], native=MultiTaskElasticNet
):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.MultiTaskElasticNet`.
    """


class MultiTaskLassoDF(RegressorWrapperDF[MultiTaskLasso], native=MultiTaskLasso):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.MultiTaskLasso`.
    """


class LassoDF(RegressorWrapperDF[Lasso], native=Lasso):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.Lasso`.
    """


class PassiveAggressiveRegressorDF(
    PartialFitRegressorWrapperDF[PassiveAggressiveRegressor],
    native=PassiveAggressiveRegressor,
):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.PassiveAggressiveRegressor`.
    """


class LarsDF(RegressorWrapperDF[Lars], native=Lars):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.Lars`.
    """


class LassoLarsDF(RegressorWrapperDF[LassoLars], native=LassoLars):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.LassoLars`.
    """


class LassoLarsICDF(RegressorWrapperDF[LassoLarsIC], native=LassoLarsIC):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.LassoLarsIC`.
    """


class LarsCVDF(RegressorWrapperDF[LarsCV], native=LarsCV):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.LarsCV`.
    """


class LassoLarsCVDF(RegressorWrapperDF[LassoLarsCV], native=LassoLarsCV):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.LassoLarsCV`.
    """


#
# ensemble
#


class BaggingRegressorDF(RegressorWrapperDF[BaggingRegressor], native=BaggingRegressor):
    """
    DataFrame wrapper of :class:`~sklearn.ensemble.BaggingRegressor`.
    """


# noinspection PyAbstractClass
class GradientBoostingRegressorDF(
    RegressorWrapperDF[GradientBoostingRegressor], native=GradientBoostingRegressor
):
    """
    DataFrame wrapper of :class:`~sklearn.ensemble.GradientBoostingRegressor`.
    """


class AdaBoostRegressorDF(
    RegressorWrapperDF[AdaBoostRegressor], native=AdaBoostRegressor
):
    """
    DataFrame wrapper of :class:`~sklearn.ensemble.AdaBoostRegressor`.
    """


class RandomForestRegressorDF(
    RegressorWrapperDF[RandomForestRegressor], native=RandomForestRegressor
):
    """
    DataFrame wrapper of :class:`~sklearn.ensemble.RandomForestRegressor`.
    """


class ExtraTreesRegressorDF(
    RegressorWrapperDF[ExtraTreesRegressor], native=ExtraTreesRegressor
):
    """
    DataFrame wrapper of :class:`~sklearn.ensemble.ExtraTreesRegressor`.
    """


class VotingRegressorDF(
    MetaRegressorWrapperDF[VotingRegressor], native=VotingRegressor
):
    """
    DataFrame wrapper of :class:`~sklearn.ensemble.VotingRegressor`.
    """


#
# gaussian_process
#


class GaussianProcessRegressorDF(
    RegressorWrapperDF[GaussianProcessRegressor], native=GaussianProcessRegressor
):
    """
    DataFrame wrapper of :class:`~sklearn.gaussian_process.GaussianProcessRegressor`.
    """


#
# isotonic
#


class IsotonicRegressionDF(IsotonicRegressionWrapperDF, native=IsotonicRegression):
    """
    DataFrame wrapper of :class:`~sklearn.isotonic.IsotonicRegression`.
    """


#
# compose
#


class TransformedTargetRegressorDF(
    RegressorWrapperDF[TransformedTargetRegressor], native=TransformedTargetRegressor
):
    """
    DataFrame wrapper of :class:`~sklearn.compose.TransformedTargetRegressor`.
    """


#
# kernel_ridge
#


class KernelRidgeDF(RegressorWrapperDF[KernelRidge], native=KernelRidge):
    """
    DataFrame wrapper of :class:`~sklearn.kernel_ridge.KernelRidge`.
    """


#
# tree
#


class DecisionTreeRegressorDF(
    RegressorWrapperDF[DecisionTreeRegressor], native=DecisionTreeRegressor
):
    """
    DataFrame wrapper of :class:`~sklearn.tree.DecisionTreeRegressor`.
    """


class ExtraTreeRegressorDF(
    RegressorWrapperDF[ExtraTreeRegressor], native=ExtraTreeRegressor
):
    """
    DataFrame wrapper of :class:`~sklearn.tree.ExtraTreeRegressor`.
    """


#
# cross_decomposition
#


class CCADF(RegressorTransformerWrapperDF[CCA], native=CCA):
    """
    DataFrame wrapper of :class:`~sklearn.cross_decomposition.CCA`.
    """


class PLSRegressionDF(
    RegressorTransformerWrapperDF[PLSRegression], native=PLSRegression
):
    """
    DataFrame wrapper of :class:`~sklearn.cross_decomposition.PLSRegression`.
    """


class PLSCanonicalDF(RegressorTransformerWrapperDF[PLSCanonical], native=PLSCanonical):
    """
    DataFrame wrapper of :class:`~sklearn.cross_decomposition.PLSCanonical`.
    """
