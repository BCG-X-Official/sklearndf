# Copyright (C) 2019-2026 Boston Consulting Group

"""
Core implementation of :mod:`sklearndf.classification`.
"""

import logging

from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.linear_model import (
    LogisticRegression,
    LogisticRegressionCV,
    PassiveAggressiveClassifier,
    Perceptron,
    RidgeClassifier,
    RidgeClassifierCV,
    SGDClassifier,
)
from sklearn.multiclass import (
    OneVsOneClassifier,
    OneVsRestClassifier,
    OutputCodeClassifier,
)
from sklearn.multioutput import ClassifierChain, MultiOutputClassifier
from sklearn.naive_bayes import BernoulliNB, ComplementNB, GaussianNB, MultinomialNB
from sklearn.neighbors import (
    KNeighborsClassifier,
    NearestCentroid,
    RadiusNeighborsClassifier,
)
from sklearn.neural_network import MLPClassifier
from sklearn.semi_supervised import LabelPropagation, LabelSpreading
from sklearn.svm import SVC, LinearSVC, NuSVC
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier

from .wrapper import (
    ClassifierChainWrapperDF,
    LinearDiscriminantAnalysisWrapperDF,
    MetaClassifierWrapperDF,
    MultiOutputClassifierWrapperDF,
    PartialFitClassifierWrapperDF,
)
from sklearndf.wrapper import ClassifierWrapperDF, MetaEstimatorWrapperDF

log = logging.getLogger(__name__)

__all__ = [
    "SVCDF",
    "AdaBoostClassifierDF",
    "BaggingClassifierDF",
    "BernoulliNBDF",
    "CalibratedClassifierCVDF",
    "ClassifierChainDF",
    "ComplementNBDF",
    "DecisionTreeClassifierDF",
    "DummyClassifierDF",
    "ExtraTreeClassifierDF",
    "ExtraTreesClassifierDF",
    "GaussianNBDF",
    "GaussianProcessClassifierDF",
    "GradientBoostingClassifierDF",
    "KNeighborsClassifierDF",
    "LabelPropagationDF",
    "LabelSpreadingDF",
    "LinearDiscriminantAnalysisDF",
    "LinearSVCDF",
    "LogisticRegressionCVDF",
    "LogisticRegressionDF",
    "MLPClassifierDF",
    "MultiOutputClassifierDF",
    "MultinomialNBDF",
    "NearestCentroidDF",
    "NuSVCDF",
    "OneVsOneClassifierDF",
    "OneVsRestClassifierDF",
    "OutputCodeClassifierDF",
    "PassiveAggressiveClassifierDF",
    "PerceptronDF",
    "QuadraticDiscriminantAnalysisDF",
    "RadiusNeighborsClassifierDF",
    "RandomForestClassifierDF",
    "RidgeClassifierCVDF",
    "RidgeClassifierDF",
    "SGDClassifierDF",
    "VotingClassifierDF",
]


#
# Class definitions
#


#
# Dummy
#


class DummyClassifierDF(ClassifierWrapperDF[DummyClassifier], native=DummyClassifier):
    """
    DataFrame wrapper of :class:`~sklearn.dummy.DummyClassifier`.
    """


#
# neighbors
#


class NearestCentroidDF(ClassifierWrapperDF[NearestCentroid], native=NearestCentroid):
    """
    DataFrame wrapper of :class:`~sklearn.neighbors.NearestCentroid`.
    """


class KNeighborsClassifierDF(
    ClassifierWrapperDF[KNeighborsClassifier], native=KNeighborsClassifier
):
    """
    DataFrame wrapper of :class:`~sklearn.neighbors.KNeighborsClassifier`.
    """


class RadiusNeighborsClassifierDF(
    ClassifierWrapperDF[RadiusNeighborsClassifier], native=RadiusNeighborsClassifier
):
    """
    DataFrame wrapper of :class:`~sklearn.neighbors.RadiusNeighborsClassifier`.
    """


#
# voting
#


class VotingClassifierDF(
    MetaClassifierWrapperDF[VotingClassifier], native=VotingClassifier
):
    """
    DataFrame wrapper of :class:`~sklearn.ensemble.VotingClassifier`.
    """


#
# ensemble
#


class RandomForestClassifierDF(
    ClassifierWrapperDF[RandomForestClassifier], native=RandomForestClassifier
):
    """
    DataFrame wrapper of :class:`~sklearn.ensemble.RandomForestClassifier`.
    """


class ExtraTreesClassifierDF(
    ClassifierWrapperDF[ExtraTreesClassifier], native=ExtraTreesClassifier
):
    """
    DataFrame wrapper of :class:`~sklearn.ensemble.ExtraTreesClassifier`.
    """


# noinspection PyAbstractClass
class GradientBoostingClassifierDF(
    ClassifierWrapperDF[GradientBoostingClassifier], native=GradientBoostingClassifier
):
    """
    DataFrame wrapper of :class:`~sklearn.ensemble.GradientBoostingClassifier`.
    """


class AdaBoostClassifierDF(
    ClassifierWrapperDF[AdaBoostClassifier], native=AdaBoostClassifier
):
    """
    DataFrame wrapper of :class:`~sklearn.ensemble.AdaBoostClassifier`.
    """


class BaggingClassifierDF(
    ClassifierWrapperDF[BaggingClassifier], native=BaggingClassifier
):
    """
    DataFrame wrapper of :class:`~sklearn.ensemble.BaggingClassifier`.
    """


#
# tree
#


class DecisionTreeClassifierDF(
    ClassifierWrapperDF[DecisionTreeClassifier], native=DecisionTreeClassifier
):
    """
    DataFrame wrapper of :class:`~sklearn.tree.DecisionTreeClassifier`.
    """


class ExtraTreeClassifierDF(
    ClassifierWrapperDF[ExtraTreeClassifier], native=ExtraTreeClassifier
):
    """
    DataFrame wrapper of :class:`~sklearn.tree.ExtraTreeClassifier`.
    """


#
# discriminant analysis
#


class LinearDiscriminantAnalysisDF(
    LinearDiscriminantAnalysisWrapperDF, native=LinearDiscriminantAnalysis
):
    """
    DataFrame wrapper of :class:`~sklearn.discriminant_analysis.LinearDiscriminantAnalysis`.
    """  # noqa: E501 (a cross-reference cannot be wrapped)


class QuadraticDiscriminantAnalysisDF(
    ClassifierWrapperDF[QuadraticDiscriminantAnalysis],
    native=QuadraticDiscriminantAnalysis,
):
    """
    DataFrame wrapper of :class:`~sklearn.discriminant_analysis.QuadraticDiscriminantAnalysis`.
    """  # noqa: E501 (a cross-reference cannot be wrapped)


#
# naive bayes
#


class GaussianNBDF(PartialFitClassifierWrapperDF[GaussianNB], native=GaussianNB):
    """
    DataFrame wrapper of :class:`~sklearn.naive_bayes.GaussianNB`.
    """


class MultinomialNBDF(
    PartialFitClassifierWrapperDF[MultinomialNB], native=MultinomialNB
):
    """
    DataFrame wrapper of :class:`~sklearn.naive_bayes.MultinomialNB`.
    """


class ComplementNBDF(PartialFitClassifierWrapperDF[ComplementNB], native=ComplementNB):
    """
    DataFrame wrapper of :class:`~sklearn.naive_bayes.ComplementNB`.
    """


class BernoulliNBDF(PartialFitClassifierWrapperDF[BernoulliNB], native=BernoulliNB):
    """
    DataFrame wrapper of :class:`~sklearn.naive_bayes.BernoulliNB`.
    """


#
# calibration
#


class CalibratedClassifierCVDF(
    MetaClassifierWrapperDF[CalibratedClassifierCV], native=CalibratedClassifierCV
):
    """
    DataFrame wrapper of :class:`~sklearn.calibration.CalibratedClassifierCV`.
    """


#
# SVM
#


class SVCDF(ClassifierWrapperDF[SVC], native=SVC):
    """
    DataFrame wrapper of :class:`~sklearn.svm.SVC`.
    """


class NuSVCDF(ClassifierWrapperDF[NuSVC], native=NuSVC):
    """
    DataFrame wrapper of :class:`~sklearn.svm.NuSVC`.
    """


class LinearSVCDF(ClassifierWrapperDF[LinearSVC], native=LinearSVC):
    """
    DataFrame wrapper of :class:`~sklearn.svm.LinearSVC`.
    """


#
# gaussian process
#


class GaussianProcessClassifierDF(
    ClassifierWrapperDF[GaussianProcessClassifier], native=GaussianProcessClassifier
):
    """
    DataFrame wrapper of :class:`~sklearn.gaussian_process.GaussianProcessClassifier`.
    """


#
# linear model
#


class LogisticRegressionDF(
    ClassifierWrapperDF[LogisticRegression], native=LogisticRegression
):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.LogisticRegression`.
    """


class LogisticRegressionCVDF(
    ClassifierWrapperDF[LogisticRegressionCV], native=LogisticRegressionCV
):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.LogisticRegressionCV`.
    """


class PassiveAggressiveClassifierDF(
    PartialFitClassifierWrapperDF[PassiveAggressiveClassifier],
    native=PassiveAggressiveClassifier,
):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.PassiveAggressiveClassifier`.
    """


class PerceptronDF(PartialFitClassifierWrapperDF[Perceptron], native=Perceptron):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.Perceptron`.
    """


class SGDClassifierDF(
    PartialFitClassifierWrapperDF[SGDClassifier], native=SGDClassifier
):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.SGDClassifier`.
    """


class RidgeClassifierDF(ClassifierWrapperDF[RidgeClassifier], native=RidgeClassifier):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.RidgeClassifier`.
    """


class RidgeClassifierCVDF(
    ClassifierWrapperDF[RidgeClassifierCV], native=RidgeClassifierCV
):
    """
    DataFrame wrapper of :class:`~sklearn.linear_model.RidgeClassifierCV`.
    """


#
# semi-supervised
#


class LabelPropagationDF(
    ClassifierWrapperDF[LabelPropagation], native=LabelPropagation
):
    """
    DataFrame wrapper of :class:`~sklearn.semi_supervised.LabelPropagation`.
    """


class LabelSpreadingDF(ClassifierWrapperDF[LabelSpreading], native=LabelSpreading):
    """
    DataFrame wrapper of :class:`~sklearn.semi_supervised.LabelSpreading`.
    """


#
# multi-class
#


class OneVsRestClassifierDF(
    MetaClassifierWrapperDF[OneVsRestClassifier], native=OneVsRestClassifier
):
    """
    DataFrame wrapper of :class:`~sklearn.multiclass.OneVsRestClassifier`.
    """


class OneVsOneClassifierDF(
    ClassifierWrapperDF[OneVsOneClassifier],
    MetaEstimatorWrapperDF[OneVsOneClassifier],
    native=OneVsOneClassifier,
):
    """
    DataFrame wrapper of :class:`~sklearn.multiclass.OneVsOneClassifier`.
    """


class OutputCodeClassifierDF(
    ClassifierWrapperDF[OutputCodeClassifier],
    MetaEstimatorWrapperDF[OutputCodeClassifier],
    native=OutputCodeClassifier,
):
    """
    DataFrame wrapper of :class:`~sklearn.multiclass.OutputCodeClassifier`.
    """


#
# multi-output
#


class MultiOutputClassifierDF(
    MultiOutputClassifierWrapperDF, native=MultiOutputClassifier
):
    """
    DataFrame wrapper of :class:`~sklearn.multioutput.MultiOutputClassifier`.
    """


#
# chaining
#


class ClassifierChainDF(ClassifierChainWrapperDF, native=ClassifierChain):
    """
    DataFrame wrapper of :class:`~sklearn.multioutput.ClassifierChain`.
    """


#
# neural network
#


class MLPClassifierDF(
    PartialFitClassifierWrapperDF[MLPClassifier], native=MLPClassifier
):
    """
    DataFrame wrapper of :class:`~sklearn.neural_network.MLPClassifier`.
    """
