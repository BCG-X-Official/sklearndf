# Copyright (C) 2019-2026 Boston Consulting Group

"""
Core implementation of :mod:`sklearndf.transformation`.
"""

import logging

from sklearn.base import TransformerMixin
from sklearn.cross_decomposition import PLSSVD
from sklearn.decomposition import (
    NMF,
    PCA,
    DictionaryLearning,
    FactorAnalysis,
    FastICA,
    IncrementalPCA,
    KernelPCA,
    LatentDirichletAllocation,
    MiniBatchDictionaryLearning,
    MiniBatchSparsePCA,
    SparseCoder,
    SparsePCA,
    TruncatedSVD,
)
from sklearn.feature_extraction import DictVectorizer, FeatureHasher
from sklearn.feature_extraction.text import (
    CountVectorizer,
    HashingVectorizer,
    TfidfTransformer,
    TfidfVectorizer,
)
from sklearn.feature_selection import (
    RFE,
    RFECV,
    GenericUnivariateSelect,
    SelectFdr,
    SelectFpr,
    SelectFromModel,
    SelectFwe,
    SelectKBest,
    SelectPercentile,
    VarianceThreshold,
)
from sklearn.impute import MissingIndicator, SimpleImputer

# noinspection PyProtectedMember
from sklearn.impute._iterative import IterativeImputer
from sklearn.kernel_approximation import (
    AdditiveChi2Sampler,
    Nystroem,
    RBFSampler,
    SkewedChi2Sampler,
)
from sklearn.manifold import Isomap, LocallyLinearEmbedding
from sklearn.neighbors import NeighborhoodComponentsAnalysis
from sklearn.neural_network import BernoulliRBM
from sklearn.preprocessing import (
    Binarizer,
    FunctionTransformer,
    KBinsDiscretizer,
    KernelCenterer,
    LabelBinarizer,
    LabelEncoder,
    MaxAbsScaler,
    MinMaxScaler,
    MultiLabelBinarizer,
    Normalizer,
    OneHotEncoder,
    OrdinalEncoder,
    PolynomialFeatures,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection

from .wrapper import (
    AdditiveChi2SamplerWrapperDF,
    ColumnPreservingTransformerWrapperDF,
    ColumnTransformerSparseFrames,
    ColumnTransformerWrapperDF,
    ComponentsDimensionalityReductionWrapperDF,
    FeatureSelectionWrapperDF,
    ImputerWrapperDF,
    IsomapWrapperDF,
    KBinsDiscretizerWrapperDF,
    MissingIndicatorWrapperDF,
    NComponentsDimensionalityReductionWrapperDF,
    OneHotEncoderWrapperDF,
    PolynomialTransformerWrapperDF,
    VectorizerWrapperDF,
)

# noinspection PyProtectedMember
from .wrapper._wrapper import PCAWrapperDF

log = logging.getLogger(__name__)

__all__ = [
    "NMFDF",
    "PCADF",
    "PLSSVDDF",
    "RFECVDF",
    "RFEDF",
    "AdditiveChi2SamplerDF",
    "BernoulliRBMDF",
    "BinarizerDF",
    "ColumnTransformerDF",
    "CountVectorizerDF",
    "CountVectorizerTx",
    "DictVectorizerDF",
    "DictionaryLearningDF",
    "FactorAnalysisDF",
    "FastICADF",
    "FeatureHasherDF",
    "FunctionTransformerDF",
    "GaussianRandomProjectionDF",
    "GenericUnivariateSelectDF",
    "HashingVectorizerDF",
    "IncrementalPCADF",
    "IsomapDF",
    "IterativeImputerDF",
    "KBinsDiscretizerDF",
    "KernelCentererDF",
    "KernelPCADF",
    "LabelBinarizerDF",
    "LabelEncoderDF",
    "LatentDirichletAllocationDF",
    "LocallyLinearEmbeddingDF",
    "MaxAbsScalerDF",
    "MinMaxScalerDF",
    "MiniBatchDictionaryLearningDF",
    "MiniBatchSparsePCADF",
    "MissingIndicatorDF",
    "MultiLabelBinarizerDF",
    "NeighborhoodComponentsAnalysisDF",
    "NormalizerDF",
    "NystroemDF",
    "OneHotEncoderDF",
    "OrdinalEncoderDF",
    "PolynomialFeaturesDF",
    "PowerTransformerDF",
    "QuantileTransformerDF",
    "RBFSamplerDF",
    "RobustScalerDF",
    "SelectFdrDF",
    "SelectFprDF",
    "SelectFromModelDF",
    "SelectFweDF",
    "SelectKBestDF",
    "SelectPercentileDF",
    "SimpleImputerDF",
    "SkewedChi2SamplerDF",
    "SparseCoderDF",
    "SparsePCADF",
    "SparseRandomProjectionDF",
    "StandardScalerDF",
    "TfidfTransformerDF",
    "TfidfVectorizerDF",
    "TfidfVectorizerTx",
    "TruncatedSVDDF",
    "VarianceThresholdDF",
]


#
# Class definitions
#

#
# compose
#


class ColumnTransformerDF(
    ColumnTransformerWrapperDF, native=ColumnTransformerSparseFrames
):
    """
    DataFrame wrapper of :class:`~sklearn.compose.ColumnTransformer`.
    """


#
# cross_decomposition
#


class PLSSVDDF(ColumnPreservingTransformerWrapperDF[PLSSVD], native=PLSSVD):
    """
    DataFrame wrapper of :class:`~sklearn.cross_decomposition.PLSSVD`.
    """


#
# feature_extraction
#


class FeatureHasherDF(
    ColumnPreservingTransformerWrapperDF[FeatureHasher], native=FeatureHasher
):
    """
    DataFrame wrapper of :class:`~sklearn.feature_extraction.FeatureHasher`.
    """


class DictVectorizerDF(VectorizerWrapperDF[DictVectorizer], native=DictVectorizer):
    """
    DataFrame wrapper of :class:`~sklearn.feature_extraction.DictVectorizer`.
    """


class HashingVectorizerDF(
    VectorizerWrapperDF[HashingVectorizer], native=HashingVectorizer
):
    """
    DataFrame wrapper of :class:`~sklearn.feature_extraction.text.HashingVectorizer`.
    """


class CountVectorizerTx(
    CountVectorizer,  # type: ignore[misc]
    TransformerMixin,  # type: ignore[misc]
):
    """
    Subclass of ``CountVectorizer`` that makes it a transformer.
    """


class CountVectorizerDF(
    VectorizerWrapperDF[CountVectorizerTx], native=CountVectorizerTx
):
    """
    DataFrame wrapper of :class:`~sklearn.feature_extraction.text.CountVectorizer`.
    """


class TfidfVectorizerTx(
    TfidfVectorizer,  # type: ignore[misc]
    TransformerMixin,  # type: ignore[misc]
):
    """
    Subclass of ``CountVectorizer`` that makes it a transformer.
    """


class TfidfVectorizerDF(
    VectorizerWrapperDF[TfidfVectorizerTx], native=TfidfVectorizerTx
):
    """
    DataFrame wrapper of :class:`~sklearn.feature_extraction.text.TfidfVectorizer`.
    """


class TfidfTransformerDF(
    ColumnPreservingTransformerWrapperDF[TfidfTransformer], native=TfidfTransformer
):
    """
    DataFrame wrapper of :class:`~sklearn.feature_extraction.text.TfidfTransformer`.
    """


#
# impute
#

# we cannot move this to package _wrapper as it references MissingIndicatorDF


class SimpleImputerDF(ImputerWrapperDF[SimpleImputer], native=SimpleImputer):
    """
    DataFrame wrapper of :class:`~sklearn.impute.SimpleImputer`.
    """


class MissingIndicatorDF(MissingIndicatorWrapperDF, native=MissingIndicator):
    """
    DataFrame wrapper of :class:`~sklearn.impute.MissingIndicator`.
    """


class IterativeImputerDF(ImputerWrapperDF[IterativeImputer], native=IterativeImputer):
    """
    DataFrame wrapper of :class:`~sklearn.impute.IterativeImputer`.
    """


class IsomapDF(IsomapWrapperDF, native=Isomap):
    """
    DataFrame wrapper of :class:`~sklearn.manifold.Isomap`.
    """


class AdditiveChi2SamplerDF(AdditiveChi2SamplerWrapperDF, native=AdditiveChi2Sampler):
    """
    DataFrame wrapper of :class:`~sklearn.kernel_approximation.AdditiveChi2Sampler`.
    """


#
# neighbors
#


class NeighborhoodComponentsAnalysisDF(
    ColumnPreservingTransformerWrapperDF[NeighborhoodComponentsAnalysis],
    native=NeighborhoodComponentsAnalysis,
):
    """
    DataFrame wrapper of :class:`~sklearn.neighbors.NeighborhoodComponentsAnalysis`.
    """


#
# preprocessing
#


class MinMaxScalerDF(
    ColumnPreservingTransformerWrapperDF[MinMaxScaler], native=MinMaxScaler
):
    """
    DataFrame wrapper of :class:`~sklearn.preprocessing.MinMaxScaler`.
    """


class StandardScalerDF(
    ColumnPreservingTransformerWrapperDF[StandardScaler], native=StandardScaler
):
    """
    DataFrame wrapper of :class:`~sklearn.preprocessing.StandardScaler`.
    """


class MaxAbsScalerDF(
    ColumnPreservingTransformerWrapperDF[MaxAbsScaler], native=MaxAbsScaler
):
    """
    DataFrame wrapper of :class:`~sklearn.preprocessing.MaxAbsScaler`.
    """


class RobustScalerDF(
    ColumnPreservingTransformerWrapperDF[RobustScaler], native=RobustScaler
):
    """
    DataFrame wrapper of :class:`~sklearn.preprocessing.RobustScaler`.
    """


class PolynomialFeaturesDF(
    PolynomialTransformerWrapperDF[PolynomialFeatures], native=PolynomialFeatures
):
    """
    DataFrame wrapper of :class:`~sklearn.preprocessing.PolynomialFeatures`.
    """


class NormalizerDF(ColumnPreservingTransformerWrapperDF[Normalizer], native=Normalizer):
    """
    DataFrame wrapper of :class:`~sklearn.preprocessing.Normalizer`.
    """


class BinarizerDF(ColumnPreservingTransformerWrapperDF[Binarizer], native=Binarizer):
    """
    DataFrame wrapper of :class:`~sklearn.preprocessing.Binarizer`.
    """


class KernelCentererDF(
    ColumnPreservingTransformerWrapperDF[KernelCenterer], native=KernelCenterer
):
    """
    DataFrame wrapper of :class:`~sklearn.preprocessing.KernelCenterer`.
    """


class QuantileTransformerDF(
    ColumnPreservingTransformerWrapperDF[QuantileTransformer],
    native=QuantileTransformer,
):
    """
    DataFrame wrapper of :class:`~sklearn.preprocessing.QuantileTransformer`.
    """


class PowerTransformerDF(
    ColumnPreservingTransformerWrapperDF[PowerTransformer], native=PowerTransformer
):
    """
    DataFrame wrapper of :class:`~sklearn.preprocessing.PowerTransformer`.
    """


class FunctionTransformerDF(
    ColumnPreservingTransformerWrapperDF[FunctionTransformer],
    native=FunctionTransformer,
):
    """
    DataFrame wrapper of :class:`~sklearn.preprocessing.FunctionTransformer`.
    """


class LabelEncoderDF(
    ColumnPreservingTransformerWrapperDF[LabelEncoder], native=LabelEncoder
):
    """
    DataFrame wrapper of :class:`~sklearn.preprocessing.LabelEncoder`.
    """


class LabelBinarizerDF(
    ColumnPreservingTransformerWrapperDF[LabelBinarizer], native=LabelBinarizer
):
    """
    DataFrame wrapper of :class:`~sklearn.preprocessing.LabelBinarizer`.
    """


class MultiLabelBinarizerDF(
    ColumnPreservingTransformerWrapperDF[MultiLabelBinarizer],
    native=MultiLabelBinarizer,
):
    """
    DataFrame wrapper of :class:`~sklearn.preprocessing.MultiLabelBinarizer`.
    """


class OneHotEncoderDF(OneHotEncoderWrapperDF, native=OneHotEncoder):
    """
    DataFrame wrapper of :class:`~sklearn.preprocessing.OneHotEncoder`.
    """


class OrdinalEncoderDF(
    ColumnPreservingTransformerWrapperDF[OrdinalEncoder], native=OrdinalEncoder
):
    """
    DataFrame wrapper of :class:`~sklearn.preprocessing.OrdinalEncoder`.
    """


class KBinsDiscretizerDF(KBinsDiscretizerWrapperDF, native=KBinsDiscretizer):
    """
    DataFrame wrapper of :class:`~sklearn.preprocessing.KBinsDiscretizer`.
    """


#
# Transformers which have a components_ attribute
# Implemented through ComponentsDimensionalityReductionWrapperDF
#


class BernoulliRBMDF(
    ComponentsDimensionalityReductionWrapperDF[BernoulliRBM], native=BernoulliRBM
):
    """
    DataFrame wrapper of :class:`~sklearn.neural_network.BernoulliRBM`.
    """


class DictionaryLearningDF(
    ComponentsDimensionalityReductionWrapperDF[DictionaryLearning],
    native=DictionaryLearning,
):
    """
    DataFrame wrapper of :class:`~sklearn.decomposition.DictionaryLearning`.
    """


class FactorAnalysisDF(
    ComponentsDimensionalityReductionWrapperDF[FactorAnalysis], native=FactorAnalysis
):
    """
    DataFrame wrapper of :class:`~sklearn.decomposition.FactorAnalysis`.
    """


class FastICADF(ComponentsDimensionalityReductionWrapperDF[FastICA], native=FastICA):
    """
    DataFrame wrapper of :class:`~sklearn.decomposition.FastICA`.
    """


class GaussianRandomProjectionDF(
    ComponentsDimensionalityReductionWrapperDF[GaussianRandomProjection],
    native=GaussianRandomProjection,
):
    """
    DataFrame wrapper of :class:`~sklearn.random_projection.GaussianRandomProjection`.
    """


class IncrementalPCADF(
    ComponentsDimensionalityReductionWrapperDF[IncrementalPCA], native=IncrementalPCA
):
    """
    DataFrame wrapper of :class:`~sklearn.decomposition.IncrementalPCA`.
    """


class LatentDirichletAllocationDF(
    ComponentsDimensionalityReductionWrapperDF[LatentDirichletAllocation],
    native=LatentDirichletAllocation,
):
    """
    DataFrame wrapper of :class:`~sklearn.decomposition.LatentDirichletAllocation`.
    """


class MiniBatchDictionaryLearningDF(
    ComponentsDimensionalityReductionWrapperDF[MiniBatchDictionaryLearning],
    native=MiniBatchDictionaryLearning,
):
    """
    DataFrame wrapper of :class:`~sklearn.decomposition.MiniBatchDictionaryLearning`.
    """


class MiniBatchSparsePCADF(
    ComponentsDimensionalityReductionWrapperDF[MiniBatchSparsePCA],
    native=MiniBatchSparsePCA,
):
    """
    DataFrame wrapper of :class:`~sklearn.decomposition.MiniBatchSparsePCA`.
    """


class NMFDF(ComponentsDimensionalityReductionWrapperDF[NMF], native=NMF):
    """
    DataFrame wrapper of :class:`~sklearn.decomposition.NMF`.
    """


class PCADF(PCAWrapperDF, native=PCA):
    """
    DataFrame wrapper of :class:`~sklearn.decomposition.PCA`.
    """


class SparseCoderDF(
    ComponentsDimensionalityReductionWrapperDF[SparseCoder], native=SparseCoder
):
    """
    DataFrame wrapper of :class:`~sklearn.decomposition.SparseCoder`.
    """


class SparsePCADF(
    ComponentsDimensionalityReductionWrapperDF[SparsePCA], native=SparsePCA
):
    """
    DataFrame wrapper of :class:`~sklearn.decomposition.SparsePCA`.
    """


class SparseRandomProjectionDF(
    ComponentsDimensionalityReductionWrapperDF[SparseRandomProjection],
    native=SparseRandomProjection,
):
    """
    DataFrame wrapper of :class:`~sklearn.random_projection.SparseRandomProjection`.
    """


class TruncatedSVDDF(
    ComponentsDimensionalityReductionWrapperDF[TruncatedSVD], native=TruncatedSVD
):
    """
    DataFrame wrapper of :class:`~sklearn.decomposition.TruncatedSVD`.
    """


#
# Transformers which have an n_components attribute
# Implemented through NComponentsDimensionalityReductionWrapperDF
#


class KernelPCADF(
    NComponentsDimensionalityReductionWrapperDF[KernelPCA], native=KernelPCA
):
    """
    DataFrame wrapper of :class:`~sklearn.decomposition.KernelPCA`.
    """


class LocallyLinearEmbeddingDF(
    NComponentsDimensionalityReductionWrapperDF[LocallyLinearEmbedding],
    native=LocallyLinearEmbedding,
):
    """
    DataFrame wrapper of :class:`~sklearn.manifold.LocallyLinearEmbedding`.
    """


class NystroemDF(
    NComponentsDimensionalityReductionWrapperDF[Nystroem], native=Nystroem
):
    """
    DataFrame wrapper of :class:`~sklearn.kernel_approximation.Nystroem`.
    """


class RBFSamplerDF(
    NComponentsDimensionalityReductionWrapperDF[RBFSampler], native=RBFSampler
):
    """
    DataFrame wrapper of :class:`~sklearn.kernel_approximation.RBFSampler`.
    """


class SkewedChi2SamplerDF(
    NComponentsDimensionalityReductionWrapperDF[SkewedChi2Sampler],
    native=SkewedChi2Sampler,
):
    """
    DataFrame wrapper of :class:`~sklearn.kernel_approximation.SkewedChi2Sampler`.
    """


#
# feature_selection
#
# Transformers with a get_support method, implemented via FeatureSelectionWrapperDF
#


class VarianceThresholdDF(
    FeatureSelectionWrapperDF[VarianceThreshold], native=VarianceThreshold
):
    """
    DataFrame wrapper of :class:`~sklearn.feature_selection.VarianceThreshold`.
    """


class RFEDF(FeatureSelectionWrapperDF[RFE], native=RFE):
    """
    DataFrame wrapper of :class:`~sklearn.feature_selection.RFE`.
    """


class RFECVDF(FeatureSelectionWrapperDF[RFECV], native=RFECV):
    """
    DataFrame wrapper of :class:`~sklearn.feature_selection.RFECV`.
    """


class SelectFromModelDF(
    FeatureSelectionWrapperDF[SelectFromModel], native=SelectFromModel
):
    """
    DataFrame wrapper of :class:`~sklearn.feature_selection.SelectFromModel`.
    """


class SelectPercentileDF(
    FeatureSelectionWrapperDF[SelectPercentile], native=SelectPercentile
):
    """
    DataFrame wrapper of :class:`~sklearn.feature_selection.SelectPercentile`.
    """


class SelectKBestDF(FeatureSelectionWrapperDF[SelectKBest], native=SelectKBest):
    """
    DataFrame wrapper of :class:`~sklearn.feature_selection.SelectKBest`.
    """


class SelectFprDF(FeatureSelectionWrapperDF[SelectFpr], native=SelectFpr):
    """
    DataFrame wrapper of :class:`~sklearn.feature_selection.SelectFpr`.
    """


class SelectFdrDF(FeatureSelectionWrapperDF[SelectFdr], native=SelectFdr):
    """
    DataFrame wrapper of :class:`~sklearn.feature_selection.SelectFdr`.
    """


class SelectFweDF(FeatureSelectionWrapperDF[SelectFwe], native=SelectFwe):
    """
    DataFrame wrapper of :class:`~sklearn.feature_selection.SelectFwe`.
    """


class GenericUnivariateSelectDF(
    FeatureSelectionWrapperDF[GenericUnivariateSelect], native=GenericUnivariateSelect
):
    """
    DataFrame wrapper of :class:`~sklearn.feature_selection.GenericUnivariateSelect`.
    """
