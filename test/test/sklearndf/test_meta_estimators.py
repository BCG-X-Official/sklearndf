# Copyright (C) 2019-2026 Boston Consulting Group

"""
Tests of the meta-estimator wrappers, e.g., voting and stacking estimators.
"""

import logging

import pandas as pd
import pytest
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, Ridge

from sklearndf.classification import (
    ClassifierChainDF,
    LogisticRegressionCVDF,
    LogisticRegressionDF,
    RandomForestClassifierDF,
    StackingClassifierDF,
    VotingClassifierDF,
)
from sklearndf.pipeline import ClassifierPipelineDF, PipelineDF, RegressorPipelineDF
from sklearndf.regression import (
    ElasticNetDF,
    LassoDF,
    LinearRegressionDF,
    MultiOutputRegressorDF,
    RandomForestRegressorDF,
    RegressorChainDF,
    RidgeCVDF,
    RidgeDF,
    StackingRegressorDF,
    VotingRegressorDF,
)
from sklearndf.transformation import ColumnTransformerDF, StandardScalerDF

log = logging.getLogger(__name__)


def test_meta_estimators() -> None:
    """
    Test the delegate estimators of meta-estimators.

    The native meta-estimator must receive the native delegate estimators, and only
    simple regressors and classifiers are accepted as delegates, not pipelines or
    transformers.
    """
    classifier_df = RandomForestClassifierDF()
    voting_classifier = VotingClassifierDF(estimators=[("rf", classifier_df)])
    assert voting_classifier.estimators == [("rf", classifier_df)]
    assert voting_classifier.native_estimator.estimators == [
        ("rf", classifier_df.native_estimator)
    ]

    with pytest.raises(
        TypeError,
        match=(
            "sklearndf meta-estimators only accept simple regressors and classifiers, "
            "but got: ClassifierPipelineDF"
        ),
    ):
        VotingClassifierDF(
            estimators=[
                ("rf", ClassifierPipelineDF(classifier=RandomForestClassifierDF()))
            ]
        )

    regressor_df = RandomForestRegressorDF()
    regressor = MultiOutputRegressorDF(estimator=regressor_df)
    assert regressor.estimator is regressor_df
    assert regressor.native_estimator.estimator is regressor_df.native_estimator
    assert is_regressor(regressor)

    with pytest.raises(
        TypeError,
        match=(
            "sklearndf meta-estimators only accept simple regressors and classifiers, "
            "but got: RegressorPipelineDF"
        ),
    ):
        MultiOutputRegressorDF(
            estimator=RegressorPipelineDF(regressor=RandomForestRegressorDF())
        )

    classifier = ClassifierChainDF(base_estimator=classifier_df)
    assert classifier.estimator is classifier_df
    assert classifier.native_estimator.base_estimator is classifier_df.native_estimator
    assert is_classifier(classifier)

    with pytest.raises(
        TypeError,
        match=(
            "sklearndf meta-estimators only accept simple regressors and classifiers, "
            "but got: SimpleImputer"
        ),
    ):
        ClassifierChainDF(base_estimator=SimpleImputer())


def test_meta_estimator_without_delegate() -> None:
    """
    Test that a meta-estimator without a delegate estimator raises an error.
    """
    # the attribute names are listed in a fixed order
    with pytest.raises(
        ValueError,
        match=(
            r"^meta-estimator of type RegressorChainDF must have one of attributes "
            r"base_estimator, estimator, estimators, but none found$"
        ),
    ):
        RegressorChainDF(base_estimator=None)


def test_meta_estimator_set_params(
    diabetes_features: pd.DataFrame, diabetes_target_sr: pd.Series
) -> None:
    """
    Test that set_params updates the DF delegate estimators of a meta-estimator.

    Replacing delegate estimators must never leave stale DF wrappers behind, whether
    the new list of estimators has a different or the same length, and DF wrappers of
    delegate estimators that were not replaced are retained.
    """
    ridge_df = RidgeDF()
    lasso_df = LassoDF()

    # a list of native estimators of a different length
    voting = VotingRegressorDF(estimators=[("a", ridge_df), ("b", lasso_df)])
    ridge = Ridge()
    voting.set_params(estimators=[("a", ridge)])
    assert voting.estimators == [("a", ridge)]
    voting.fit(diabetes_features, diabetes_target_sr)
    ((name, estimator),) = voting.estimators
    assert name == "a"
    assert type(estimator) is Ridge

    # a list of native estimators of the same length
    voting = VotingRegressorDF(estimators=[("a", ridge_df), ("b", lasso_df)])
    lasso = Lasso()
    voting.set_params(estimators=[("a", ridge), ("b", lasso)])
    assert voting.estimators == [("a", ridge), ("b", lasso)]
    voting.fit(diabetes_features, diabetes_target_sr)
    assert [type(estimator) for _, estimator in voting.estimators] == [Ridge, Lasso]

    # replacing one estimator by name keeps the DF wrapper of the other
    voting = VotingRegressorDF(estimators=[("a", ridge_df), ("b", lasso_df)])
    voting.set_params(b=lasso)
    assert voting.estimators == [("a", ridge_df), ("b", lasso)]
    assert voting.native_estimator.estimators == [
        ("a", ridge_df.native_estimator),
        ("b", lasso),
    ]

    # a list of DF estimators replacing native estimators
    voting = VotingRegressorDF(estimators=[("a", ridge), ("b", lasso)])
    voting.set_params(estimators=[("a", ridge_df), ("b", lasso)])
    assert voting.estimators == [("a", ridge_df), ("b", lasso)]
    assert voting.native_estimator.estimators == [
        ("a", ridge_df.native_estimator),
        ("b", lasso),
    ]

    # nested parameters keep the DF wrappers
    voting = VotingRegressorDF(estimators=[("a", ridge_df), ("b", lasso_df)])
    voting.set_params(a__alpha=0.5)
    assert voting.estimators == [("a", ridge_df), ("b", lasso_df)]
    assert ridge_df.alpha == 0.5

    # a single delegate estimator
    regressor_df = RandomForestRegressorDF()
    multi_output = MultiOutputRegressorDF(estimator=regressor_df)
    multi_output.set_params(estimator=ridge)
    assert multi_output.estimator is ridge
    multi_output.set_params(estimator=ridge_df)
    assert multi_output.estimator is ridge_df
    assert multi_output.native_estimator.estimator is ridge_df.native_estimator

    # get_params and clone round trips: clone requires that the constructor keeps a
    # list of native estimators as it is
    voting = VotingRegressorDF(estimators=[("a", ridge_df), ("b", lasso_df)])
    voting.set_params(**voting.get_params(deep=False))
    assert voting.estimators == [("a", ridge_df), ("b", lasso_df)]
    for voting_clone in [clone(voting), voting.clone()]:
        assert [type(estimator) for _, estimator in voting_clone.estimators] == [
            Ridge,
            Lasso,
        ]
    voting = VotingRegressorDF(estimators=[("a", ridge)])
    assert voting.clone().estimators[0][1] is not ridge


def test_stacking_regressor(
    diabetes_features: pd.DataFrame, diabetes_target_sr: pd.Series
) -> None:
    """
    Test stacking regressors in a pipeline, and stacking regressors of pipelines.

    Also tests that the final estimator is fitted with one feature per stacked
    pipeline.
    """
    # basic building blocks
    model1 = LinearRegressionDF()
    model2 = ElasticNetDF()
    feature_names = list(diabetes_features.columns)
    preprocessing = ColumnTransformerDF(
        [
            ("scaled", StandardScalerDF(), feature_names[1:]),
            ("keep", "passthrough", feature_names[:1]),
        ]
    )
    log.debug(preprocessing)

    # Pipeline with stack works
    pipeline = PipelineDF(
        [
            ("preprocessing", preprocessing),
            (
                "stack",
                StackingRegressorDF(
                    [
                        ("model1", model1),
                        ("model2", model2),
                    ]
                ),
            ),
        ]
    )

    assert is_regressor(pipeline)

    pipeline.fit(diabetes_features, diabetes_target_sr)
    log.debug(pipeline.predict(diabetes_features))

    # Stack of Pipelines doesn't
    stack_of_pipelines = StackingRegressorDF(
        estimators=[
            (
                "pipeline1",
                PipelineDF([("preprocessing", preprocessing), ("model1", model1)]),
            ),
            (
                "pipeline2",
                PipelineDF([("preprocessing", preprocessing), ("model2", model2)]),
            ),
            ("ignore", "drop"),
        ],
        final_estimator=RidgeCVDF(),
    )

    assert is_regressor(stack_of_pipelines)

    stack_of_pipelines.fit(diabetes_features, diabetes_target_sr)

    pred = stack_of_pipelines.predict(diabetes_features)
    assert isinstance(pred, pd.Series)

    assert not stack_of_pipelines.final_estimator.is_fitted
    final_estimator_fitted = stack_of_pipelines.final_estimator_
    assert final_estimator_fitted.feature_names_in_.to_list() == [
        "pipeline1",
        "pipeline2",
    ]


def test_stacking_classifier(
    iris_features: pd.DataFrame, iris_target_sr: pd.Series
) -> None:
    """
    Test stacking classifiers in a pipeline, and stacking classifiers of pipelines.

    With ``passthrough=True``, the final estimator is fitted on the class
    probabilities of each stacked pipeline and on the original features.
    """
    # basic building blocks
    model1 = LogisticRegressionCVDF()
    model2 = RandomForestClassifierDF(max_depth=5)
    feature_names = iris_features.columns.to_list()
    preprocessing = ColumnTransformerDF(
        [
            ("scaled", StandardScalerDF(), feature_names[1:]),
            ("keep", "passthrough", feature_names[:1]),
        ]
    )

    # Pipeline with stack works
    pipeline = PipelineDF(
        [
            ("preprocessing", preprocessing),
            (
                "stack",
                StackingClassifierDF(
                    [
                        ("model1", model1),
                        ("model2", model2),
                    ]
                ),
            ),
        ]
    )

    assert is_classifier(pipeline)

    pipeline.fit(iris_features, iris_target_sr)

    # Stack of Pipelines doesn't
    stack_of_pipelines = StackingClassifierDF(
        estimators=[
            (
                "pipeline1",
                PipelineDF([("preprocessing", preprocessing), ("model1", model1)]),
            ),
            (
                "pipeline2",
                PipelineDF([("preprocessing", preprocessing), ("model2", model2)]),
            ),
            ("ignore", "drop"),
        ],
        final_estimator=LogisticRegressionDF(),
        passthrough=True,
    )

    assert is_classifier(pipeline)

    stack_of_pipelines.fit(iris_features, iris_target_sr)

    pred = stack_of_pipelines.predict_proba(iris_features)
    assert isinstance(pred, pd.DataFrame)
    assert pred.columns.to_list() == ["setosa", "versicolor", "virginica"]

    assert not stack_of_pipelines.final_estimator.is_fitted
    final_estimator_fitted = stack_of_pipelines.final_estimator_
    assert final_estimator_fitted.feature_names_in_.to_list() == [
        "pipeline1_setosa",
        "pipeline1_versicolor",
        "pipeline1_virginica",
        "pipeline2_setosa",
        "pipeline2_versicolor",
        "pipeline2_virginica",
        "sepal length (cm)",
        "sepal width (cm)",
        "petal length (cm)",
        "petal width (cm)",
    ]
