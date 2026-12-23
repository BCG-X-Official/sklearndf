Release Notes
=============

.. |lightgbm| replace:: :external+lightgbm:doc:`lightgbm <index>`
.. |xgboost| replace:: :external+xgboost:doc:`xgboost <index>`
.. |mypy| replace:: :external+mypy:doc:`mypy <index>`
.. |nbsp| unicode:: 0xA0
   :trim:

*sklearndf* 2.5
---------------

*sklearndf* |nbsp| 2.5 requires Python |nbsp| 3.12 or later and *gamma-pytools*
|nbsp| 3.1 or later, and drops support for Python |nbsp| 3.11 and earlier and for
*gamma-pytools* |nbsp| 3.0 and earlier. It adds support for Python |nbsp| 3.14 and
*pandas* |nbsp| 3, and supports *scikit-learn* |nbsp| 1.3 to 1.7. It uses the type
system of current Python versions: generic classes and functions are declared with
type parameter lists (PEP |nbsp| 695), and type aliases with the ``type`` statement.

Some API changes break existing code: the DF wrappers of meta-estimators now retain
the DF estimators passed to them, :class:`.ARFSWrapperDF` is split into two base
classes, *sklearndf* raises exceptions instead of failing ``assert`` statements, and
the module-level type variables are removed. Several bugs found on the way are fixed,
among them in :meth:`.TransformerNPDF.transform`, :class:`.ClusterPipelineDF` and
in cloning meta-estimators. The documentation builds without any warnings, so that
every cross-reference resolves.

*sklearndf* is now released on PyPI only, no longer as a conda package, and is built
with `uv <https://docs.astral.sh/uv/>`__ and GitHub Actions, using the reusable
workflow and the shared Sphinx build of *gamma-pytools*.

2.5.0
~~~~~

- API: add support for Python |nbsp| 3.14 and *pandas* |nbsp| 3
- API: drop support for Python |nbsp| 3.11 and earlier, and for *gamma-pytools* |nbsp| 3.0
  and earlier; *sklearndf* now requires Python |nbsp| 3.12 or later and
  *gamma-pytools* |nbsp| 3.1 or later
- API: *sklearndf* no longer uses ``AllTracker``, which *gamma-pytools* |nbsp| 3.1
  removes: the modules no longer validate their ``__all__`` declarations when they are
  imported, and the exported objects no longer have a ``__publicmodule__`` attribute.
  A unit test now validates the ``__all__`` declarations of all modules. Forward
  references in annotations are no longer resolved at import time, so
  :func:`inspect.signature` may show string annotations for classes declared in modules with ``from __future__ import annotations``, such as
  :class:`.MetaEstimatorWrapperDF` and :class:`.ClusterWrapperDF`; use
  :func:`typing.get_type_hints` instead, which resolves annotations on demand
- API: all *sklearndf* modules can now be imported with every supported
  *scikit-learn* version. The private modules defining the DF classes that need a
  newer *scikit-learn* version, such as :class:`.FixedThresholdClassifierDF`
  (*scikit-learn* |nbsp| 1.5) and :class:`.SelfTrainingClassifierDF`
  (*scikit-learn* |nbsp| 1.6), define and export them only if the installed version
  supports them, instead of failing to import; the classes exported by the public
  modules are unchanged
- API: meta-estimators such as :class:`.VotingClassifierDF`,
  :class:`.MultiOutputRegressorDF` and :class:`.ClassifierChainDF` now retain DF
  estimators passed as delegate estimators, instead of replacing them with their
  native counterparts, and return them through their ``estimator``,
  ``base_estimator`` and ``estimators`` properties; the lists of estimators may mix
  DF and native estimators. The native meta-estimator is still initialized with the
  native counterparts, which :meth:`~.EstimatorDF.get_params` also returns, and the
  warning previously issued when DF estimators were replaced is therefore no longer
  issued
- API: :class:`.ARFSWrapperDF` is no longer a meta-estimator; it is now the base class
  for *arfs* feature selectors without a delegate estimator, such as
  :class:`.GrootCVDF`; new class :class:`.ARFSMetaEstimatorWrapperDF` is the base class
  for selectors with a delegate estimator, such as :class:`.LeshyDF` and
  :class:`.BoostAGrootaDF`
- API: *sklearndf* raises exceptions instead of failing ``assert`` statements, so the
  checks also apply when Python runs with optimizations enabled (``-O``):
  :attr:`.SupervisedLearnerDF.output_names_` raises a :class:`RuntimeError` if the
  learner was created with :meth:`~.EstimatorWrapperDF.from_fitted` without output
  names; all other former ``assert`` statements are internal consistency checks, which
  the public API already guards against, and which now raise exceptions instead
- API: :class:`.MultiOutputClassifierDF` raises a :class:`TypeError` instead of a
  :class:`ValueError` if the native classifier does not return a list of predictions
- API: generic classes and functions are declared with type parameter lists
  (PEP |nbsp| 695), e.g.,
  ``class RegressorWrapperDF[T_NativeRegressor: RegressorMixin](...)``, and type
  aliases with the ``type`` statement. The module-level type variables, such as
  ``T_NativeEstimator`` and ``T_FinalRegressorDF``, are removed; none of them was
  exported, and the type parameters keep their names and bounds. Generic classes are
  parameterized as before, e.g., ``RegressorPipelineDF[RidgeDF]``. Type checkers now
  infer the variance of the type parameters, instead of treating them as invariant.
  The metaclass :class:`.EstimatorWrapperDFMeta` remains generic; classes without type
  parameters of their own, such as :class:`.RidgeDF`, still have an empty
  ``__type_params__``. With ``from __future__ import annotations``,
  :func:`typing.get_type_hints` resolves annotations that use type parameters of a
  class, such as those of :attr:`.EstimatorWrapperDF.native_estimator` and
  :meth:`.EstimatorWrapperDF.from_fitted`, only if the class's ``__type_params__`` are
  passed in the local namespace; the Sphinx extensions of *gamma-pytools* do this
- API: the type alias ``BaseLearner``, which annotates the ``estimator`` and
  ``estimators`` properties of :class:`.MetaEstimatorWrapperDF`, is now declared with
  the ``type`` statement and exported from :mod:`sklearndf.wrapper`
- API: methods returning an instance of the class they are called on, such as
  :meth:`~.EstimatorDF.fit`, :meth:`~.EstimatorDF.set_params`,
  :meth:`~.EstimatorDF.clone` and :meth:`~.EstimatorWrapperDF.from_fitted`, are
  annotated with :data:`~typing.Self` instead of a type variable
- API: widen the annotations of arguments that already accepted more types:
  :meth:`.SupervisedLearnerDF.score` and its implementations accept a data frame as
  arg ``y``, as documented, and :meth:`.TransformerWrapperDF.fit_transform` accepts a
  data frame as arg ``y``, as :meth:`.TransformerDF.fit_transform` does; the numpy
  adapters such as :class:`.RegressorNPDF` accept numpy arrays, sparse matrices,
  series and data frames as arg ``X`` of all their methods, and
  :meth:`.SupervisedLearnerNPDF.score` accepts a data frame as arg ``y``; the
  ``sample_weight`` parameter of :meth:`.SupervisedLearnerPipelineDF.score` is
  annotated as an optional series. No behaviour changes
- API: :meth:`.LearnerPipelineDF.preprocess` accepts a series as arg ``X``, as the
  other methods of the pipeline do, and returns it unchanged if the pipeline has no
  preprocessing step; for a data frame, it still returns a data frame
- FIX: :meth:`.TransformerNPDF.transform` called the ``predict`` method of its
  delegate transformer instead of ``transform``, and failed with an
  :class:`AttributeError`
- FIX: the ``labels_`` property of a fitted :class:`.ClusterPipelineDF` failed with a
  :class:`TypeError`, as the pipeline declared the method that provides the labels as
  a property
- FIX: the output feature names of a :class:`.FeatureUnionDF` whose transformers are
  all dropped failed with a :class:`TypeError`; they are now an empty index
- FIX: :meth:`~.EstimatorDF.set_params` of meta-estimators such as
  :class:`.VotingRegressorDF` and :class:`.MultiOutputRegressorDF` now updates the DF
  delegate estimators returned by the ``estimator``, ``base_estimator`` and
  ``estimators`` properties when it replaces delegate estimators, as a whole or by
  name; previously these properties could return stale DF estimators that the
  meta-estimator no longer used
- FIX: meta-estimators with a list of delegate estimators, such as
  :class:`.VotingRegressorDF` and :class:`.VotingClassifierDF`, can be cloned with
  :meth:`~.EstimatorDF.clone` and :func:`sklearn.base.clone`; their constructor no
  longer replaces a list of native estimators with a copy, which made cloning fail.
  As cloning uses :meth:`~.EstimatorDF.get_params`, the delegate estimators of the
  clone are the native counterparts of the original's DF delegate estimators
- FIX: DF estimators no longer pass the ``copy`` argument to
  :meth:`pandas.DataFrame.reindex` when they align the columns of their input with
  the features they were fitted with, which issued a deprecation warning with
  *pandas* |nbsp| 3 whenever the column index of the input was not the identical
  index object, i.e., on almost every call of ``predict`` or ``transform``; an input
  whose columns are already in the expected order is passed on without reindexing
  and without a copy
- FIX: :class:`.IsotonicRegressionDF` can be fitted on a single sparse column, which
  failed with an :class:`AttributeError`
- FIX: :func:`typing.get_type_hints` no longer fails with a :class:`NameError` for the
  ``__init__`` method of DF classes whose native class has no ``__init__`` of its own,
  such as :class:`.LabelEncoderDF`
- FIX: the :class:`RuntimeError` raised when instantiating an estimator that is not
  available now includes the reason why importing the native estimator failed, e.g.,
  for packages that are installed but cannot be imported
- FIX: the error message for meta-estimators without a delegate estimator, or with
  more than one, now lists the possible attributes ``base_estimator``, ``estimator``
  and ``estimators`` in a fixed order, instead of an order that changed from one
  Python process to the next
- DOC: document the exceptions raised by the constructors of the learner pipelines,
  by :meth:`.SupervisedLearnerDF.score`, by indexing a pipeline with a slice
  (``__getitem__`` of :class:`.PipelineWrapperDF`) and by the ``estimator`` and
  ``estimators`` properties of :class:`.MetaEstimatorWrapperDF`;
  document the constants :attr:`.ClusterWrapperDF.COL_LABELS`,
  :attr:`.FeatureUnionWrapperDF.DROP` and :attr:`.FeatureUnionWrapperDF.PASSTHROUGH`
- DOC: the class docstrings that the DF wrapper classes adopt from the native
  estimators no longer contain ``:doc:`` roles of the native package (e.g., in
  :class:`.XGBRegressorDF`), which are rendered as literals, or references to
  footnotes that are not adopted (e.g., in :class:`.KernelPCADF` with
  *scikit-learn* |nbsp| 1.3); the DF wrappers of mock-ups for estimators that cannot
  be imported keep their own docstrings, which name the missing native estimator,
  instead of the docstring of the mock-up
- DOC: the tutorial notebook and the quickstart example in the README run with current
  versions of *scikit-learn* and *pandas* again
  (``OneHotEncoder(sparse_output=False)`` instead of ``sparse=False``, the default
  ``missing_values`` of ``SimpleImputer``, and
  ``fetch_openml(..., parser="liac-arff")`` for *pandas* |nbsp| 3), and the tutorial
  notebook is committed with current outputs
- DOC: the README and the PyPI description describe the installation with
  `uv <https://docs.astral.sh/uv/>`__ or pip, without conda, and show the status of
  the GitHub Actions workflow instead of the Azure Pipelines badges
- BUILD: require the first releases of the run dependencies that support Python
  |nbsp| 3.12: *numpy* |nbsp| 1.26, *pandas* |nbsp| 2.1.1, *scipy* |nbsp| 1.11.2,
  *scikit-learn* |nbsp| 1.3.1 and *packaging* |nbsp| 23.2; *scikit-learn* |nbsp| 1.8
  is not supported yet
- BUILD: *sklearndf* is no longer released as a conda package, only on PyPI. Replace
  flit, tox, conda, ``environment.yml`` and the ``make.py`` build script with
  `uv <https://docs.astral.sh/uv/>`__: the package metadata moves to the
  ``[project]`` table of ``pyproject.toml`` (PEP |nbsp| 621) and the build backend is
  ``uv_build``. Set up the development environment with ``uv sync``, run the tests with
  ``uv run pytest`` and build with ``uv build``. The ``testing`` and ``docs`` extras
  are replaced by the dependency groups ``test``, ``docs``, ``notebooks`` and ``dev``,
  so ``pip install sklearndf[testing]`` no longer installs the test dependencies. The
  tests run with the lowest and the highest dependency versions that
  ``pyproject.toml`` allows, using ``uv``'s ``lowest-direct`` and ``highest``
  resolutions, instead of the ``[build.matrix.min|max]`` tables, which are removed
- BUILD: add ``scripts/check_version.py`` and a unit test, which verify that
  ``__version__`` in ``src/sklearndf/__init__.py`` matches the version in
  ``pyproject.toml``, the built distributions and the name of the release tag
- BUILD: move the CI/CD from Azure Pipelines to GitHub Actions. The workflow calls the
  reusable workflow of *gamma-pytools*, which *sklearndf* shares with *pytools* and
  *facet*, and also publishes releases (to PyPI, as GitHub releases and to GitHub
  Pages). Releases are made by pushing a tag named after the version (e.g.,
  ``2.5.0``) on the ``2.5.x`` branch; only repository admins can create such tags.
  This replaces the ``dev/<version>`` and ``release/<version>`` branches, the merge
  into ``release/<version>`` and the back-merge; see the contribution guide
- BUILD: the documentation of the current release can be re-deployed to GitHub Pages
  by a manual run of the CI workflow with the option ``redeploy-docs``, after fixes
  that leave the package unchanged (e.g., to the documentation pages); the workflow
  refuses if the package sources or metadata changed since the release tag, so that
  the documentation always matches the released package
- BUILD: replace *black*, *isort*, *flake8* and *pyupgrade* with
  `ruff <https://docs.astral.sh/ruff/>`__ for linting, import sorting and formatting,
  with all rules enabled, and update the pre-commit hooks to those of
  *gamma-pytools* |nbsp| 3.1; run them with ``pre-commit run --all-files``. All
  violations are resolved; the stub docstrings of the DF wrapper classes now have one
  uniform form, which does not change the generated documentation. Sequences that are
  combined element by element are now required to have equal lengths
  (``zip(..., strict=True)``)
- BUILD: imports that are only used in annotations are declared in
  ``if TYPE_CHECKING:`` blocks (ruff rules ``TC001`` to ``TC003``). All modules follow
  the convention of the type-checking import hook of *gamma-pytools* |nbsp| 3.1, which
  the documentation build installs to resolve these annotations: ``TYPE_CHECKING`` is
  only imported as ``from typing import TYPE_CHECKING``, and only used as
  ``if TYPE_CHECKING:``. A unit test imports all modules with the hook installed, and
  resolves the annotations of all functions and methods; another one checks that the
  bounds and constraints of all type parameters and the values of all type aliases
  resolve without the hook. A few annotations of non-public helpers, e.g.
  ``_get_features_out`` of the *boruta* and *arfs* wrappers and
  ``_make_learner_np_df`` of the stacking wrappers, resolve with
  :func:`typing.get_type_hints` only when the type-checking import hook of
  *gamma-pytools* is installed, as for the documentation build
- BUILD: |mypy| checks *sklearndf* against the real types of its dependencies:
  the mypy pre-commit hook installs *gamma-pytools*, *numpy*, *pandas*, *scipy*,
  *scikit-learn*, *packaging*, |lightgbm|, |xgboost|, *pytest* and *Sphinx*, plus the
  stub packages *pandas-stubs* and *scipy-stubs*, with the same version ranges as
  ``pyproject.toml``; only packages without any type information (*scikit-learn*,
  *joblib*, *boruta* and *arfs*) are ignored, instead of also treating *numpy*,
  *pandas*, *scipy*, |lightgbm| and |xgboost| as untyped
- BUILD: build the documentation with the shared Sphinx configuration of
  *gamma-pytools* |nbsp| 3.1. It builds without warnings in the nitpicky mode of that
  configuration, so that every cross-reference must resolve: references to removed
  APIs and to packages without Sphinx documentation, e.g., *boruta*, are written as
  literals, wrong paths are corrected, and the intersphinx mapping links to the
  documentation of *scikit-learn* |nbsp| 1.7, the newest supported release, and of
  *arfs*. New unit tests build the docstrings of all public modules offline in
  nitpicky mode (``test_doc_links.py``), and check that every exception raised
  explicitly by a public function or method is documented with a ``:raises:`` field
  (``test_doc_raises.py``); both skip members defined outside *sklearndf*, e.g.,
  those that the DF classes inherit from *scikit-learn*, and the DF wrapper classes
  of native estimators remain exempt from the parameter validation of
  ``test_docs.py``
- BUILD: remove the unused ``config`` folder (``test_config.yml`` and
  ``spelling.dic``)


*sklearndf* 2.4
---------------

*sklearndf* |nbsp| 2.4 adds support for
`scikit-learn 1.7 <https://scikit-learn.org/1.7>`_, and drops support for
*scikit-learn* |nbsp| 1.2 and earlier, and Python |nbsp| 3.8 and earlier.

2.4.2
~~~~~

- FIX: update :class:`.ColumnTransformerDF` to correctly handle column selectors created
  with scikit-learn's :class:`~sklearn.compose.make_column_selector`


2.4.1
~~~~~

- FIX: implement method ``__sklearn_is_fitted__`` of :class:`.EstimatorDF`, introduced in
  *scikit-learn* |nbsp| 1.3, to correctly report if the estimator is fitted


2.4.0
~~~~~

- API: add DF wrapper classes :class:`.FixedThresholdClassifierDF`
  and :class:`.TunedThresholdClassifierCVDF` for native classifiers
  :class:`~sklearn.model_selection.FixedThresholdClassifier` and
  :class:`~sklearn.model_selection.TunedThresholdClassifierCV`, respectively
- API: add DF wrapper class :class:`.SelfTrainingClassifierDF` for native classifier
  :class:`~sklearn.semi_supervised.SelfTrainingClassifier`
- API: support tag propagation introduced in *scikit-learn* |nbsp| 1.6
- API: add utility function ``is_scalar_nan`` that had been removed from
  ``sklearndf.utils``


*sklearndf* 2.3
---------------


2.3.0
~~~~~

*sklearndf* 2.3 adds support for
`scikit-learn 1.3 <https://scikit-learn.org/1.3>`_
and drops support for *scikit-learn* |nbsp| 0.24.

- API: add DF wrapper classe :class:`.HDBSCANDF` for native estimator
  :class:`~sklearn.cluster.HDBSCAN`
- API: add DF wrapper class :class:`.TargetEncoderDF` for native estimator
  :class:`~sklearn.preprocessing.TargetEncoder`


*sklearndf* 2.2
---------------

*sklearndf* 2.2 adds support for
`scikit-learn 1.2 <https://scikit-learn.org/1.2>`_, and enhances the EstimatorDF
API.


2.2.1
~~~~~

- VIZ: use *scikit-learn*'s native HTML representation of estimators, if available


2.2.0
~~~~~

*sklearndf* 2.2 adds support for
`scikit-learn 1.2 <https://scikit-learn.org/1.2>`_.
It drops support for *scikit-learn* |nbsp| 0.23 and earlier due to incomplete
support of sparse output (see below).

- API: DF estimators now support native estimators using sparse matrices as input or
  output, and automatically convert them to or from sparse :class:`~pandas.DataFrame`
  objects
- API: new property :attr:`.EstimatorDF.output_names_` to get the names of the output
  columns the estimator was fitted with
- API: new method :attr:`.LearnerPipelineDF.preprocess` to apply the preprocessing step
  to a data frame
- API: remove properties ``feature_names_out_`` and ``feature_names_original_`` from
  class :class:`.LearnerPipelineDF`
- API: :class:`~pandas.Index` instances obtained from
  :attr:`.EstimatorDF.feature_names_in_` and :attr:`.TransformerDF.feature_names_out_`
  are now named ``"feature"`` instead of ``"feature_in"`` and ``"feature_out"``,
  respectively, and :class:`~pandas.Series` instances obtained from
  :attr:`.TransformerDF.feature_names_original_` are now named ``"feature_original"``
  instead of ``"feature_in"``, and their indices are now named ``"feature"`` instead
  of ``"feature_out"``; this is to separate the semantics of the originating property
  from the column index, which may be used in other contexts



*sklearndf* 2.1
---------------

*sklearndf* 2.1 adds support for
`scikit-learn 1.1 <https://scikit-learn.org/1.1>`_.


2.1.1
~~~~~

This is a maintenance release to catch up with *sklearndf* |nbsp| 2.0.2.


2.1.0
~~~~~

- API: new clusterer :class:`.BisectingKMeansDF`
- API: new transformer :class:`.MiniBatchNMFDF`
- API: new transformer :class:`.RandomTreesEmbeddingDF`; note that class
  :class:`~sklearn.ensemble.RandomTreesEmbedding` existed previously in *scikit-learn*,
  but is based on :class:`~sklearn.base.TransformerMixin` only as of
  *scikit-learn* |nbsp| 1.1
- API: support parameters ``max_categories`` and ``min_frequency`` of
  :class:`.OneHotEncoderDF`, introduced in *scikit-learn* |nbsp| 1.1
- API: support array-like values for parameter ``drop`` of :class:`.OneHotEncoderDF`
- API: support ``"passthrough"`` as a transformer in :class:`.FeatureUnionDF`
- API: remove ``GeneralizedLinearRegressorDF`` since the underlying native estimator is
  a base class and not intended to be used as a regressor of its own


*sklearndf* 2.0
---------------

*sklearndf* 2.0 adds support for
`scikit-learn 1.0 <https://scikit-learn.org/1.0>`_,
adds data frame support for clusterers along with additional API enhancements and
improvements, and is now subject to static type checking with |mypy|.


2.0.2
~~~~~

- BUILD: add support for :mod:`pandas` 2.0 and above
- FIX: property ``n_components_`` of :class:`.PCADF` now returns the value of
  ``PCA.n_components_``, not ``PCA.n_components``
- FIX: detect missing and extra columns when validating data frames resulting from
  transforms, even when the total column count is correct


2.0.1
~~~~~

- API: upon declaration of new wrapper classes, automatically validate that their
  associated native estimators are compatible with the wrapper class
- API: new public constants ``DROP`` and ``PASSTHROUGH`` in
  :class:`.ColumnTransformerDF`
- FIX: base :class:`.LGBMClassifierDF` and :class:`.XGBClassifierDF` on the
  the correct wrapper class :class:`.ClassifierWrapperDF`
- FIX: support array-like values for parameter ``drop`` of :class:`.OneHotEncoderDF`
- FIX: various minor tweaks and stability improvements


2.0.0
~~~~~

- API: :class:`.ClassifierDF` and :class:`.RegressorDF` get a new base class
  :class:`.SupervisedLearnerDF`, which in turn is based on :class:`.LearnerDF`;
  :class:`.SupervisedLearnerDF` implements method :meth:`~.SupervisedLearnerDF.score`,
  which is no longer implemented by :class:`.LearnerDF`
- API: new class :class:`.ClusterDF`, based on :class:`.LearnerDF`
- API: class :class:`.EstimatorDF` now implements the
  :class:`~pytools.expression.HasExpressionRepr` mix-in, rendering estimator
  representations as :class:`~pytools.expression.Expression` objects to enable better
  formatting
- API: added data frame support for method
  :meth:`~.PartialFitRegressorWrapperDF.partial_fit`
- API: removed ``OutlierRemoverDF``
- API: removed dependency on package |lightgbm|: :class:`.LGBMClassifierDF` and
  :class:`.LGBMRegressorDF` are still available if |lightgbm| is installed
- API: added support for |xgboost|: :class:`.XGBClassifierDF` and
  :class:`.XGBClassifierDF` are available if |xgboost| is installed
- API: DF wrapper classes are now created using proper class declarations to better
  conform with Python type conventions checked by |mypy|;
  see :mod:`sklearndf.wrapper` for details
- API: remove functions ``make_df_estimator``, ``make_df_classifier``,
  ``make_df_regressor``, and ``make_df_transformer`` which are now obsolete
- API: move some classes in :mod:`sklearndf.wrapper` to sub-packages
  :mod:`sklearndf.wrapper.stacking` and :mod:`sklearndf.wrapper.numpy` to improve
  package navigability and to achieve better de-coupling of the underlying code;
  this change also moves :class:`~.StackingClassifierWrapperDF` and
  :class:`~.StackingRegressorWrapperDF` to package :mod:`sklearndf.wrapper.stacking`


*sklearndf* 1.2
---------------

This release adds support for `scikit-learn 0.24 <https://scikit-learn.org/0.24/>`_.


1.2.3
~~~~~

This is a maintenance release to catch up with *sklearndf* |nbsp| 1.1.3.


1.2.2
~~~~~

This release makes small API tweaks, and catches up with *sklearndf* |nbsp| 1.1.2.

- API: make type hints more specific in signatures for
  ``make_df_transformer``, ``make_df_classifier``, and
  ``make_df_regressor``


1.2.1
~~~~~

This is a maintenance release to catch up with *sklearndf* |nbsp| 1.1.1.


1.2.0
~~~~~

- API: add `DF` adaptations for classes introduced by *scikit-learn* |nbsp| 0.24:
  :class:`.PolynomialCountSketchDF` and :class:`.SequentialFeatureSelectorDF`


*sklearndf* 1.1
---------------

1.1.3
~~~~~

This release relaxes package dependencies to support any `numpy` version `1.x` from
1.16.


1.1.2
~~~~~

This release improves compatibility with `scikit-learn` and fixes bugs.

- API: add full support for the
  `_estimator_type <https://scikit-learn.org/stable/glossary.html#term-_estimator_type>`__
  attribute
- FIX: do not reset transformers when calling :meth:`.TransformerDF.inverse_transform`
- FIX: accept `"passthrough"` as value for arg `remainder` of
  :class:`.ColumnTransformerDF`


1.1.1
~~~~~

This release addresses compatibility issues with meta-estimators.

- FIX: support complex DF estimators inside ``StackingEstimatorDF``
- FIX: raise an exception if a base estimator is not supported by one of `sklearndf`'s
  implementations for DF meta-estimators


1.1.0
~~~~~

This release exposes the `wrapper` API used to generate augmented DF estimators from
native `scikit-learn` estimators.

- API: expose the :class:`.EstimatorWrapperDF` class hierarchy through the new
  :mod:`sklearndf.wrapper` package
- API: create new `scikit-learn` wrapper classes with the new functions
  ``make_df_estimator``, ``make_df_classifier``, ``make_df_regressor``,
  and ``make_df_transformer``


*sklearndf* 1.0
---------------

1.0.2
~~~~~

This is a maintenance release focusing on enhancements to the CI/CD pipeline and bug
fixes.

- FIX: correctly mirror ``__init__`` signatures of native estimators to their
  corresponding DF estimators
- FIX: do not mirror native estimator class attributes and protected members to
  DF estimators
- FIX: support ``"passthrough"`` transformer in :class:`.ColumnTransformerDF`
- FIX: support ``drop`` parameter in :class:`.OneHotEncoderDF`
- BUILD: add support for `numpy` |nbsp| 1.20
- BUILD: updates and changes to the CI/CD pipeline


1.0.1
~~~~~

Initial release.
