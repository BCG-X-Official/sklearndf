# Copyright (C) 2019-2026 Boston Consulting Group

"""
Configuration file for the Sphinx documentation builder.

Receives the majority of the configuration from pytools conf_base.py
"""

import sys
from pathlib import Path

_dir_base = Path(__file__).parent.parent / "base"
sys.path.insert(0, str(_dir_base))

# conf_base can only be imported after the base folder was added to the path
from conf_base import nitpick_ignore as _nitpick_ignore_base  # noqa: E402
from conf_base import set_config  # noqa: E402

# ----- set custom configuration -----

set_config(
    globals(),
    project="sklearndf",
    html_logo=str(Path("_images", "gamma_sklearndf_logo.png")),
    intersphinx_mapping={
        "arfs": ("https://arfs.readthedocs.io/en/latest/", None),
        "lightgbm": ("https://lightgbm.readthedocs.io/en/latest/", None),
        "pytools": ("https://bcg-x-official.github.io/pytools/", None),
        # the documentation of the newest scikit-learn release that sklearndf
        # supports: the stable documentation omits classes that newer releases
        # deprecate or remove, e.g., PassiveAggressiveClassifier; raise the version
        # together with the upper bound of scikit-learn in pyproject.toml
        "sklearn": ("https://scikit-learn.org/1.7/", None),
        "xgboost": ("https://xgboost.readthedocs.io/en/latest/", None),
    },
)

# References that cannot be resolved, in addition to those listed in conf_base. They
# are all created by the shared Sphinx extensions of pytools for members inherited from
# third-party classes, or refer to third-party objects without an intersphinx
# inventory; references in the docstrings of sklearndf itself must always resolve.
nitpick_ignore = [
    *_nitpick_ignore_base,
    # boruta publishes no Sphinx documentation, so its classes cannot be linked; the
    # docstrings of sklearndf refer to them as literals, but they also appear in type
    # hints and in the class docstrings that the DF wrapper classes adopt
    ("py:class", "boruta.boruta_py.BorutaPy"),
    # arfs cannot be installed with the docs dependencies (arfs 3 requires Python
    # < 3.13), so the DF wrappers of its feature selectors are documented with the
    # private mock-ups that stand in for the missing classes, which appear in type
    # hints, and in the base classes of the wrappers with the private module omitted
    ("py:class", "sklearndf.transformation.extra._extra.BoostAGroota"),
    ("py:class", "sklearndf.transformation.extra._extra.GrootCV"),
    ("py:class", "sklearndf.transformation.extra._extra.Leshy"),
    ("py:class", "sklearndf.transformation.extra.BoostAGroota"),
    ("py:class", "sklearndf.transformation.extra.GrootCV"),
    ("py:class", "sklearndf.transformation.extra.Leshy"),
    # pytools refers to inherited methods of private scikit-learn classes by their
    # public module and the method name, without the class, which scikit-learn does
    # not document: methods of _MetadataRequester, of _SetOutputMixin, the
    # set_*_request methods created by RequestMethod, and the methods of
    # _VectorizerMixin
    ("py:meth", "sklearn.utils.get_metadata_routing"),
    ("py:meth", "sklearn.utils.set_output"),
    ("py:meth", "sklearn.utils.RequestMethod.__get__.<locals>.func"),
    ("py:meth", "sklearn.feature_extraction.text.build_analyzer"),
    ("py:meth", "sklearn.feature_extraction.text.build_preprocessor"),
    ("py:meth", "sklearn.feature_extraction.text.build_tokenizer"),
    ("py:meth", "sklearn.feature_extraction.text.decode"),
    ("py:meth", "sklearn.feature_extraction.text.get_stop_words"),
    # pytools refers to inherited properties of scikit-learn classes, which
    # scikit-learn documents only in the "Attributes" sections of the class
    # docstrings, not as objects of its inventory
    ("py:attr", "sklearn.compose.ColumnTransformer.named_transformers_"),
    ("py:attr", "sklearn.feature_extraction.text.TfidfVectorizer.idf_"),
    ("py:attr", "sklearn.pipeline.FeatureUnion.feature_names_in_"),
    ("py:attr", "sklearn.pipeline.FeatureUnion.n_features_in_"),
    ("py:attr", "sklearn.pipeline.FeatureUnion.named_transformers"),
    # the attribute summaries of pytools' class template list the annotation "steps"
    # of scikit-learn's private base class _BaseComposition, which autodoc does not
    # document, as it has neither a value nor a docstring
    ("py:obj", "sklearndf.pipeline.wrapper.FeatureUnionSparseFrames.steps"),
    ("py:obj", "sklearndf.transformation.wrapper.ColumnTransformerSparseFrames.steps"),
    # pytools renders the definition of a type alias with the short names of the
    # classes it refers to, which only resolve for classes of the alias's module:
    # sklearndf.wrapper.BaseLearner refers to scikit-learn's mixin classes
    ("py:class", "ClassifierMixin"),
    ("py:class", "RegressorMixin"),
    # pytools refers to method __call__ of metaclass EstimatorWrapperDFMeta, which it
    # inherits from type, as type.__call__, which the Python documentation does not
    # document
    ("py:meth", "type.__call__"),
]
