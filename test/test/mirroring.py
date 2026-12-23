# Copyright (C) 2019-2026 Boston Consulting Group

"""
The members of sklearndf that mirror native estimators, shared by the docstring tests.

The DF wrapper classes adopt the first paragraph of the docstrings of the native
estimators they wrap, and their metaclass adds forwarders for the public methods and
properties of the native classes, defined in sklearndf with docstrings that refer to
the native documentation. The parameter documentation of the wrapper classes is
written in the docstring conventions of their native packages, e.g., numpydoc for
scikit-learn, and classes of sklearndf also inherit members from the native classes.
The docstring tests exempt them consistently:

- ``test_docs.py`` does not validate the parameter documentation of the objects
  matching :data:`MIRRORING_OBJECTS`;
- ``test_doc_links.py`` does not build the documentation of the members for which
  :func:`is_foreign_member` is true, i.e., members defined outside sklearndf; it
  builds the forwarders and the adopted class docstrings;
- ``test_doc_raises.py`` only inspects the source code of sklearndf, which does not
  contain the members defined outside sklearndf.
"""

from __future__ import annotations

__all__ = ["MIRRORING_OBJECTS", "is_foreign_member"]

#: Regular expression matching the fully qualified names of the objects of sklearndf
#: that mirror native estimators: the DF wrapper classes and their members, given
#: with their public module path.
MIRRORING_OBJECTS = (
    r"sklearndf\.(?:"
    + "|".join(
        f"(?:{pattern})"
        for pattern in (
            # generated classes, except in the '.extra' subpackages
            r"(?:classification|clustering|regression|transformation)\.(?!extra\.).*",
            # LGBM estimators in the '.extra' packages
            r"(?:classification|regression)\.extra\.LGBM.*",
            # XGBoost estimators in the '.extra' packages
            r"(?:classification|regression)\.extra\.XGB.*",
            # BorutaPy package
            r"transformation\.extra\.BorutaDF",
            # ARFS package
            r"transformation\.extra\.BoostAGrootaDF",
            r"transformation\.extra\.GrootCVDF",
            r"transformation\.extra\.LeshyDF",
            # scikit-learn pipeline classes
            r"pipeline\.(PipelineDF|FeatureUnionDF).*",
            # sparse frames version of FeatureUnion, with the members it inherits
            # from scikit-learn's FeatureUnion
            r"pipeline\.wrapper\.FeatureUnionSparseFrames\.",
        )
    )
    + ")"
)


def is_foreign_member(member: object) -> bool:
    """
    Check whether a member of a module or class of sklearndf is defined outside it.

    This is the case, e.g., for the members that classes of sklearndf inherit from
    native estimator classes, such as the ``set_*_request`` methods that scikit-learn
    adds to every estimator class, and for objects that modules of sklearndf import
    from other packages.

    :param member: the member
    :return: ``True`` if the member is defined outside sklearndf; ``False``
        otherwise
    """
    module = getattr(member, "__module__", None)
    return isinstance(module, str) and module.split(".")[0] != "sklearndf"
