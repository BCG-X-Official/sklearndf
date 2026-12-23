# Copyright (C) 2019-2026 Boston Consulting Group

"""
The members of sklearndf that mirror native estimators, shared by the docstring tests.

The DF wrapper classes adopt the signatures and docstrings of the native estimators
they wrap, and their metaclass copies the public methods and properties of the native
classes onto them, together with references to the native documentation. These
members are written in the docstring conventions of their native packages, e.g.,
numpydoc for scikit-learn. The docstring tests exempt them consistently:

- ``test_docs.py`` does not validate the parameter documentation of the objects
  matching :data:`MIRRORING_OBJECTS`;
- ``test_doc_links.py`` does not build the documentation of the members for which
  :func:`is_mirrored_member` is true, in the classes matching
  :data:`MIRRORING_OBJECTS`;
- ``test_doc_raises.py`` only inspects the source code of sklearndf, which does not
  contain the mirrored members.
"""

from __future__ import annotations

import re

from pytools.api import public_module_prefix

from sklearndf.wrapper import EstimatorWrapperDFMeta

__all__ = ["MIRRORING_OBJECTS", "is_mirrored_member"]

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
            # sparse frames version of FeatureUnion
            r"pipeline\.wrapper\.FeatureUnion\.",
        )
    )
    + ")"
)

_RE_MIRRORING_OBJECTS = re.compile(MIRRORING_OBJECTS)


def is_mirrored_member(cls: type, name: str, member: object) -> bool:
    """
    Check whether a member of a class of sklearndf mirrors a native estimator.

    This is the case for members defined outside sklearndf, e.g., the
    ``set_*_request`` methods that scikit-learn adds to every estimator class,
    including the classes of sklearndf, and for the members of a DF wrapper class
    matching :data:`MIRRORING_OBJECTS` that the metaclass copied from the native
    estimator class.

    :param cls: the class that has the member
    :param name: the name of the member
    :param member: the member, as returned by ``getattr(cls, name)``
    :return: ``True`` if the member mirrors a native estimator; ``False`` otherwise
    """
    module = getattr(member, "__module__", None)
    if isinstance(module, str) and module.split(".")[0] != "sklearndf":
        # defined outside sklearndf, e.g., by scikit-learn
        return True
    public_name = f"{public_module_prefix(cls.__module__)}.{cls.__qualname__}"
    if not _RE_MIRRORING_OBJECTS.match(public_name):
        return False
    # the native estimator class; abstract wrapper classes have none
    native: type | None = (
        getattr(cls, "__wrapped__", None)
        if isinstance(cls, EstimatorWrapperDFMeta)
        else None
    )
    return native is not None and name in vars(native)
