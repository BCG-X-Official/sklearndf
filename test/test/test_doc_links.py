# Copyright (C) 2019-2026 Boston Consulting Group

"""
Test that the docstrings of all public modules build in Sphinx without warnings.

The build runs in nitpicky mode, so that every cross-reference (e.g.,
``:class:`.Foo```) must resolve. It is offline: intersphinx is not used, so a
reference to a third-party or standard library object counts as resolved if the
referenced object can be imported.

The members that the DF wrapper classes mirror from the native estimators are not
built, see :func:`test.mirroring.is_mirrored_member`: their docstrings follow the
conventions of the native packages, and the full documentation build replaces them
with references to the native documentation.
"""

from __future__ import annotations

import builtins
import importlib
import importlib.util
import io
import logging
import pkgutil
import re
import sys
import textwrap
from typing import TYPE_CHECKING

from sphinx.application import Sphinx

import sklearndf
from test.mirroring import is_mirrored_member

if TYPE_CHECKING:
    from pathlib import Path

log = logging.getLogger(__name__)

# Sphinx configuration of the test build: document all public members of the
# public packages, without type hints (these are resolved by the Sphinx
# extensions of the full docs build) and without inherited members
_CONF_PY = textwrap.dedent("""
    project = "sklearndf"
    extensions = ["sphinx.ext.autodoc"]
    nitpicky = True
    autodoc_typehints = "none"
    autodoc_default_options = {
        "members": True,
        "undoc-members": True,
        "imported-members": True,
    }
    """)

# top-level packages that the docs build links to, besides the standard library:
# sklearndf itself and the packages in the intersphinx mapping of the docs build,
# defined in sphinx/source/conf.py and in the shared Sphinx configuration in folder
# sphinx/base
_LINKABLE_PACKAGES = {
    "arfs",
    "joblib",
    "lightgbm",
    "matplotlib",
    "mypy",
    "numpy",
    "pandas",
    "pytools",
    "scipy",
    "sklearn",
    "sklearndf",
    "sphinx",
    "xgboost",
}

# references that the docs build cannot resolve, and ignores in its configuration
# (nitpick_ignore in sphinx/source/conf.py): classes of boruta, which publishes no
# Sphinx documentation, in the class docstrings that the DF wrappers adopt
_UNLINKABLE_TARGETS = {"boruta.boruta_py.BorutaPy"}

# Sphinx may color its warnings with ANSI escape sequences
_RE_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")

_RE_MISSING_REFERENCE = re.compile(
    r"WARNING: py:\w+ reference target not found: (?P<target>.+?)(?: \[ref\.\w+\])?$"
)


def test_doc_links(tmp_path: Path) -> None:
    """
    Test that the docstrings of all public modules build in nitpicky mode.

    Fails on any Sphinx warning, except unresolved references to objects outside
    sklearndf that the full docs build links to via intersphinx.
    """
    src_dir = tmp_path / "source"
    src_dir.mkdir()
    (src_dir / "conf.py").write_text(_CONF_PY)
    (src_dir / "index.rst").write_text(
        "API\n===\n\n"
        + "".join(f".. automodule:: {module}\n\n" for module in _public_packages())
    )

    warnings = io.StringIO()
    app = Sphinx(
        srcdir=str(src_dir),
        confdir=str(src_dir),
        outdir=str(tmp_path / "build"),
        doctreedir=str(tmp_path / "doctrees"),
        buildername="dummy",
        status=None,
        warning=warnings,
        freshenv=True,
    )
    _SkipForeignMembers().connect(app)
    app.build()

    problems: list[str] = []
    for line in _RE_ANSI_ESCAPE.sub("", warnings.getvalue()).splitlines():
        if "WARNING" not in line and "ERROR" not in line:
            # continuation lines of a multi-line message
            continue
        match = _RE_MISSING_REFERENCE.search(line)
        if match and _is_linkable(match["target"]):
            continue
        problems.append(line)

    assert not problems, (
        f"{len(problems)} Sphinx warnings in docstrings:\n" + "\n".join(problems)
    )


class _SkipForeignMembers:
    # Skip the members of modules that are imported from outside sklearndf, and the
    # members of classes that mirror native estimators. Autodoc does not pass the
    # class to the skip handler, so we track the class whose docstring was processed
    # last: autodoc processes the docstring of a class before it filters its members.

    def __init__(self) -> None:
        self.current_class: type | None = None

    def connect(self, app: Sphinx) -> None:
        app.connect("autodoc-process-docstring", self.track_class)
        app.connect("autodoc-skip-member", self.skip_member)

    def track_class(  # noqa: PLR0917 (arguments of the Sphinx event)
        self,
        app: Sphinx,  # noqa: ARG002
        what: str,
        name: str,  # noqa: ARG002
        obj: object,
        options: object,  # noqa: ARG002
        lines: list[str],  # noqa: ARG002
    ) -> None:
        if what in ("class", "exception") and isinstance(obj, type):
            self.current_class = obj

    def skip_member(  # noqa: PLR0917 (arguments of the Sphinx event)
        self,
        app: Sphinx,  # noqa: ARG002
        what: str,
        name: str,
        obj: object,
        skip: bool,  # noqa: ARG002, FBT001
        options: object,  # noqa: ARG002
    ) -> bool | None:
        if what == "module":
            module = getattr(obj, "__module__", None)
            if isinstance(module, str) and not module.startswith("sklearndf"):
                return True
        elif (
            what in ("class", "exception")
            and self.current_class is not None
            and is_mirrored_member(self.current_class, name, obj)
        ):
            return True
        return None


def _public_packages() -> list[str]:
    # all packages and modules of sklearndf without a private component in their name
    return [
        "sklearndf",
        *sorted(
            module.name
            for module in pkgutil.walk_packages(sklearndf.__path__, prefix="sklearndf.")
            if not any(part.startswith("_") for part in module.name.split("."))
        ),
    ]


def _is_linkable(target: str) -> bool:
    # check whether the target is the fully qualified name of an existing object
    # that the docs build can link to: an object of sklearndf, of the standard
    # library, or of a package in the intersphinx mapping of the docs build
    if target.startswith("."):
        # relative references are only resolved by Sphinx
        return False
    if target in _UNLINKABLE_TARGETS or hasattr(builtins, target):
        return True

    parts = target.split(".")
    if parts[0] not in _LINKABLE_PACKAGES and parts[0] not in sys.stdlib_module_names:
        return False
    if importlib.util.find_spec(parts[0]) is None:
        # a package in the intersphinx mapping that is not installed with the test
        # dependencies, e.g., arfs: the reference cannot be checked offline
        return True
    return _object_exists(parts)


def _object_exists(parts: list[str]) -> bool:
    # check whether the object with the given qualified name, split into its parts,
    # can be imported
    for n_module_parts in range(len(parts), 0, -1):
        try:
            obj: object = importlib.import_module(".".join(parts[:n_module_parts]))
        except ImportError:
            continue
        try:
            for attribute in parts[n_module_parts:]:
                obj = getattr(obj, attribute)
        except AttributeError:
            return False
        except ImportError:
            # the module knows the attribute, but only provides it after an opt-in
            # import, e.g., scikit-learn's experimental IterativeImputer
            return True
        return True

    return False
