# Copyright (C) 2019-2026 Boston Consulting Group

"""
Tests of the sklearndf classes that depend on the scikit-learn version.

Test that the DF classes depending on the scikit-learn version are exported exactly
if the installed scikit-learn version provides their native classes, and that every
sklearndf module can be imported with every supported scikit-learn version.
"""

import ast
import importlib
import pkgutil
from pathlib import Path
from types import ModuleType

import pytest
from packaging.version import Version

import sklearndf
import sklearndf.classification
from sklearndf import __sklearn_1_5__, __sklearn_1_6__, __sklearn_version__

# the DF classes exported only from a given scikit-learn version onwards, per public
# module
VERSION_GATED_CLASSES: dict[ModuleType, dict[str, Version]] = {
    sklearndf.classification: {
        "FixedThresholdClassifierDF": __sklearn_1_5__,
        "TunedThresholdClassifierCVDF": __sklearn_1_5__,
        "SelfTrainingClassifierDF": __sklearn_1_6__,
    },
}


@pytest.mark.parametrize(
    argnames=("module", "name", "min_version"),
    argvalues=[
        (module, name, min_version)
        for module, classes in VERSION_GATED_CLASSES.items()
        for name, min_version in classes.items()
    ],
    ids=lambda arg: getattr(arg, "__name__", str(arg)),
)
def test_version_gated_class(
    module: ModuleType, name: str, min_version: Version
) -> None:
    """
    Test that version-gated DF classes are exported only if scikit-learn has them.

    A class must be exported by its public module if and only if the installed
    scikit-learn version supports it.
    """
    supported = __sklearn_version__ >= min_version
    assert (name in _get_private_exports(module)) == supported
    assert hasattr(module, name) == supported


def test_import_all_modules() -> None:
    """
    Test that all sklearndf modules, including private ones, can be imported.

    The modules are imported with the installed scikit-learn version.
    """
    for module_info in pkgutil.walk_packages(sklearndf.__path__, "sklearndf."):
        importlib.import_module(module_info.name)


def test_public_modules_export_private_modules() -> None:
    """
    Test that each package exports the ``__all__`` names of its private modules.

    The exported names must refer to the same objects as in the private modules.
    """
    packages = [sklearndf] + [
        importlib.import_module(module_info.name)
        for module_info in pkgutil.walk_packages(sklearndf.__path__, "sklearndf.")
        if module_info.ispkg
    ]
    for package in packages:
        for name, obj in _get_private_exports(package).items():
            assert getattr(package, name) is obj, f"{package.__name__}.{name}"


def _get_private_exports(package: ModuleType) -> dict[str, object]:
    # get the names listed in the __all__ declarations of the private modules that the
    # given package star-imports in its __init__.py file, and the objects they refer to
    assert package.__file__ is not None
    star_imported_modules = [
        importlib.import_module(f"{package.__name__}.{node.module}")
        for node in ast.walk(ast.parse(Path(package.__file__).read_text()))
        if isinstance(node, ast.ImportFrom)
        and node.level == 1
        and node.module is not None
        and node.names[0].name == "*"
    ]
    return {
        name: getattr(private_module, name)
        for private_module in star_imported_modules
        for name in private_module.__all__
    }
