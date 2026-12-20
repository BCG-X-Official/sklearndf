# Copyright (C) 2019-2026 Boston Consulting Group

"""
Test that the package version is declared consistently.
"""

import importlib.util
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import ModuleType

import pytest

import sklearndf

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_version.py"


@pytest.fixture(scope="module")
def check_version() -> ModuleType:
    """
    Load the ``scripts/check_version.py`` module, which is not part of a package.
    """
    spec = importlib.util.spec_from_file_location("check_version", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_version_consistent(check_version: ModuleType) -> None:
    """
    Test that ``__version__`` equals the version in ``pyproject.toml``.
    """
    assert check_version.source_version() == sklearndf.__version__
    assert check_version.project_version() == sklearndf.__version__


def test_init_file(check_version: ModuleType) -> None:
    """
    Test that the script finds the package from ``pyproject.toml``.
    """
    assert check_version.init_file() == Path(sklearndf.__file__).resolve()


@pytest.mark.parametrize(
    ("project_name", "module_name"),
    [
        ("sklearndf", "sklearndf"),
        ("SklearnDF", "sklearndf"),
        ("sklearn-df", "sklearn_df"),
        ("Sklearn.DF", "sklearn_df"),
        ("sklearn_-.df", "sklearn_df"),
    ],
)
def test_default_module_name(
    check_version: ModuleType, project_name: str, module_name: str
) -> None:
    """
    Test that the default module name is derived like ``uv_build`` does.
    """
    assert check_version.default_module_name(project_name) == module_name


def test_installed_version() -> None:
    """
    Test that the installed metadata equals ``__version__``, if installed.

    The metadata is written when the package is installed, so it is stale if the
    version was changed without re-installing; run ``uv sync`` in this case.
    """
    try:
        installed = version("sklearndf")
    except PackageNotFoundError:
        pytest.skip("sklearndf is not installed")
    assert installed == sklearndf.__version__


def test_tag_version(check_version: ModuleType) -> None:
    """
    Test extracting the version from tag names.
    """
    assert check_version.tag_version("2.5.0") == "2.5.0"
    assert check_version.tag_version("refs/tags/2.5rc0") == "2.5rc0"
    for tag in ("v2.5.0", "2.5.x", "release/2.5.0", "refs/heads/2.5.0", ""):
        with pytest.raises(ValueError, match="not a release tag"):
            check_version.tag_version(tag)
