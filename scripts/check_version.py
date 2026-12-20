#!/usr/bin/env python3
# Copyright (C) 2019-2026 Boston Consulting Group

"""
Check that the package version is consistent.

The version is declared in two places, ``__version__`` in the ``__init__.py`` of the
package and ``version`` in ``pyproject.toml``. The build backend only knows the
latter, and the former is what Sphinx and users see at runtime.

The package is the one that ``pyproject.toml`` names in
``[tool.uv.build-backend] module-name`` (in ``module-root``, by default ``src``), so
that this script works unchanged in all projects that use the same layout.

This script verifies that both declarations agree and, optionally, that they also
match the versions in

- the metadata of the built distributions (``--dist``), and
- the name of the release tag (``--tag``), which is the version itself.

It exits with a non-zero status and an error message if any check fails. With
``--print``, it prints only the version if all checks pass, for use in scripts.
"""

import argparse
import ast
import re
import sys
import tarfile
import tomllib
import zipfile
from email.parser import Parser
from pathlib import Path
from typing import Any, cast

from packaging.version import InvalidVersion, Version

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT_FILE = ROOT / "pyproject.toml"


def _pyproject() -> dict[str, Any]:
    with PYPROJECT_FILE.open("rb") as f:
        return tomllib.load(f)


def default_module_name(project_name: str) -> str:
    """
    Get the module name that ``uv_build`` derives from a project name by default.

    :param project_name: the project name, as given in ``pyproject.toml``
    :return: the lower-case project name, with every run of ``-``, ``_`` and ``.``
        replaced by ``_``
    """
    return re.sub(r"[-_.]+", "_", project_name).lower()


def init_file() -> Path:
    """
    Get the path of the ``__init__.py`` file of the package.

    :return: the path, as named by ``[tool.uv.build-backend]`` in ``pyproject.toml``
    """
    pyproject = _pyproject()
    backend = pyproject.get("tool", {}).get("uv", {}).get("build-backend", {})
    # uv_build's defaults: the normalized project name, in the src folder
    module_name = backend.get(
        "module-name", default_module_name(pyproject["project"]["name"])
    )
    module_root = str(backend.get("module-root", "src"))
    return ROOT / module_root / Path(*str(module_name).split(".")) / "__init__.py"


def source_version() -> str:
    """
    Get the ``__version__`` string literal in the ``__init__.py`` of the package.

    The module is parsed, not imported, so this works without installing the package.

    :return: the declared version
    :raises ValueError: if there is not exactly one plain string declaration
    """
    path = init_file()
    versions: list[str] = []
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign | ast.AnnAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(t, ast.Name) and t.id == "__version__" for t in targets):
                value = node.value
                if not (
                    isinstance(value, ast.Constant) and isinstance(value.value, str)
                ):
                    msg = f"__version__ in {path} must be a plain string literal"
                    raise ValueError(msg)
                versions.append(value.value)
    if len(versions) != 1:
        msg = f"expected exactly one __version__ declaration in {path}"
        raise ValueError(msg)
    return versions[0]


def project_version() -> str:
    """
    Get the ``version`` declared in the ``[project]`` table of ``pyproject.toml``.

    :return: the declared version
    """
    return cast("str", _pyproject()["project"]["version"])


def distribution_versions(dist_dir: Path) -> dict[str, str]:
    """
    Get the versions declared in the metadata of the wheels and sdists in a directory.

    :param dist_dir: the directory containing the built distributions
    :return: the metadata versions, keyed by file name
    :raises ValueError: if the directory does not contain any distributions, or if
        the metadata of an sdist cannot be read
    """

    def _version(metadata: bytes) -> str:
        return str(Parser().parsestr(metadata.decode())["Version"])

    versions: dict[str, str] = {}
    for wheel in dist_dir.glob("*.whl"):
        with zipfile.ZipFile(wheel) as z:
            name = next(n for n in z.namelist() if n.endswith(".dist-info/METADATA"))
            versions[wheel.name] = _version(z.read(name))
    for sdist in dist_dir.glob("*.tar.gz"):
        with tarfile.open(sdist) as t:
            name = next(
                n for n in t.getnames() if n.count("/") == 1 and n.endswith("/PKG-INFO")
            )
            member = t.extractfile(name)
            if member is None:
                msg = f"cannot read {name} in {sdist}"
                raise ValueError(msg)
            versions[sdist.name] = _version(member.read())
    if not versions:
        msg = f"no wheel or sdist found in {dist_dir}"
        raise ValueError(msg)
    return versions


def tag_version(tag: str) -> str:
    """
    Get the version from the name of a release tag.

    A release tag is named after the version it releases, e.g., ``3.1.0``.

    :param tag: the tag name, optionally in the full form ``refs/tags/<name>``
    :return: the version in the tag name
    :raises ValueError: if the tag is not a valid version
    """
    version = tag.removeprefix("refs/tags/")
    try:
        # packaging accepts a leading "v", but our tags are the bare version
        if not version[:1].isdigit():
            raise InvalidVersion  # noqa: TRY301
        Version(version)
    except InvalidVersion:
        msg = f"{tag!r} is not a release tag: it must be named after the version"
        raise ValueError(msg) from None
    return version


def _same(a: str, b: str) -> bool:
    """
    Check if two version strings denote the same version after normalization.

    For example, ``3.1rc0`` and ``3.1.0rc0`` are the same version. Strings that are
    not valid versions are compared as they are.
    """
    try:
        return Version(a) == Version(b)
    except InvalidVersion:
        return a == b


def main() -> int:
    """
    Run the checks selected on the command line.

    :return: the exit status
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dist", type=Path, help="also check the built distributions in this directory"
    )
    parser.add_argument("--tag", help="also check this release tag name")
    parser.add_argument(
        "--print", action="store_true", help="print the version and exit if all agree"
    )
    args = parser.parse_args()

    try:
        expected = source_version()
        found = {"pyproject.toml": project_version()}
        if args.dist:
            found.update(distribution_versions(args.dist))
        if args.tag:
            found[f"tag {args.tag}"] = tag_version(args.tag)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)  # noqa: T201
        return 1

    mismatches = {k: v for k, v in found.items() if not _same(v, expected)}
    if mismatches:
        init_path = init_file().relative_to(ROOT)
        print(  # noqa: T201
            f"ERROR: __version__ in {init_path} is {expected!r}, but "
            + ", ".join(f"{k} is {v!r}" for k, v in mismatches.items()),
            file=sys.stderr,
        )
        return 1
    print(expected if args.print else f"OK: all versions are {expected}")  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.exit(main())
