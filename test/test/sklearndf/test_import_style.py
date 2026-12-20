# Copyright (C) 2019-2026 Boston Consulting Group

"""
Tests for the import style of the *sklearndf* source code.
"""

import ast
from pathlib import Path

import sklearndf


def _find_violations(module_file: Path) -> list[str]:
    # find the import statements in the given file that violate the import style
    is_init = module_file.name == "__init__.py"
    violations: list[str] = []

    for node in ast.walk(ast.parse(module_file.read_text())):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue

        location = f"{module_file}:{node.lineno}"
        is_star = isinstance(node, ast.ImportFrom) and node.names[0].name == "*"

        if is_init:
            # __init__.py only star-imports from private modules in the same folder
            if not (
                isinstance(node, ast.ImportFrom)
                and is_star
                and node.level == 1
                and (node.module or "").startswith("_")
            ):
                violations.append(
                    f"{location}: __init__.py may only star-import from private "
                    f"modules in the same folder"
                )
        elif is_star:
            violations.append(
                f"{location}: star imports are only allowed in __init__.py"
            )
        elif (
            isinstance(node, ast.ImportFrom)
            and node.level > 0
            # relative imports are only allowed for modules in the same folder
            and node.level != 1
        ):
            violations.append(
                f"{location}: use an absolute import instead of a relative import of "
                f"a parent package"
            )

    return violations


def test_import_style() -> None:
    """
    Test that imports follow the import style of the package.

    - private modules and packages are implemented in private (underscore-prefixed)
      modules, which star-import from private modules in the same folder in the
      ``__init__.py`` files to export their public symbols
    - ``__init__.py`` files contain no other imports, and star imports are not used
      in any other files
    - relative imports are only used for modules in the same folder; imports of
      parent packages and other packages are absolute
    """
    package_dir = Path(sklearndf.__file__).parent

    violations = [
        violation
        for module_file in sorted(package_dir.rglob("*.py"))
        for violation in _find_violations(module_file)
    ]

    assert not violations, "\n".join(violations)
