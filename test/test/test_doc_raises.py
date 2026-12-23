# Copyright (C) 2019-2026 Boston Consulting Group

"""
Test that public functions and methods document the exceptions they raise.

Every exception raised explicitly by a public function or method must be documented
with a ``:raises <exception>:`` field in its docstring. The test inspects the
``raise`` statements in the body of each function; exceptions raised by called
functions are not considered. :class:`AssertionError` (internal
consistency checks) and :class:`NotImplementedError` (abstract methods) need not be
documented.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import re
from pathlib import Path
from typing import TYPE_CHECKING

import sklearndf

if TYPE_CHECKING:
    from collections.abc import Iterator

# exceptions that need not be documented
_UNDOCUMENTED_EXCEPTIONS = {"AssertionError", "NotImplementedError"}

# special methods that are checked in addition to the public methods
_CHECKED_SPECIAL_METHODS = {"__init__", "__call__", "__getitem__", "__setitem__"}

_RE_RAISES = re.compile(r":raises?\s+~?(?:[\w.]+\.)?(\w+)\s*:")

_FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


def test_doc_raises() -> None:
    """
    Test that public functions and methods document their exceptions.

    Every exception raised explicitly by a public function or method must have a
    ``:raises:`` field in the docstring.
    """
    undocumented = [
        f"{qualified_name}: {exception} (line {line})"
        for qualified_name, exception, line in _iter_undocumented_raises()
    ]
    assert not undocumented, (
        f"{len(undocumented)} exceptions raised but not documented with :raises:\n"
        + "\n".join(undocumented)
    )


def _iter_undocumented_raises() -> Iterator[tuple[str, str, int]]:
    root = Path(sklearndf.__file__).parent

    for path in sorted(root.rglob("_*.py")):
        if path.name == "__init__.py":
            continue
        module_name = ".".join(
            ("sklearndf", *path.relative_to(root).with_suffix("").parts)
        )
        module = importlib.import_module(module_name)
        public_names = set(getattr(module, "__all__", ()))
        tree = ast.parse(path.read_text(encoding="utf-8"))

        for node in tree.body:
            if isinstance(node, _FunctionNode) and node.name in public_names:
                yield from _check(
                    function=node,
                    qualified_name=f"{module_name}.{node.name}",
                    docstrings=[
                        ast.get_docstring(node),
                        inspect.getdoc(getattr(module, node.name)),
                    ],
                )
            elif isinstance(node, ast.ClassDef) and node.name in public_names:
                cls = getattr(module, node.name)
                for member in node.body:
                    if not isinstance(member, _FunctionNode) or not (
                        not member.name.startswith("_")
                        or member.name in _CHECKED_SPECIAL_METHODS
                    ):
                        continue
                    docstrings = [
                        ast.get_docstring(member),
                        _runtime_docstring(cls, member.name),
                    ]
                    if member.name == "__init__":
                        # exceptions of __init__ may be documented for the class
                        docstrings.append(cls.__doc__)
                    yield from _check(
                        function=member,
                        qualified_name=f"{module_name}.{node.name}.{member.name}",
                        docstrings=docstrings,
                    )


def _runtime_docstring(cls: type, name: str) -> str | None:
    # get the docstring of the member after processing by decorators such as
    # @inheritdoc or @subsdoc
    member = inspect.getattr_static(cls, name, None)
    if isinstance(member, property):
        return member.__doc__
    if isinstance(member, staticmethod | classmethod):
        return member.__func__.__doc__
    return getattr(member, "__doc__", None)


def _check(
    *, function: _FunctionNode, qualified_name: str, docstrings: list[str | None]
) -> Iterator[tuple[str, str, int]]:
    documented = {
        exception
        for docstring in docstrings
        if docstring
        for exception in _RE_RAISES.findall(docstring)
    }
    reported: set[str] = set()
    for exception, line in _iter_raised_exceptions(function):
        if (
            exception not in documented
            and exception not in _UNDOCUMENTED_EXCEPTIONS
            and exception not in reported
        ):
            reported.add(exception)
            yield qualified_name, exception, line


def _iter_raised_exceptions(function: _FunctionNode) -> Iterator[tuple[str, int]]:
    # iterate the names of exceptions raised in the function body, excluding
    # nested functions and classes, and excluding re-raises of caught exceptions
    nodes: list[ast.AST] = list(function.body)
    while nodes:
        node = nodes.pop()
        if isinstance(node, _FunctionNode | ast.ClassDef | ast.Lambda):
            continue
        if isinstance(node, ast.Raise) and node.exc is not None:
            exception = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            if isinstance(exception, ast.Attribute):
                name = exception.attr
            elif isinstance(exception, ast.Name):
                name = exception.id
            else:
                continue
            if name[:1].isupper():
                # names in lower case are variables holding an exception instance
                yield name, node.lineno
        nodes.extend(ast.iter_child_nodes(node))
