# Copyright (C) 2019-2026 Boston Consulting Group

"""
Test that sklearndf follows the ``TYPE_CHECKING`` convention of pytools.

The docs build installs the type-checking hook of pytools for sklearndf, which
executes the ``if TYPE_CHECKING:`` blocks of all sklearndf modules, and rejects
modules that import or use the flag in any other way. Without the hook, these blocks
are not executed, so names that are evaluated at runtime must not be imported there.
"""

import importlib
import inspect
import pkgutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import TypeAliasType

from pytools._type_checking import _TypeCheckingLoader, _TypeCheckingSourceFileLoader

import sklearndf

# the scenario runs in a fresh interpreter, as the hook only affects modules imported
# after it is installed
_FILE_TYPE_CHECKING_SCENARIO = Path(__file__).with_name("_type_checking_scenario.py")


def test_type_checking_hook() -> None:
    """
    Test that all sklearndf modules import with the type-checking hook installed.

    Also tests that the annotations of all sklearndf functions and methods resolve
    with the hook, as the docs build requires.
    """
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-I", _FILE_TYPE_CHECKING_SCENARIO],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_lazy_type_parameters_without_hook() -> None:
    """
    Test that all lazily evaluated type expressions of sklearndf resolve without hook.

    The bounds and constraints of type parameters declared with type parameter lists,
    and the values of type aliases declared with the ``type`` statement, are evaluated
    on first access, e.g. by ``__bound__`` or by the docs build. Names they use must
    therefore be imported at runtime, not only in ``if TYPE_CHECKING:`` blocks.
    """
    modules = [sklearndf] + [
        importlib.import_module(module_info.name)
        for module_info in pkgutil.walk_packages(
            sklearndf.__path__, prefix=f"{sklearndf.__name__}."
        )
    ]
    # this test only works without the hook, which runs in a separate interpreter
    hooked = [module.__name__ for module in modules if _is_loaded_by_hook(module)]
    assert not hooked, (
        "the type-checking hook of pytools is installed in the test process and "
        f"loaded these sklearndf modules: {', '.join(hooked)}"
    )

    owners = _lazy_owners(modules)

    errors: list[str] = []
    n_evaluated = 0
    for owner in owners:
        try:
            if isinstance(owner, TypeAliasType):
                _ = owner.__value__
                n_evaluated += 1
            for parameter in getattr(owner, "__type_params__", ()):
                _ = parameter.__bound__, parameter.__constraints__
                n_evaluated += 1
        except Exception as error:  # noqa: BLE001 (any error is reported)
            errors.append(f"{owner!r}: {error!r}")

    assert not errors, "\n".join(errors)
    assert n_evaluated > 0


def _lazy_owners(modules: list[ModuleType]) -> list[object]:
    # all classes, functions and type aliases defined in sklearndf, and the methods of
    # the classes, i.e., everything that can have type parameters or a lazy value
    owners: dict[int, object] = {}
    for module in modules:
        for value in vars(module).values():
            if not str(getattr(value, "__module__", "")).startswith("sklearndf"):
                continue
            if isinstance(value, type):
                owners[id(value)] = value
                owners.update(
                    (id(function), function)
                    for attribute in vars(value).values()
                    for function in _unwrap(attribute)
                    if inspect.isfunction(function)
                )
            elif inspect.isfunction(value) or isinstance(value, TypeAliasType):
                owners[id(value)] = value
    return list(owners.values())


def _unwrap(attribute: object) -> list[object]:
    # the functions of a class attribute: methods, static and class methods, and the
    # accessors of properties
    if isinstance(attribute, (staticmethod, classmethod)):
        return [attribute.__func__]
    if isinstance(attribute, property):
        return [attribute.fget, attribute.fset, attribute.fdel]
    return [attribute]


def _is_loaded_by_hook(module: ModuleType) -> bool:
    # whether the module was loaded by a loader of pytools' type-checking hook, which
    # replaces the loader of every module of a hooked package
    spec = module.__spec__
    return spec is not None and isinstance(
        spec.loader, (_TypeCheckingSourceFileLoader, _TypeCheckingLoader)
    )
