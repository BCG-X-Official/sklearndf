# Copyright (C) 2019-2026 Boston Consulting Group

"""
Check sklearndf with the type-checking hook of pytools, in a fresh interpreter.

Imports all sklearndf modules with the hook installed, and resolves the annotations of
all sklearndf functions and methods. The hook only affects modules imported after it
is installed, so this check runs in a fresh interpreter: ``test_type_checking.py``
runs this file as a script. It installs the hook for pytools and sklearndf, as the
shared Sphinx configuration ``sphinx/base/conf_base.py`` does for the docs build, and
fails with an error that lists every function or method whose annotations cannot be
resolved.

This module must not import pytools or sklearndf, or any module that imports them, at
module level: all such imports are inside :func:`main`, after the hook is installed.
"""

import importlib
import inspect
import pkgutil
from types import FunctionType, ModuleType
from typing import Any, TypeGuard, get_type_hints

__all__ = ["main"]


def main() -> None:
    """
    Install the hook, import all sklearndf modules and resolve all annotations.

    :raises RuntimeError: if the annotations of a function or method cannot be
        resolved
    """
    from pytools._type_checking import install_type_checking_hook  # noqa: PLC0415

    install_type_checking_hook("pytools", "sklearndf")

    # the hook rejects modules that do not follow the TYPE_CHECKING convention with a
    # SyntaxError when they are imported
    import sklearndf  # noqa: PLC0415

    modules = [sklearndf] + [
        importlib.import_module(module_info.name)
        for module_info in pkgutil.walk_packages(
            sklearndf.__path__, prefix=f"{sklearndf.__name__}."
        )
    ]

    # the hook loaded every sklearndf module, i.e. executed its TYPE_CHECKING blocks
    not_hooked = [
        module.__name__ for module in modules if not _is_loaded_by_hook(module)
    ]
    if not_hooked:
        msg = (
            "the type-checking hook of pytools did not load these sklearndf modules, "
            "so their TYPE_CHECKING blocks were not executed: " + ", ".join(not_hooked)
        )
        raise RuntimeError(msg)

    errors = [
        f"{function.__module__}.{function.__qualname__}: {error}"
        for function, defining_class in _iter_functions(modules)
        if (error := _resolve(function, defining_class)) is not None
    ]
    if errors:
        msg = "cannot resolve the annotations of:\n" + "\n".join(errors)
        raise RuntimeError(msg)


def _iter_functions(
    modules: list[ModuleType],
) -> list[tuple[FunctionType, type[Any] | None]]:
    # all functions defined in sklearndf, with the class that defines them, if any
    functions: dict[FunctionType, type[Any] | None] = {}
    for module in modules:
        for value in vars(module).values():
            if _is_sklearndf_function(value):
                functions.setdefault(value, None)
            elif isinstance(value, type) and value.__module__.startswith("sklearndf"):
                for cls in value.__mro__:
                    for attribute in vars(cls).values():
                        for function in _unwrap(attribute):
                            if _is_sklearndf_function(function):
                                functions.setdefault(function, cls)
    return list(functions.items())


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
    from pytools._type_checking import (  # noqa: PLC0415
        _TypeCheckingLoader,
        _TypeCheckingSourceFileLoader,
    )

    spec = module.__spec__
    return spec is not None and isinstance(
        spec.loader, (_TypeCheckingSourceFileLoader, _TypeCheckingLoader)
    )


def _is_sklearndf_function(value: object) -> TypeGuard[FunctionType]:
    return inspect.isfunction(value) and value.__module__.startswith("sklearndf")


def _resolve(function: FunctionType, defining_class: type[Any] | None) -> str | None:
    # resolve the annotations of the given function in the same namespace as pytools'
    # ResolveTypeVariables in the docs build: the type parameters of the class and of
    # the function are neither global names nor class attributes, so get_type_hints
    # needs them in the local namespace; names defined in the class body shadow the
    # type parameters of the class
    localns: dict[str, Any] = {}
    if defining_class is not None:
        localns.update(
            {p.__name__: p for p in getattr(defining_class, "__type_params__", ())}
        )
        localns.update(vars(defining_class))
    localns.update({p.__name__: p for p in function.__type_params__})
    try:
        get_type_hints(function, localns=localns)
    except Exception as error:  # noqa: BLE001 (any error is reported)
        wrapped = getattr(function, "__wrapped__", None)
        if wrapped is not None:
            return f"{error!r} (annotations copied from {wrapped.__module__})"
        return repr(error)
    return None


if __name__ == "__main__":
    main()
