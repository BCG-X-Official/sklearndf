# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

*sklearndf* (PyPI dist name `sklearndf`) wraps scikit-learn estimators so they accept and return `pandas` DataFrames/Series, preserving feature names and exposing feature-name tracing (`feature_names_in_`, `feature_names_out_`, `feature_names_original_`). Every scikit-learn class `Foo` gets a DF counterpart `FooDF` (e.g. `RandomForestRegressorDF`). It supports Python >=3.12 and scikit-learn 1.3 to 1.7. Source is in `src/sklearndf/`, tests in `test/test/` (`test/test/sklearndf/` for the library, including the generic tests `test_all.py` (the `__all__` validation), `test_import_style.py` and `test_version_gating.py`, plus `test_version.py` and `test_docs.py` (pytools' `DocValidator`) in `test/test/`), and build helper scripts in `scripts/`.

Dependency chain of the Facet projects: `gamma-pytools` <- `sklearndf` <- `gamma-facet`. sklearndf requires pytools 3.1 (`gamma-pytools >=3.1rc0,<4` while 3.1 is in release candidates), which provides `inheritdoc`, `subsdoc`, the expression `repr`, `fitted_only`, `validate__all__declarations` and the shared Sphinx build.

## Commands

The project is managed with [uv](https://docs.astral.sh/uv/) (install it once, e.g. `brew install uv`); there is no conda environment, flit or tox. `uv` creates `.venv`, installs `sklearndf` in editable mode plus the `dev` dependency group (the `test` group, i.e. pytest, pytest-cov, Sphinx, lightgbm, xgboost and boruta, plus pre-commit), and re-syncs automatically on `uv run`:

```sh
uv sync                  # create/update .venv with the dev group
uv run pre-commit install
uv sync --group docs     # additionally the docs build dependencies (or --group notebooks)
```

Tests (pytest config is in `pyproject.toml`; `testpaths = test/test/`):

```sh
uv run pytest                                                           # all tests
uv run pytest test/test/sklearndf/test_regression.py                    # one file
uv run pytest test/test/sklearndf/test_regression.py::test_name -s      # one test
uv run --python 3.12 --resolution lowest-direct --isolated pytest       # oldest supported dependencies
```

On macOS, the lightgbm wheels need `libomp.dylib`: `brew install libomp`, or point `DYLD_FALLBACK_LIBRARY_PATH` to the copy in the scikit-learn wheel (`.venv/lib/python3.*/site-packages/sklearn/.dylibs`).

Lint / format / type check (isort, black, flake8, pyupgrade, mypy) through pre-commit, which uses the pinned hook versions from `.pre-commit-config.yaml`; flake8 is configured in `.flake8`, the others in `pyproject.toml`:

```sh
pre-commit run --all-files            # all hooks
pre-commit run mypy --all-files       # a single hook by id
```

Build and version check (`uv_build` backend):

```sh
uv build                                                        # wheel + sdist into dist/
uv run --no-project --with packaging python scripts/check_version.py --dist dist
```

Docs: `uv run --group docs python sphinx/make.py html`. `sphinx/base/` (the shared Sphinx configuration, `conf_base.py` and `make_base.py`) is downloaded from pytools at build time, from the branch named by `BRANCH` in `sphinx/make.py` (`3.1.x`), and is gitignored: never edit it here, fix it in pytools. The shared build runs `sphinx-build -W --keep-going` with `nitpicky = True`, so every Sphinx warning fails the build. nbsphinx needs `pandoc` on `PATH` (e.g. `brew install pandoc`), which the `docs` group cannot provide.

**Developing against an unreleased pytools.** Until a pytools release is on PyPI, build a wheel from a pytools checkout (`uv build` there) and set `UV_FIND_LINKS=<pytools>/dist` for the uv commands, and `PIP_FIND_LINKS=<pytools>/dist` for pre-commit (the mypy hook installs `gamma-pytools` with pip). Alternatively, add `[tool.uv.sources] gamma-pytools = { path = "../pytools", editable = true }` locally. Never commit a path source or find-links: CI has no `../pytools`.

## Architecture

### Public/private module pattern and `__all__`

Each subpackage (`classification`, `regression`, `wrapper`, ...) implements everything in private underscore-prefixed modules (e.g. `_classification.py`, `_wrapper.py`). Each private module declares `__all__ = [...]` near the top, listing every public class and function it defines, and the package's `__init__.py` does `from ._x import *`. Helpers that are needed in the module but not exported get a leading underscore. `sklearndf/_util.py` holds auxiliary functions used across the package; it declares an `__all__` but is not star-imported, so they are not part of the public API.

Nothing is checked at import time (pytools 3.1 removed `AllTracker`). `test/test/sklearndf/test_all.py` runs pytools' `validate__all__declarations(sklearndf, ...)`, which reports, for every module at once, public definitions missing from `__all__`, names listed but not defined or listed twice, global constants (anything other than a class, function or `type` alias, including class instances), plain type expressions, definitions imported from other modules, and type aliases exported under a name other than their own. Exceptions are granted by fully qualified name through the `allow_global_constants` / `allow_imported_definitions` keywords in the test call, never in the module; the validator fails on exceptions that are no longer needed. The only exception today: the scikit-learn version constants `__sklearn_version__`, `__sklearn_1_4__` ... `__sklearn_1_8__` in `sklearndf._sklearn_version`, which are exported on purpose.

**Import style.** `__init__.py` files contain only star imports from private modules in the same folder (`from ._x import *`), and star imports are used nowhere else. Other files may use relative imports for modules in the same folder (`from ._x import y`, `from .wrapper import y`); imports of parent packages and of other packages are absolute (`from sklearndf.wrapper import ClassifierWrapperDF`). `test/test/sklearndf/test_import_style.py` enforces this.

### Wrapper mechanism (`src/sklearndf/wrapper/_wrapper.py`)
The core of the library. DF classes are **stubs that subclass a generic wrapper and name the native class via a class keyword**:

```python
class TargetEncoderDF(
    ColumnPreservingTransformerWrapperDF[TargetEncoder], native=TargetEncoder
):
    """Stub for DF wrapper of class ``TargetEncoder``"""
```

`EstimatorWrapperDFMeta` (metaclass) uses `native=` to generate `__init__`, mirror the native class's public attributes/methods/docstrings onto the wrapper, and create the delegate instance at construction. Wrapper hierarchy: `EstimatorWrapperDF` → `TransformerWrapperDF`, `LearnerWrapperDF` → `SupervisedLearnerWrapperDF` → `RegressorWrapperDF` / `ClassifierWrapperDF`, plus `ClusterWrapperDF` and `MetaEstimatorWrapperDF` (for estimators that wrap other estimators, e.g. pipelines/ensembles). A meta-estimator wrapper requires exactly one delegate attribute (`estimator`, `base_estimator` or `estimators`) on the native class; it keeps DF delegates (returned by the properties of the same name), passes the native counterparts to the native meta-estimator, and accepts lists that mix DF and native estimators. Abstract interfaces (`EstimatorDF`, `TransformerDF`, `RegressorDF`, …) live in `src/sklearndf/_sklearndf.py`.

Transformers need a strategy for output column names, supplied by mixin wrappers in `transformation/wrapper/_wrapper.py` (e.g. `ColumnPreservingTransformerWrapperDF`, `NComponentsDimensionalityReductionWrapperDF`, `ColumnSubsetTransformerWrapperDF`). Picking the right one for a new transformer is the main per-class decision. Special wrappers: `wrapper/numpy` (estimators needing ndarray input), `wrapper/stacking`, `wrapper/_missing.py`, and per-domain `*/wrapper` packages.

**Optional third-party estimators.** The `extra/` subpackages hold wrappers for lightgbm, xgboost, boruta and arfs, which are not run dependencies. If the native estimator cannot be imported, the module uses a mock-up created by `_make_missing_estimator` in `wrapper/_missing.py` (a subclass of `MissingEstimator` that raises a `RuntimeError` on instantiation, naming the `ImportError`; a package can be installed but still fail to import). Pass `module=__name__`: the mock-up gets the module and name under which the `extra` module binds it, like a class statement there, so that it can be pickled. The mock-ups are not exported, and `test/test/sklearndf/test_all.py` hides them from the `__all__` validation, so that it does not depend on which optional packages are installed.

### Per-version module layout
Each domain package (`classification`, `regression`, `clustering`, `transformation`) is split into a base module plus modules named after the **scikit-learn version that introduced the classes** (`_transformation_v1_3.py`, `_regression_v0_23.py`, …). **Every module must import with every supported scikit-learn version**, because the `__all__` validation, the import style test and the docs build import all of them: a module for a version newer than the minimum (today `_classification_v1_5.py` and `_classification_v1_6.py`) imports its native classes, defines its DF classes and assigns `__all__` only under `if __sklearn_version__ >= __sklearn_X_Y__:`, with `__all__: list[str] = []` before. The `__init__.py` files star-import all modules unconditionally. `test/test/sklearndf/test_version_gating.py` lists the version-gated classes and checks that they are exported exactly for the supported scikit-learn versions, and that all modules import.

Version-dependent behaviour elsewhere is gated through `src/sklearndf/_sklearn_version.py` (`__sklearn_1_6__`, etc.). The supported scikit-learn range is declared in `pyproject.toml` (`>=1.3.1,<1.8`); when adding support for a new scikit-learn version, add its constant to `_sklearn_version.py` (and the allowance in `test_all.py`), raise the upper bound, and add the new classes in a new `_vX_Y` module following the pattern above.

### Tests
`test/test/sklearndf/test_sklearn_coverage.py` introspects installed scikit-learn and fails if any estimator lacks a `*DF` counterpart (exclusion lists at top of that file for deliberately unsupported classes; `UNSUPPORTED_SKLEARN_PACKAGES` in `conftest.py`). New scikit-learn releases typically surface as failures here, which is the cue to add stubs in the matching `_vX_Y.py` module. Optional-dependency tests (lightgbm, xgboost, boruta, arfs) are skipped when the package is not installed. arfs is not in the `test` group: arfs 3 and later require Python <3.13 and scikit-learn >=1.6.1, so they would raise the lowest tested scikit-learn version, and arfs 2.4 imports `pkg_resources`, which recent setuptools no longer ship. The arfs wrappers split into `ARFSWrapperDF` (plain selector, e.g. `GrootCVDF`) and `ARFSMetaEstimatorWrapperDF` (selectors with a delegate `estimator`, e.g. `LeshyDF`, `BoostAGrootaDF`).

### Dependencies and build

Package metadata, runtime dependency ranges (`dependencies`) and the dependency groups (`[dependency-groups]`: `test`, `docs`, `notebooks`, and `dev` = `test` + pre-commit) are in the `[project]` table of `pyproject.toml` (PEP 621); the build backend is `uv_build` (module `sklearndf` in `src/`). The lower bound of every runtime dependency must be the oldest release that supports Python 3.12 and works with the others (numpy 1.26, pandas 2.1.1, scipy 1.11.2, scikit-learn 1.3.1, packaging 23.2), because CI installs exactly those lower bounds (`--resolution lowest-direct`); the newest releases the bounds allow are tested with `--resolution highest`. uv resolves all dependency groups together, so a group must not raise the lower bound of a runtime dependency (e.g. `packaging` in the `docs` group), or the lowest-direct tests no longer test it. `uv.lock` is deliberately not committed (gitignored), so that CI always tests the newest allowed dependencies.

**Version.** The version is declared twice: `version` in `pyproject.toml` (the only one `uv_build` reads) and the string literal `__version__` in `src/sklearndf/__init__.py`. They must be equal and `__version__` must stay a plain string literal. `scripts/check_version.py` compares both, optionally also with the metadata of the built wheel and sdist (`--dist`) and with a release tag name (`--tag`); `test/test/test_version.py` runs the same check in the unit tests. `scripts/check_version.py` is an identical copy of pytools' script, which takes the package from `[tool.uv.build-backend] module-name`; change it in pytools first. Bump both versions together.

**No conda, tox or `make.py`.** sklearndf is no longer released as a conda package. `condabuild/`, `tox.ini`, `environment.yml`, `dev-setup.sh` and `make.py` (with its `FACET_V_*` environment variables) are gone; everything is configured in `pyproject.toml` and run through uv.

### CI and releasing (in transition)

`azure-pipelines.yml` is still in the repository but no longer works on this branch, since it calls `make.py` and `../pytools/make.py`, which are gone; it is replaced by GitHub Actions, calling pytools' reusable workflow `facet-ci.yml`, in the next migration step. Until then, check changes locally with `uv run pytest` (newest and lowest dependencies), `pre-commit run --all-files` and `uv build` + `scripts/check_version.py`. Do not release from this branch before the new CI and release process are in place. The maintenance line `2.4.x` keeps its own Azure pipeline.

## Conventions
(Full details in `sphinx/source/contribution_guide.rst`, which still describes the former conda/tox/`make.py`/flit setup; later PRs of the migration, BCG-X-Official/sklearndf#278, update it.)

- Python 3.12 is the minimum: use modern idioms (`X | Y` unions, built-in generics); the `pyupgrade --py312-plus` pre-commit hook enforces them. Exception: `X | "ForwardRef"` (a union with a quoted forward reference) is evaluated at import time and only works on Python 3.14, so type aliases with quoted forward references use `Union[...]`.
- Black formatting, isort `profile=black`, 88-column lines; type-checked with mypy (strict).
- Commit messages complete the sentence "This commit will …": imperative mood, e.g. `add method foo to class Bar`, not `added …`. The history also uses prefixes such as `FIX:`, `RF:`, `BUILD:`, `API:`, `DOC:`, `TEST:`.
- Docstrings: mandatory for all public modules, classes, functions, properties and attributes; reStructuredText; no parameter types in docstrings (use type hints).
  - Functions/methods: imperative (`"""Fit the model."""`).
  - Modules/classes/attributes/properties: start with a descriptive phrase, as in a dictionary entry; properties are documented like attributes, not `:return:`.
  - Multi-line docstrings put a line break after the opening and before the closing `"""`.
  - Sentences are capitalised and end with punctuation.
- DF stub docstrings are auto-derived from the native class; keep stubs to a one-line docstring.
- Release notes go in `RELEASE_NOTES.rst`, with one entry per user-visible change.
- Docs: `README.rst` is reused as the Sphinx quickstart; the Titanic example in it must be kept in sync with `sphinx/auxiliary/Titanic_getting_started_example.ipynb` by hand. The tutorial notebook `sphinx/source/tutorial/sklearndf_tutorial.ipynb` is committed with outputs.
- Issues are managed on GitHub (`BCG-X-Official/sklearndf`): create and refer to issues there, e.g. with `gh issue create --repo BCG-X-Official/sklearndf --body-file ...`. Use `--body-file` and avoid writing `#<number>` for anything that is not a real issue or PR of the repository, since GitHub turns it into a link.
