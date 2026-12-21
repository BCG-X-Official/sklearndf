# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

*sklearndf* (PyPI dist name `sklearndf`) wraps scikit-learn estimators so they accept and return `pandas` DataFrames/Series, preserving feature names and exposing feature-name tracing (`feature_names_in_`, `feature_names_out_`, `feature_names_original_`). Every scikit-learn class `Foo` gets a DF counterpart `FooDF` (e.g. `RandomForestRegressorDF`). It supports Python >=3.12 and scikit-learn 1.3 to 1.7. Source is in `src/sklearndf/`, tests in `test/test/` (`test/test/sklearndf/` for the library, including the generic tests `test_all.py` (the `__all__` validation), `test_import_style.py`, `test_type_checking.py` (the `TYPE_CHECKING` convention) and `test_version_gating.py`, plus `test_version.py` and `test_docs.py` (pytools' `DocValidator`) in `test/test/`), and build helper scripts in `scripts/`.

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

Lint / format / type check. **Run these through pre-commit**, which uses the pinned hook versions from `.pre-commit-config.yaml` (the same hooks as pytools) and its own isolated environments; a ruff/mypy from elsewhere may differ from the pinned versions:

```sh
pre-commit run --all-files            # all hooks: ruff-check, ruff-format, file checks, mypy
pre-commit run mypy --all-files       # a single hook by id (ruff-check, ruff-format, mypy, ...)
pre-commit run --files path/a.py ...  # all hooks, only for the given files
```

The hooks wrap these tools; invoke them directly only if pre-commit is unavailable (config is in `pyproject.toml`):

```sh
ruff check src test sphinx scripts       # lint (select = ALL, minus rules that conflict with other rules)
ruff format src test sphinx scripts      # formatter, line length 88
mypy --config-file pyproject.toml src/ test/ sphinx/ scripts/   # strict mode
```

Ruff enables all rules (`select = ["ALL"]`); the few ignored ones are listed with a reason in `[tool.ruff.lint]`. Notebooks (`*.ipynb`) are excluded from ruff: they are tutorials committed with outputs.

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

**Annotations in the docs.** Annotation-only imports (ruff `TC001`-`TC003`) are declared in `if TYPE_CHECKING:` blocks, so annotations only resolve at runtime if those blocks were executed when the module was imported. The docs build (`sphinx/base/conf_base.py`, downloaded from pytools) installs pytools' import hook `pytools._type_checking.install_type_checking_hook("pytools", "sklearndf")` before the first import of sklearndf; it compiles the modules of these packages with the test of every `if TYPE_CHECKING:` statement replaced by `True` (it never sets `typing.TYPE_CHECKING`, and leaves other packages alone). **Rule for every sklearndf module:** import the flag only as `from typing import TYPE_CHECKING` (no alias, not from `typing_extensions`, never `typing.TYPE_CHECKING`) and use it only as `if TYPE_CHECKING:` (bare name, at any level, no `elif`, no `not`, no other expression); an `else:` branch is allowed (e.g. a runtime fallback for an optional package) and does not run under the hook, as for a type checker; the hook rejects any other use with a `SyntaxError` listing all violations when the module is imported. Under the hook, the `if TYPE_CHECKING:` blocks run with every supported scikit-learn version, so an import there of a name that only newer versions have must be gated by a nested version check. `sklearn.utils.Tags` (scikit-learn 1.6) is the exception that is imported at runtime (`if __sklearn_version__ >= __sklearn_1_6__:`, `# noqa: TC002`) in `wrapper/_wrapper.py` and `pipeline/wrapper/_wrapper.py`: every DF estimator inherits `__sklearn_tags__`, so `typing.get_type_hints` must resolve its annotation without the hook (e.g. for beartype, typeguard or pydantic). `test/test/sklearndf/test_type_checking.py` runs `_type_checking_scenario.py` in a fresh interpreter, which installs the hook, imports every sklearndf module and resolves the annotations of all sklearndf functions and methods with `typing.get_type_hints` (with the type parameters of the class and the function in the local namespace, as pytools' `ResolveTypeVariables` does in the docs build); CI runs it with the lowest and the highest dependencies. Names used in the bounds and constraints of type parameters and in the values of `type` aliases are evaluated lazily at runtime (e.g. by `__bound__` and by the docs build), without the hook, so they must be imported at runtime, never only under `if TYPE_CHECKING:` (ruff treats them as runtime uses); `test_lazy_type_parameters_without_hook` in the same file evaluates all of them without the hook.

**Type aliases.** A type alias is declared with the `type` statement, e.g. `type BaseLearner = RegressorMixin | ClassifierMixin | EstimatorWrapperDF[RegressorMixin] | ...`. Its value is evaluated lazily, so forward references and recursive aliases need no quotes and no `Union[...]`. Such an alias (a `typing.TypeAliasType`) belongs to its defining module, can be specialised if it has type parameters, is not expanded by `get_type_hints`, and is documented and linked by the pytools Sphinx extensions, which find it by its `__module__` and `__name__`. A public name declared with `type` counts as a definition that must be listed in `__all__`, so a module-internal alias needs a leading underscore. Public signatures (of public classes, methods, functions and attributes) must not use private type aliases: a `type` alias is not expanded, so the nitpicky docs build cannot resolve the reference to an undocumented private alias; make such an alias public and list it in `__all__` (e.g. `BaseLearner` in `sklearndf.wrapper`). Type aliases must be declared with the `type` statement: pytools' `is_type_alias_type` recognises only `typing.TypeAliasType`, not `X: TypeAlias = ...` or third-party implementations.

**Generics.** Generic classes and functions use type parameter lists (PEP 695): `class RegressorWrapperDF[T_NativeRegressor: RegressorMixin](RegressorDF, SupervisedLearnerWrapperDF[T_NativeRegressor], metaclass=ABCMeta)`, `def _make_forwarder[T_Callable: Callable[..., Any]](...)`, constraints as `[T_Imputer: (SimpleImputer, IterativeImputer)]`, and `-> Self` for methods returning their instance. There are no module-level `TypeVar`s in `src` or `test`; a type parameter shared by several classes is repeated in each class's list (with the same name and bound), and a type variable used only by one method becomes a type parameter of that method. Type checkers infer the variance of type parameters. Ruff (`UP040`, `UP046`, `UP047`) enforces this. A class's type parameters are neither globals nor class attributes, so `get_type_hints` cannot resolve them in the string annotations of its methods (modules with `from __future__ import annotations`); pytools' `ResolveTypeVariables` adds the `__type_params__` of the class and of the function to the local namespace for the docs build.

**The generic metaclass.** `EstimatorWrapperDFMeta[T_NativeEstimator: BaseEstimator](ABCMeta)` is generic itself, so its own `__dict__` holds a `__type_params__` tuple, which hides the `__type_params__` descriptor of `type` for every class it creates: without a fix, a class with no type parameters of its own (e.g. `RidgeDF`) would report those of its nearest generic base. `EstimatorWrapperDFMeta.__new__` therefore puts `__type_params__ = ()` into the namespace of every class that does not declare type parameters. `test/test/sklearndf/test_wrapper_meta.py` covers this, class creation with `native=`, the adopted signatures and the mirrored attributes.

### Wrapper mechanism (`src/sklearndf/wrapper/_wrapper.py`)
The core of the library. DF classes are **stubs that subclass a generic wrapper and name the native class via a class keyword**:

```python
class TargetEncoderDF(
    ColumnPreservingTransformerWrapperDF[TargetEncoder], native=TargetEncoder
):
    """
    DataFrame wrapper of :class:`~sklearn.preprocessing.TargetEncoder`.
    """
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

### CI and releasing

CI/CD runs on **GitHub Actions** (it replaced Azure Pipelines for the 2.5 line; `2.4.x` and older still build on Azure from their own `azure-pipelines.yml`). `.github/workflows/ci.yml` is only a caller of pytools' reusable workflow `BCG-X-Official/pytools/.github/workflows/facet-ci.yml@3.1.x`, which holds all jobs: **changes to the jobs are made in pytools**, and reach sklearndf immediately, since the workflow is referenced by branch, not by SHA. Its specification, including the inputs and the requirements for a calling repository, is the "GitHub Actions CI/CD" section of pytools' `sphinx/source/contribution_guide.rst`; sklearndf's own `sphinx/source/contribution_guide.rst` describes the caller, the repository settings and the release process; keep it in sync with this file. `ci.yml` runs on pushes to `2.5.x`, on PRs targeting it, on pushes of release tags (`2.[5-9]*`, `[3-9]*`), nightly and manually (the last two only from the default branch, which must be `2.5.x`). Jobs (from `facet-ci.yml`): `pre-commit`, `test` (matrix: Python 3.12 with the lowest dependencies, 3.13 and 3.14 with the highest; `uv run --group test pytest`, `uv build`, `scripts/check_version.py --dist dist`, smoke import of the wheel; for tags also `--tag`), `docs` (build merged with the `github-pages` history), `release-check` (version checks and `uv publish --dry-run`), the aggregate `ci-passed`, and, for release tags only, `publish` and `deploy-docs`. `ci.yml` grants `contents: write`, which `facet-ci.yml` passes on only to the last two. The branch ruleset requires the single check `ci / ci-passed`. `.github/dependabot.yml` (read from the default branch only) updates GitHub Actions pinned to SHAs or versions; there are none in `ci.yml` today, and the actions of `facet-ci.yml` are pinned and updated in pytools. The tag trigger in `ci.yml` (`2.[5-9]*`, `[3-9]*`) must match the admin-only tag ruleset. The PyPI token is the secret `PYPI_API_TOKEN` (scoped to the PyPI project `sklearndf`) of the `pypi` environment only, never a repository secret, and `ci.yml` passes no secrets. `deploy-docs` merges the docs with `github-pages` at deploy time. For a release tag, docs are only deployed after `publish`; they are never deployed for an unpublished release. The one exception is a manual run of the baseline branch with the `redeploy-docs` option (`gh workflow run ci.yml --repo BCG-X-Official/sklearndf --ref 2.5.x -f redeploy-docs=true`): the `redeploy-check` job re-deploys the docs of the current release after fixes outside the package (`sphinx/source`, release notes, notebooks, the `docs` dependency group, or the shared `sphinx/base` in pytools), and refuses if the version has no release tag or GitHub release, or if `src/` or the `[project]`, `[build-system]` or `[tool.uv]` tables of `pyproject.toml` changed since the tag. Docstring fixes change the package and wait for the next release.

**Releases are made by tags.** A release tag is named exactly like the version, with no prefix (e.g. `2.5.0`, `2.5rc0`) and is created on a commit of `2.5.x`. Pushing the tag triggers the workflow; the `publish` job (in the GitHub environment `pypi`, which holds the secret `PYPI_API_TOKEN`, should require a reviewer's approval, and whose deployment branch and tag policy allows only release tags: tag patterns `2.[5-9]*.[0-9]*`, `2.[5-9]*rc[0-9]*`, `[3-9].[0-9]*.[0-9]*`, `[3-9].[0-9]*rc[0-9]*` and no branches, as in pytools) uploads the wheel and sdist, which `test` built from the tagged commit, to PyPI via `uv publish`, and creates the GitHub release with the artifacts; `deploy-docs` then pushes the docs to `github-pages`. `release-check` refuses tags whose commit is not an ancestor of `2.5.x`. Nothing is published by branch or PR builds. **Only repository admins can create release tags:** the GitHub tag ruleset `release tags 2.5+ [admins only]` (repo settings > Rules) restricts creating, moving and deleting tags `2.5*` to `2.9*` and `3*` to `9*` to the Admin role. It deliberately does not cover older tags, because the `2.4.x` Azure pipeline still creates its tags itself.

Release process (full description in `sphinx/source/contribution_guide.rst`). **Order across the Facet projects:** pytools before sklearndf before facet; release a downstream project only once the upstream release is on PyPI, and raise its lower bound (e.g. `gamma-pytools >=3.1rc0`) in the downstream release PR.

1. Open a PR into `2.5.x` that bumps `__version__` in `src/sklearndf/__init__.py` and `version` in `pyproject.toml` (the tests and the workflow check that they agree) and completes `RELEASE_NOTES.rst`. Wait for the workflow to pass. Optionally test-upload the built package to TestPyPI first, since PyPI versions are immutable. Squash-merge the PR.
2. An admin creates the tag on the merge commit on `2.5.x` and pushes it: `git tag <version> <commit> && git push origin <version>`. **Push only the tag; do not create a GitHub release in the web UI**, because the workflow creates the release, with generated release notes. Publishing is irreversible; always confirm before tagging.
3. Watch the workflow run of the tag, and approve the `publish` job if the `pypi` environment requires a reviewer. If the run fails before the PyPI upload, an admin can delete the tag, fix the problem in a PR and tag again; if it fails after the upload, re-run the failed jobs: `publish` skips the files already on PyPI and only attaches the artifacts to an existing GitHub release. A version whose PyPI upload is broken is burnt (PyPI versions are immutable); the fix then needs a new version.

`2.5.x` carries the released version until the next release PR changes it.

On `2.4.x` and older branches, releases are made with their own Azure pipeline and its `dev/<version>` -> `release/<version>` procedure (see the contribution guide of those branches).

`2.5.x` is a protected branch: merging requires an approval (or admin override).

**Merging PRs.** PRs into the baseline branch are **squash-merged**, so the PR title and description become the commit message: write the description as a self-contained summary of the change, not as a guide to the individual commits. Merged PR branches are deleted automatically.

Branch rules (GitHub rulesets, repo settings > Rules) for the `*.*.x` baseline branches (and the legacy `develop`). The rules for everyone are split in two rulesets that differ only in the required status check:

- `>= 2.5.x [all]` (all `*.*.x` except `2.0.x` to `2.4.x` and `1.*.x`, i.e. `2.5.x` and later) and `< 2.5.x [all]` (`develop`, `1.*.x`, `2.0.x` to `2.4.x`) apply to everyone, admins included, with no bypass: changes only via PR, **squash-merge only**, required check `ci / ci-passed` (GitHub Actions) or `BCG-Gamma.sklearndf` (Azure) respectively, **all review threads resolved** (this includes Copilot's comments; resolve or fix each one before merging, admins cannot skip this), no deletion, plus CodeQL, secret scanning and Copilot review. `ci / ci-passed` is only added to `>= 2.5.x [all]` once it is green on `2.5.x`, bound to the GitHub Actions app (`integration_id` 15368, as in pytools' ruleset), so that no other app can satisfy it. Nobody pushes directly to `2.4.x`.
- `*.*.x [admin exceptions]` adds only 1 approving review, no force-push and linear history. The repository Admin role is exempt from this ruleset (bypass mode "exempt"), so repo admins can merge without approval; the `[all]` rulesets still apply to admins, so merges remain PR-only and squash-only.
- `< 2.5.x [all]` exists only so that the older branches can keep building on Azure; remove it once they get no more builds.
- `release/*` branches have separate rulesets (no force-push for anyone, no approvals required, merge commits allowed). Only the `2.4.x` line and older still use release branches; remove these rulesets with `< 2.5.x [all]`.
- `github-pages` forbids only deletion and force-pushes, so that `deploy-docs` can push.
- `release tags 2.5+ [admins only]` is a tag ruleset: only the Admin role may create, move or delete tags `2.5*` to `2.9*` and `3*` to `9*` (see above).

**Catching up from a previous minor or major version.** Fixes land on the older baseline branch first (e.g. `2.4.x`) and must then be carried forward into the newer one (e.g. `2.5.x`). Do this with a real **merge commit**, not a squash or cherry-picks: a squash merge records no link to the older branch, so the same commits show up as missing again at the next catch-up and the conflict resolutions are repeated. Squash-only rules make this a repo-admin task, because a merge commit is blocked by the rulesets above. Procedure (as for pytools `3.0.x` -> `3.1.x`):

1. Create a branch from the newer baseline, merge the older one into it, resolve conflicts, run the tests, push, and open a PR into the newer baseline: `git fetch origin`, `git switch -c merge/2.4.x-into-2.5.x origin/2.5.x`, `git merge origin/2.4.x`. Files deleted on `2.5.x` (`azure-pipelines.yml`, `tox.ini`, `environment.yml`, `make.py`, `condabuild/`, `dev-setup.sh`) stay deleted when resolving modify/delete conflicts; also check the merge for Azure or conda files newly added on `2.4.x`, which come in without a conflict. Wait until all required checks pass.
2. Back up the two rulesets that apply to the newer baseline, `>= 2.5.x [all]` and `*.*.x [admin exceptions]` (`gh api repos/BCG-X-Official/sklearndf/rulesets/<id>`; ids from `gh api repos/BCG-X-Official/sklearndf/rulesets`), so that they can be restored exactly.
3. Temporarily relax **both** rulesets: add `merge` to `allowed_merge_methods` of the `pull_request` rule in `>= 2.5.x [all]` and in `*.*.x [admin exceptions]`, and remove the `required_linear_history` rule from `*.*.x [admin exceptions]`. This combination is the one that worked in pytools; with the allowed methods relaxed but linear history still required, GitHub rejects the merge with "Merge commits are not allowed on this repository". No bypass actor is needed.
4. Merge as a repo admin with a merge commit: `gh pr merge <PR> --repo BCG-X-Official/sklearndf --merge --admin`.
5. **Restore both rulesets immediately** from the backup (`gh api -X PUT repos/BCG-X-Official/sklearndf/rulesets/<id> --input <file>`, with only `name`, `target`, `enforcement`, `conditions`, `rules` and `bypass_actors` in the file) and check with `gh api repos/BCG-X-Official/sklearndf/rules/branches/<branch>` that the rules are back to squash-only with linear history. While the rules are relaxed, nobody should merge anything else into a `*.*.x` branch.
6. Check that the older branch is now an ancestor of the newer one. Fetch first, because `origin/*` are local remote-tracking refs and the server-side PR merge does not refresh them: `git fetch origin`, then `git merge-base --is-ancestor origin/2.4.x origin/2.5.x`. The PR branch is deleted automatically.

Take the route above only for catch-up merges. Ordinary PRs into any baseline branch stay squash-merged.

## Conventions
(Full details in `sphinx/source/contribution_guide.rst`.)

- Python 3.12 is the minimum: use modern idioms (`X | Y` unions, built-in generics, type parameter lists, `type` statements); ruff's `UP` rules enforce them. A union with a quoted forward reference outside a `type` statement (`X | "ForwardRef"`) is evaluated at import time and only works on Python 3.14; declare such a type as a `type` alias, whose value is evaluated lazily and needs no quotes.
- ruff formatting and import sorting, 88-column lines; type-checked with mypy (strict).
- Every source file starts with the copyright line `# Copyright (C) 2019-2026 Boston Consulting Group` (ruff `CPY001`).
- Every `# noqa` names the rules and gives a reason, either in parentheses after the codes or in a comment line above: `# noqa: SLF001 (scikit-learn private, no public alternative)`. Blanket `# noqa` and `# type: ignore` without codes are not allowed (`PGH003`). Per-file ignores are limited to the few in `pyproject.toml` (star imports in `__init__.py`, asserts and magic values in tests, prints in `sphinx`).
- Imports are at the top of the module. An import deferred into a function carries a comment explaining why, typically a circular import, and `# noqa: PLC0415`.
- Exceptions: no `assert` in the package (tests only); build the message in a variable first (`msg = f"..."`, `raise ValueError(msg)`); raise `TypeError` for arguments of the wrong type; boolean flags of new functions are keyword-only (`FBT001`/`FBT002`), except where a signature mirrors scikit-learn (`get_params(self, deep=True)`); annotate overriding methods with `@typing.override`; prefer `object` to `Any` for arguments that are only passed on.
- Commit messages complete the sentence "This commit will …": imperative mood, e.g. `add method foo to class Bar`, not `added …`. The history also uses prefixes such as `FIX:`, `RF:`, `BUILD:`, `API:`, `DOC:`, `TEST:`.
- Docstrings: mandatory for all public modules, classes, functions, properties and attributes; reStructuredText; no parameter types in docstrings (use type hints).
  - Functions/methods: imperative (`"""Fit the model."""`).
  - Modules/classes/attributes/properties: start with a descriptive phrase, as in a dictionary entry; properties are documented like attributes, not `:return:`.
  - Multi-line docstrings put a line break after the opening and before the closing `"""`, and start with a one-line summary followed by a blank line (ruff's `D` rules, pep257 style).
  - Sentences are capitalised and end with punctuation.
  - Constructor docstrings contain only the `:param:` fields and carry `# noqa: D205` on the closing quotes, since they have no summary line.
  - A method documented by its superclass (see `@inheritdoc` in pytools) has the docstring `"""See superclass."""` (pytools `DocValidator` convention).
- DF stub docstrings are replaced at runtime by the metaclass, which derives the class docstring from the native class. In the source, every stub has the same docstring, ``DataFrame wrapper of :class:`~<public path of the native class>`.``, on its own line between the quotes.
- Release notes go in `RELEASE_NOTES.rst`, with one entry per user-visible change.
- Docs: `README.rst` is reused as the Sphinx quickstart; the Titanic example in it must be kept in sync with `sphinx/auxiliary/Titanic_getting_started_example.ipynb` by hand. The tutorial notebook `sphinx/source/tutorial/sklearndf_tutorial.ipynb` is committed with outputs.
- Issues are managed on GitHub (`BCG-X-Official/sklearndf`): create and refer to issues there, e.g. with `gh issue create --repo BCG-X-Official/sklearndf --body-file ...`. Use `--body-file` and avoid writing `#<number>` for anything that is not a real issue or PR of the repository, since GitHub turns it into a link.
