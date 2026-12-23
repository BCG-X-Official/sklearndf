*sklearndf* is an open source library designed to address a common need with
`scikit-learn <https://github.com/scikit-learn/scikit-learn>`__: the outputs of
transformers are numpy arrays, even when the input is a
data frame. However, to inspect a model it is essential to keep track of the
feature names.

To this end, *sklearndf* enhances scikit-learn's estimators as follows:

- **Preserve data frame structure**:
  Return data frames as results of transformations, preserving feature names as the
  column index.
- **Feature name tracing**:
  Add additional estimator properties to enable tracing a feature name back to its
  original input feature; this is especially useful for transformers that create new
  features (e.g., one-hot encode), and for pipelines that include such transformers.
- **Easy use**:
  Simply append DF at the end of your usual scikit-learn class names to get enhanced
  data frame support!

.. Begin-Badges

|pypi| |ci_build| |python_versions| |code_style| |uv| |made_with_sphinx_doc| |License_badge|

.. End-Badges

Installation
------------

*sklearndf* requires Python 3.12 or later. Install it with
`uv <https://docs.astral.sh/uv/>`__ (``uv add sklearndf``) or pip
(``pip install sklearndf``). Starting with version 2.5, *sklearndf* is published on
PyPI only, no longer on Anaconda.

Documentation
-------------

For a quickstart guide, tutorials and the API reference, see the
`sklearndf documentation <https://bcg-x-official.github.io/sklearndf/>`__. Changes
and additions to new versions are summarized in the
`release notes <https://bcg-x-official.github.io/sklearndf/_generated/release_notes.html>`__.

License
-------

*sklearndf* is licensed under Apache 2.0 as described in the
`LICENSE <https://github.com/BCG-X-Official/sklearndf/blob/2.5.x/LICENSE>`_ file.

.. Begin-Badges

.. |pypi| image:: https://badge.fury.io/py/sklearndf.svg
    :target: https://pypi.org/project/sklearndf/

.. |ci_build| image:: https://github.com/BCG-X-Official/sklearndf/actions/workflows/ci.yml/badge.svg?branch=2.5.x
    :target: https://github.com/BCG-X-Official/sklearndf/actions/workflows/ci.yml?query=branch%3A2.5.x

.. |python_versions| image:: https://img.shields.io/badge/python-3.12|3.13|3.14-blue.svg
    :target: https://www.python.org/downloads/

.. |code_style| image:: https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json
    :target: https://github.com/astral-sh/ruff

.. |uv| image:: https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json
    :target: https://github.com/astral-sh/uv

.. |made_with_sphinx_doc| image:: https://img.shields.io/badge/Made%20with-Sphinx-1f425f.svg
    :target: https://bcg-x-official.github.io/sklearndf/index.html

.. |license_badge| image:: https://img.shields.io/badge/License-Apache%202.0-olivegreen.svg
    :target: https://opensource.org/licenses/Apache-2.0

.. End-Badges
