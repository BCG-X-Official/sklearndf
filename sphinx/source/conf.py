# Copyright (C) 2019-2026 Boston Consulting Group

"""
Configuration file for the Sphinx documentation builder.

Receives the majority of the configuration from pytools conf_base.py
"""

import sys
from pathlib import Path

_dir_base = Path(__file__).parent.parent / "base"
sys.path.insert(0, str(_dir_base))

# conf_base can only be imported after the base folder was added to the path
from conf_base import set_config  # noqa: E402

# ----- set custom configuration -----

set_config(
    globals(),
    project="sklearndf",
    html_logo=str(Path("_images", "gamma_sklearndf_logo.png")),
    intersphinx_mapping={
        "lightgbm": ("https://lightgbm.readthedocs.io/en/latest/", None),
        "pytools": ("https://bcg-x-official.github.io/pytools/", None),
        "sklearn": ("https://scikit-learn.org/stable", None),
        "xgboost": ("https://xgboost.readthedocs.io/en/latest/", None),
    },
)
