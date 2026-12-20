# Copyright (C) 2019-2026 Boston Consulting Group

"""
Data frame support and feature traceability for `scikit-learn`.

`sklearndf` augments more than 160 `scikit-learn` estimators for
native support of data frames, while leaving the original API intact.
"""

from ._sklearn_version import *
from ._sklearndf import *

__version__ = "2.5rc0"
