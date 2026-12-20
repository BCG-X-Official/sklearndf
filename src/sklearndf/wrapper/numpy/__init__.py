# Copyright (C) 2019-2026 Boston Consulting Group

"""
Adapter classes that wrap DF estimators and accept numpy arrays.

The adapters accept numpy arrays for all DF estimator methods that would usually only
accept pandas data frames or series.

For use in meta-estimators that internally pass on numpy arrays to sub-estimators.
"""

from ._numpy import *
