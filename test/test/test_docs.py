# Copyright (C) 2019-2026 Boston Consulting Group

"""
Test docstrings.
"""

from pytools.api import DocValidator

from test.mirroring import MIRRORING_OBJECTS


def test_doc() -> None:
    """
    Test that the docstrings and type hints of all sklearndf modules are valid.

    Parameter documentation is not validated for the objects that mirror native
    estimators, see :data:`test.mirroring.MIRRORING_OBJECTS`.
    """
    assert DocValidator(
        root_dir="src", exclude_from_parameter_validation=MIRRORING_OBJECTS
    ).validate_doc(), "docstrings and type hints are valid"
