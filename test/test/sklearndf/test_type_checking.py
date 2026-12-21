# Copyright (C) 2019-2026 Boston Consulting Group

"""
Test that sklearndf follows the ``TYPE_CHECKING`` convention of pytools.

The docs build installs the type-checking hook of pytools for sklearndf, which
executes the ``if TYPE_CHECKING:`` blocks of all sklearndf modules, and rejects
modules that import or use the flag in any other way.
"""

import subprocess
import sys
from pathlib import Path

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
