# Copyright (C) 2019-2026 Boston Consulting Group

"""
Relative paths of the data and configuration files used in tests.
"""

import logging
from pathlib import Path

log = logging.getLogger(__name__)

# directory paths
DIR_DATA = "data"
DIR_CONFIG = "config"

# file paths
TEST_CONFIG_YML = str(Path(DIR_CONFIG, "test_config.yml"))
