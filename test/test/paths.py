# Copyright (C) 2019-2026 Boston Consulting Group

"""
Relative paths of the data and configuration files used in tests.
"""

import logging
import os

log = logging.getLogger(__name__)

# directory paths
DIR_DATA = "data"
DIR_CONFIG = "config"

# file paths
TEST_CONFIG_YML = os.path.join(DIR_CONFIG, "test_config.yml")
