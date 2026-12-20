#!/usr/bin/env python3
# Copyright (C) 2019-2026 Boston Consulting Group

"""
Make sphinx documentation using the pytools make utility
"""

import os
from urllib import request

BRANCH = "3.1.x"


if __name__ == "__main__":
    # noinspection PyUnusedLocal
    def run_make(branch: str, working_directory: str) -> None:
        """Stub, overwritten by bootstrap.py"""

    # run the common make file available in the pytools repo
    with request.urlopen(
        f"https://raw.githubusercontent.com/BCG-X-Official/pytools/{BRANCH}"
        f"/sphinx/base/bootstrap.py"
    ) as response:
        exec(response.read().decode("utf-8"), globals())

    run_make(branch=BRANCH, working_directory=os.path.dirname(__file__))
