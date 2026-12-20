#!/usr/bin/env python3
"""Convenience launcher for ROUTEKEY."""

from __future__ import annotations

import os
import sys

if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from routekey.cli import main

if __name__ == "__main__":
    main()
