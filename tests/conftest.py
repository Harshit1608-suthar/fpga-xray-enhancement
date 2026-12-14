"""Lets `python -m pytest` find the project packages; turns our Skip into a pytest skip."""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    import pytest

    import test_hls

    test_hls.Skip = pytest.skip.Exception
except ImportError:  # pytest not installed; run_tests.py does not need this file
    pass
