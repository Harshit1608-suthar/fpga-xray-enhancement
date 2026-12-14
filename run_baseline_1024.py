"""
run_baseline_1024.py -- run_baseline.py at the native 1024 x 1024 resolution.

    python run_baseline_1024.py --image data/raw/nih_01.png

Same options as run_baseline.py. Writes results/baseline_1024/ and
results/golden_1024/, so the 512 results used by the report and the GUI are
never touched. (It only sets XRAY_IMG_SIZE=1024 for this one run; on Windows
that saves you from having to set and unset an environment variable.)
"""

import os
import runpy
import sys

os.environ["XRAY_IMG_SIZE"] = "1024"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv[0] = os.path.join(HERE, "run_baseline.py")
runpy.run_path(sys.argv[0], run_name="__main__")
