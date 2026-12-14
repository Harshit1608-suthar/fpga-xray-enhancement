"""
The Python <-> C++ contract.

1. hls_v1_512/xray_config.h must equal what export_hls_header.py generates now
   (catches editing config.py without regenerating the header).
2. If g++ is available, compile the HLS testbench and run it against golden
   files freshly generated from the phantom. Skipped (not failed) without g++.
"""

import re
import os
import shutil
import subprocess
import tempfile

import export_hls_header as exp
from xray import pipeline as pl
from xray.io_utils import add_gaussian_noise, save_pgm
from xray.phantom import make_phantom

HLS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hls_v1_512")


class Skip(Exception):
    """Raised to mark a test as skipped (understood by run_tests.py)."""


def test_header_is_current():
    with open(os.path.join(HLS, "xray_config.h"), encoding="utf-8") as f:
        assert f.read() == exp.header_text(), \
            "hls_v1_512/xray_config.h is stale: run `python export_hls_header.py`"


def test_cpp_testbench_bit_exact():
    gxx = shutil.which("g++")
    if gxx is None:
        raise Skip("g++ not found")
    with tempfile.TemporaryDirectory() as tmp:
        st = pl.run_pipeline(add_gaussian_noise(make_phantom(), 8, 42), "hw")
        for key, name in (("input", "input"), ("denoised", "gold_stage1_gaussian"),
                          ("contrast", "gold_stage2_clahe"), ("output", "gold_stage3_unsharp")):
            save_pgm(os.path.join(tmp, f"{name}.pgm"), st[key])
        exe = os.path.join(tmp, "tb.exe")
        subprocess.run([gxx, "-O2", "-std=c++11", "-Wno-unknown-pragmas", "-Wno-unused-label",
                        "-o", exe, os.path.join(HLS, "tb_xray_enhance.cpp"),
                        os.path.join(HLS, "xray_enhance.cpp")], check=True, cwd=HLS)
        run = subprocess.run([exe, tmp], capture_output=True, text=True)
        assert run.returncode == 0 and re.search(r"ALL \d+ CHECKS PASSED", run.stdout), run.stdout[-1500:]
