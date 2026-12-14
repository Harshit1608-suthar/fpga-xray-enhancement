"""GUI logic that can be tested without Streamlit."""

import os
import tempfile

import numpy as np

from xray import config as cfg
from xray import gui_support as gs
from xray import pipeline as pl


def test_fmt():
    assert gs.fmt(None) == gs.DASH and gs.fmt(float("nan")) == gs.DASH
    assert gs.fmt(float("inf")) == "∞" and gs.fmt(1.5, "{:.2f}") == "1.50"


def test_param_notes():
    assert "match config.py" in gs.param_notes(pl.Params())[0]
    notes = " ".join(gs.param_notes(pl.Params(clahe_clip=2.5, unsharp_k=6)))
    assert "differ" in notes and "not a power of two" in notes and "160" in notes


def test_zoom_and_heatmap():
    img = np.random.default_rng(0).integers(0, 256, (512, 512), dtype=np.uint8)
    z = gs.zoom(img, (10, 20, 16, 16), 4)
    assert z.shape == (64, 64) and set(np.unique(z)) <= set(np.unique(img[20:36, 10:26]))
    h = gs.diff_heatmap(img, img)
    assert h.shape == (512, 512, 3) and len(np.unique(h.reshape(-1, 3), axis=0)) == 1
    assert gs.png_bytes(img)[:4] == b"\x89PNG"


def test_fpga_template_and_status():
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "f.json")
        assert gs.ensure_fpga_template(p) and not gs.ensure_fpga_template(p)
        st = gs.fpga_status(gs.load_json(p))
        assert st["present"] and st["ms_per_frame"] is None
        assert all(v is None for v in st["resources"].values())
    t = gs.fpga_template()
    t["timing"].update(clock_mhz=100, latency_cycles=500000)
    st = gs.fpga_status(t)
    assert abs(st["ms_per_frame"] - 5.0) < 1e-12 and "estimate" in st["ms_source"]
    t["timing"].update(ms_per_frame=7.5, measured_how="100 frames on board")
    st = gs.fpga_status(t)
    assert st["ms_per_frame"] == 7.5 and st["ms_source"] == "100 frames on board"
    assert gs.fpga_status(None)["present"] is False


def test_baseline_status_and_speedup():
    assert gs.baseline_status(None)["ms_per_frame"] is None
    data = {"timing": {"cv": {"end_to_end": {"median_ms": 1.2, "fps": 833.3}}}}
    assert gs.baseline_status(data)["ms_per_frame"] == 1.2
    assert gs.speedup(1.2, None) is None and abs(gs.speedup(2.0, 4.0) - 0.5) < 1e-12


def test_load_json_tolerates_bad_files():
    assert gs.load_json("/no/such/file.json") is None
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "bad.json")
        with open(p, "w") as f:
            f.write("{ not json")
        assert gs.load_json(p) is None


def test_stage_table_strings():
    rows = [{"stage": "x", "psnr": None, "ssim": 0.5, "cnr": 1.0, "bg_std": None,
             "global_std": 3.0, "entropy": 7.0}]
    t = gs.stage_table(rows)[0]
    assert t["PSNR (dB)"] == gs.DASH and t["SSIM"] == "0.5000"
    assert cfg.BOARD_TOTALS["BRAM_18K"] == 280
