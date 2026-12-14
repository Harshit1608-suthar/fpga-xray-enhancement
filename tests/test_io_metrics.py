"""Loading, noise, PGM round trip and the metric definitions."""

import os
import tempfile

import cv2
import numpy as np

from xray import config as cfg
from xray import metrics as m
from xray.io_utils import (add_gaussian_noise, clamp_roi, decode_gray, load_gray,
                           load_pgm, save_pgm)
from xray.phantom import make_phantom

CLEAN = make_phantom()


def test_noise_sigma_is_delivered_and_reproducible():
    mid = np.full((512, 512), 128, np.uint8)
    for sigma in (8, 12):
        d = add_gaussian_noise(mid, sigma, 0).astype(float) - 128
        assert abs(d.std() - sigma) < 0.05
    assert np.array_equal(add_gaussian_noise(CLEAN, 8, 3), add_gaussian_noise(CLEAN, 8, 3))
    assert not np.array_equal(add_gaussian_noise(CLEAN, 8, 3), add_gaussian_noise(CLEAN, 8, 4))
    assert np.array_equal(add_gaussian_noise(CLEAN, 0), CLEAN)


def test_loader_handles_colour_16bit_and_resizes():
    with tempfile.TemporaryDirectory() as tmp:
        p16 = os.path.join(tmp, "a.png")
        cv2.imwrite(p16, (np.arange(600 * 600).reshape(600, 600) % 4096).astype(np.uint16))
        a = load_gray(p16)
        assert a.dtype == np.uint8 and a.shape == (512, 512) and a.max() > 200
        pc = os.path.join(tmp, "b.png")
        cv2.imwrite(pc, np.dstack([CLEAN] * 3))
        assert np.array_equal(load_gray(pc), CLEAN)
        with open(pc, "rb") as f:
            assert np.array_equal(decode_gray(f.read()), CLEAN)
        try:
            load_gray(os.path.join(tmp, "missing.png"))
            raise AssertionError("missing file did not raise")
        except FileNotFoundError:
            pass


def test_pgm_round_trip():
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "x.pgm")
        save_pgm(p, CLEAN)
        assert np.array_equal(load_pgm(p), CLEAN)
        assert np.array_equal(load_gray(p), CLEAN)        # OpenCV reads it too


def test_psnr():
    assert m.psnr(CLEAN, CLEAN) == float("inf")
    a = np.full((512, 512), 100, np.uint8)
    assert abs(m.psnr(a, a + 10) - 10 * np.log10(255 ** 2 / 100)) < 1e-9


def test_cnr_definition():
    img = np.zeros((512, 512), np.uint8)
    img[0:50, 0:50] = 100
    img[0:50, 100:150] = 90
    img[0:50:2, 100:150] = 94          # background varies
    s, b = (0, 0, 50, 50), (100, 0, 50, 50)
    bv = img[0:50, 100:150].astype(float)
    expected = abs(100 - bv.mean()) / np.sqrt(0.5 * (0 + bv.var()))
    assert abs(m.cnr(img, s, b) - expected) < 1e-9
    assert m.cnr(np.full((512, 512), 5, np.uint8), s, b) == 0.0


def test_entropy_and_std():
    assert m.entropy(np.zeros((512, 512), np.uint8)) == 0.0
    two = np.zeros((512, 512), np.uint8)
    two[:256] = 255
    assert abs(m.entropy(two) - 1.0) < 1e-12 and abs(m.global_std(two) - 127.5) < 1e-9


def test_clamp_roi():
    assert clamp_roi((-10, 600, 50, 50)) == (0, 462, 50, 50)


def test_stage_metrics_without_reference_gives_none():
    stages = {k: CLEAN for k in ("input", "denoised", "contrast", "output")}
    rows = m.stage_metrics(stages, None, (0, 0, 16, 16), (20, 20, 16, 16))
    assert all(r["psnr"] is None and r["ssim"] is None and r["cnr"] is not None for r in rows)


def test_timing_returns_result_and_median():
    res, t = m.time_function(lambda x: x + 1, 1, warmup=1, repeats=3)
    assert res == 2 and t["repeats"] == 3 and t["median_ms"] >= 0


def test_agreement():
    a = CLEAN.copy()
    b = a.copy()
    b[0, 0] ^= 1
    assert m.agreement(a, a)["bit_exact"]
    ag = m.agreement(a, b)
    assert ag["max_abs_diff"] == 1 and not ag["bit_exact"]
