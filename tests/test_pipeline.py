"""Properties of the pipeline that the hardware port depends on."""

import ast
import inspect
import textwrap

import cv2
import numpy as np

from xray import config as cfg
from xray import pipeline as pl
from xray.io_utils import add_gaussian_noise
from xray.phantom import make_phantom

CLEAN = make_phantom()
DEG = add_gaussian_noise(CLEAN, 8, 42)
HW = pl.run_pipeline(DEG, "hw")


def test_config_is_hardware_friendly():
    assert sum(map(sum, cfg.GAUSS_KERNEL)) == cfg.GAUSS_SUM == 1 << cfg.GAUSS_SHIFT
    assert cfg.MAX_VAL * cfg.GAUSS_SUM <= 0xFFFF                   # 16-bit accumulator
    assert cfg.CLAHE_TILE_SIZE & (cfg.CLAHE_TILE_SIZE - 1) == 0      # tile index is a shift
    assert cfg.CLAHE_CLIP_HEIGHT * cfg.CLAHE_CLIP_DEN * cfg.CLAHE_BINS == \
        cfg.CLAHE_CLIP_NUM * cfg.CLAHE_TILE_PIXELS                   # integer clip height
    assert cfg.UNSHARP_K & (cfg.UNSHARP_K - 1) == 0                  # no multiplier
    assert pl.clip_height(cfg.CLAHE_CLIP) == cfg.CLAHE_CLIP_HEIGHT == 128


def test_unsharp_k8_needs_no_multiplier():
    d = np.arange(-100000, 100001)
    assert np.array_equal((8 * d + 8) >> 4, (d + 1) >> 1)


def test_shapes_and_dtypes():
    for key in ("denoised", "contrast", "output"):
        assert HW[key].dtype == np.uint8 and HW[key].shape == (cfg.IMG_SIZE, cfg.IMG_SIZE)


def test_bad_input_is_rejected_loudly():
    for bad in (np.zeros((100, 100), np.uint8), DEG.astype(np.float32)):
        try:
            pl.gaussian_hw(bad)
        except ValueError:
            continue
        raise AssertionError("non-512 / non-uint8 input was accepted")


def test_stage1_bit_exact_with_opencv():
    assert np.array_equal(pl.gaussian_cv(DEG), HW["denoised"])


def test_stages_2_3_within_one_level_of_opencv_isolated():
    for a, b in ((pl.clahe_cv(HW["denoised"]), HW["contrast"]),
                 (pl.unsharp_cv(HW["contrast"]), HW["output"])):
        assert int(np.abs(a.astype(int) - b.astype(int)).max()) <= 1


def test_run_pipeline_equals_manual_chain():
    manual = pl.unsharp_hw(pl.clahe_hw(pl.gaussian_hw(DEG)))
    assert np.array_equal(HW["output"], manual)


def test_parameters_do_not_leak_between_calls():
    """The weeks 1-3 GUI rebound module globals; arguments must not."""
    other = pl.run_pipeline(DEG, "hw", pl.Params(clahe_clip=3.0, unsharp_k=2))
    assert not np.array_equal(other["output"], HW["output"])
    assert np.array_equal(pl.run_pipeline(DEG, "hw")["output"], HW["output"])


def test_cdf_ends_at_tile_pixels_and_lut_is_monotone():
    ts = cfg.CLAHE_TILE_SIZE
    for img in (HW["denoised"], np.full((512, 512), 77, np.uint8),
                np.random.default_rng(1).integers(0, 256, (512, 512), dtype=np.uint8)):
        for ty in range(cfg.CLAHE_TILES):
            for tx in range(cfg.CLAHE_TILES):
                probe = {}
                lut = pl.tile_lut(img[ty * ts:(ty + 1) * ts, tx * ts:(tx + 1) * ts],
                                  cfg.CLAHE_CLIP_HEIGHT, probe)
                assert probe["total"] == cfg.CLAHE_TILE_PIXELS
                assert np.all(np.diff(lut.astype(int)) >= 0) and lut[-1] == cfg.MAX_VAL


def test_border_is_replicated():
    flat = np.full((512, 512), 137, np.uint8)
    assert np.all(pl.gaussian_hw(flat) == 137)
    zero_pad = cv2.GaussianBlur(DEG, (5, 5), 0, borderType=cv2.BORDER_CONSTANT)
    d = np.abs(HW["denoised"].astype(int) - zero_pad.astype(int))
    assert d[2:-2, 2:-2].max() == 0 and d.max() > 0


def test_no_float_arithmetic_in_hw_functions():
    for fn in (pl.gaussian_hw, pl.tile_lut, pl.clahe_hw, pl.unsharp_hw):
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        for node in ast.walk(tree):
            assert not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)), fn.__name__
            assert not (isinstance(node, ast.Constant) and isinstance(node.value, float)), fn.__name__


def test_deterministic():
    assert np.array_equal(pl.run_pipeline(DEG, "hw")["output"], HW["output"])
