"""
pipeline.py -- the three enhancement stages, each written twice.

  *_cv : OpenCV call. The CPU software baseline; this is what gets TIMED.
  *_hw : the same operation in explicit integer arithmetic (add, multiply,
         shift, compare -- no floats). This is the GOLDEN REFERENCE: the HLS
         C++ in hls_v1_512/xray_enhance.cpp must reproduce it bit for bit, and
         hls_v1_512/tb_xray_enhance.cpp checks that.

Tunable values (CLAHE clip, unsharp K) are FUNCTION ARGUMENTS with config
defaults. Nothing in this module is ever modified at run time, so the GUI and
the batch scripts cannot leak settings into each other.

Arithmetic is unchanged from the weeks 1-3 reference; only the interface
changed (see DECISIONS.md).
"""

from dataclasses import dataclass
from functools import partial

import cv2
import numpy as np

from xray import config as cfg

_K = np.array(cfg.GAUSS_KERNEL, dtype=np.int32)

# Hardware preconditions. If one of these ever fails, a shift in the HLS code
# would have to become a divider, so refuse to run.
assert int(_K.sum()) == cfg.GAUSS_SUM == 1 << cfg.GAUSS_SHIFT
assert cfg.IMG_SIZE % cfg.CLAHE_TILES == 0
assert cfg.CLAHE_TILE_SIZE & (cfg.CLAHE_TILE_SIZE - 1) == 0
assert cfg.CLAHE_W_ONE == cfg.CLAHE_TILE_SIZE
# cv2.GaussianBlur(sigma=0) must use exactly [1,4,6,4,1]/16, otherwise the
# OpenCV baseline and the integer reference stop being the same filter.
assert np.array_equal(cv2.getGaussianKernel(cfg.KERNEL_SIZE, -1).ravel() * 16,
                      [1, 4, 6, 4, 1])


@dataclass(frozen=True)
class Params:
    """The two run-time knobs. Defaults are the values the hardware uses."""
    clahe_clip: float = cfg.CLAHE_CLIP
    unsharp_k: int = cfg.UNSHARP_K

    @property
    def clip_height(self):
        return clip_height(self.clahe_clip)

    @property
    def unsharp_amount(self):
        return self.unsharp_k / cfg.UNSHARP_DEN

    def is_hardware_default(self):
        return (self.clip_height == cfg.CLAHE_CLIP_HEIGHT
                and self.unsharp_k == cfg.UNSHARP_K)


def clip_height(clip):
    """Clip limit (multiple of the mean bin height) -> integer bin height."""
    return max(1, int(clip * cfg.CLAHE_TILE_PIXELS / cfg.CLAHE_BINS + 1e-9))


def _check(img):
    if not (isinstance(img, np.ndarray) and img.dtype == np.uint8
            and img.shape == (cfg.IMG_SIZE, cfg.IMG_SIZE)):
        raise ValueError(f"expected uint8 {cfg.IMG_SIZE}x{cfg.IMG_SIZE} image, got "
                         f"{getattr(img, 'dtype', type(img))} "
                         f"{getattr(img, 'shape', '')}")


# ======================================================== STAGE 1: Gaussian
def gaussian_cv(img):
    """OpenCV 5x5 Gaussian, edges replicated. Bit-exact with gaussian_hw."""
    _check(img)
    return cv2.GaussianBlur(img, (cfg.KERNEL_SIZE, cfg.KERNEL_SIZE), 0,
                            borderType=cv2.BORDER_REPLICATE)


def gaussian_hw(img):
    """5x5 Gaussian in integers: acc = sum(pixel * weight); out = (acc + 128) >> 8."""
    _check(img)
    n, r = cfg.IMG_SIZE, cfg.KERNEL_RADIUS
    padded = np.pad(img, r, mode="edge").astype(np.int32)   # == BORDER_REPLICATE
    acc = np.zeros((n, n), dtype=np.int32)
    for dy in range(cfg.KERNEL_SIZE):
        for dx in range(cfg.KERNEL_SIZE):
            acc += padded[dy:dy + n, dx:dx + n] * _K[dy, dx]
    out = (acc + (1 << (cfg.GAUSS_SHIFT - 1))) >> cfg.GAUSS_SHIFT
    return np.clip(out, 0, cfg.MAX_VAL).astype(np.uint8)


# =========================================================== STAGE 2: CLAHE
def clahe_cv(img, clip=cfg.CLAHE_CLIP):
    """OpenCV CLAHE, 4x4 tiles."""
    _check(img)
    clahe = cv2.createCLAHE(clipLimit=float(clip),
                            tileGridSize=(cfg.CLAHE_TILES, cfg.CLAHE_TILES))
    return clahe.apply(img)


def tile_lut(tile, clip_h=cfg.CLAHE_CLIP_HEIGHT, probe=None):
    """
    256-entry mapping for one tile: histogram -> clip -> redistribute -> CDF.

    Redistribution is ONE pass (OpenCV loops until no bin exceeds the limit);
    a loop with a data-dependent trip count cannot be pipelined in HLS. This
    is the deliberate reason clahe_hw differs from clahe_cv by <= 1 level.

    `probe` (a dict) is a test hook: it receives the clipped histogram and CDF.
    """
    hist = np.bincount(tile.ravel(), minlength=cfg.CLAHE_BINS).astype(np.int64)
    excess = int(np.maximum(hist - clip_h, 0).sum())
    hist = np.minimum(hist, clip_h)

    hist += excess >> 8                       # excess // 256
    remainder = excess & (cfg.CLAHE_BINS - 1)  # excess % 256
    if remainder:
        # Spread leftovers with a constant stride instead of piling them on the
        # darkest bins. The one runtime division in the design (16x per frame).
        stride = cfg.CLAHE_BINS // remainder
        idx = (np.arange(remainder, dtype=np.int64) * stride) & (cfg.CLAHE_BINS - 1)
        np.add.at(hist, idx, 1)

    cdf = np.cumsum(hist)
    # cdf[-1] is always exactly CLAHE_TILE_PIXELS (2^14): the shift is exact.
    lut = (cdf * cfg.MAX_VAL) >> (cfg.CLAHE_TILE_PIXELS.bit_length() - 1)

    if probe is not None:
        probe.update(hist=hist.copy(), cdf=cdf.copy(), total=int(cdf[-1]))
    return lut.astype(np.uint8)


def clahe_hw(img, clip_h=cfg.CLAHE_CLIP_HEIGHT):
    """
    Integer CLAHE: 16 tile LUTs, bilinear blend between tile centres.

    Column x is xi = x - 64 pixels from the first tile centre. With a tile of
    128 = 2^7:  tile index = xi >> 7 (arithmetic shift, floors negatives),
    weight = xi & 127 (exact, out of 128). In C this MUST be >> not / 128.
    Blend numerator worst case 255*128*128 = 4,177,920 -> needs 22 bits.
    """
    _check(img)
    T, ts, W = cfg.CLAHE_TILES, cfg.CLAHE_TILE_SIZE, cfg.CLAHE_W_ONE

    luts = np.zeros((T, T, cfg.CLAHE_BINS), dtype=np.uint8)
    for ty in range(T):
        for tx in range(T):
            luts[ty, tx] = tile_lut(img[ty * ts:(ty + 1) * ts, tx * ts:(tx + 1) * ts],
                                    clip_h)

    coord = np.arange(cfg.IMG_SIZE, dtype=np.int32) - ts // 2
    t0 = coord >> cfg.CLAHE_W_SHIFT
    w = coord & (W - 1)
    t1 = np.clip(t0 + 1, 0, T - 1)
    t0 = np.clip(t0, 0, T - 1)

    a = luts[t0[:, None], t0[None, :], img].astype(np.int32)   # top-left
    b = luts[t0[:, None], t1[None, :], img].astype(np.int32)   # top-right
    c = luts[t1[:, None], t0[None, :], img].astype(np.int32)   # bottom-left
    d = luts[t1[:, None], t1[None, :], img].astype(np.int32)   # bottom-right

    wx, wy = w[None, :], w[:, None]
    top = a * (W - wx) + b * wx
    bot = c * (W - wx) + d * wx
    num = top * (W - wy) + bot * wy
    out = (num + (1 << (2 * cfg.CLAHE_W_SHIFT - 1))) >> (2 * cfg.CLAHE_W_SHIFT)
    return np.clip(out, 0, cfg.MAX_VAL).astype(np.uint8)


# ========================================================= STAGE 3: unsharp
def unsharp_cv(img, k=cfg.UNSHARP_K):
    """OpenCV unsharp mask: img*(1+a) - blur*a, a = k/16, saturating."""
    _check(img)
    amount = k / cfg.UNSHARP_DEN
    return cv2.addWeighted(img, 1 + amount, gaussian_cv(img), -amount, 0)


def unsharp_hw(img, k=cfg.UNSHARP_K):
    """
    Integer unsharp: out = orig + ((k*(orig - blur) + 8) >> 4), clipped.
    The shift acts on negative values: in C it MUST be >> 4, never / 16.
    """
    _check(img)
    orig = img.astype(np.int32)
    detail = orig - gaussian_hw(img).astype(np.int32)
    boost = (k * detail + (1 << (cfg.UNSHARP_SHIFT - 1))) >> cfg.UNSHARP_SHIFT
    return np.clip(orig + boost, 0, cfg.MAX_VAL).astype(np.uint8)


# ================================================================ chaining
STAGE_KEYS = ("denoised", "contrast", "output")
STAGE_NAMES = ("Gaussian", "CLAHE", "Unsharp")


def stage_functions(mode="hw", params=Params()):
    """[(name, fn)] for the three stages with `params` bound in."""
    if mode == "cv":
        return [("Gaussian", gaussian_cv),
                ("CLAHE", partial(clahe_cv, clip=params.clahe_clip)),
                ("Unsharp", partial(unsharp_cv, k=params.unsharp_k))]
    if mode == "hw":
        return [("Gaussian", gaussian_hw),
                ("CLAHE", partial(clahe_hw, clip_h=params.clip_height)),
                ("Unsharp", partial(unsharp_hw, k=params.unsharp_k))]
    raise ValueError("mode must be 'cv' or 'hw'")


def run_pipeline(img, mode="hw", params=Params()):
    """Run all three stages. Returns {'input','denoised','contrast','output'}."""
    out = {"input": img}
    cur = img
    for key, (_, fn) in zip(STAGE_KEYS, stage_functions(mode, params)):
        cur = fn(cur)
        out[key] = cur
    return out
