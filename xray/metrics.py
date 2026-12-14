"""
metrics.py -- image-quality measures and the timing harness.

Which metric answers which question:

  "Did stage 1 remove noise?"   PSNR, SSIM against the CLEAN image.
                                Only meaningful when a clean reference exists
                                (synthetic degradation). They peak after
                                stage 1 and FALL through CLAHE/unsharp,
                                because enhancement deliberately changes the
                                image. That is expected, not a bug.
  "Did contrast increase?"      global_std, entropy (no boxes needed) and
                                CNR between two boxes (depends on the boxes).
"""

import time

import numpy as np

from xray import config as cfg
from xray.io_utils import crop

try:  # SSIM is optional: without scikit-image it returns None (shown as a dash)
    from skimage.metrics import structural_similarity as _sk_ssim
    SSIM_BACKEND = "scikit-image"
except ImportError:  # pragma: no cover
    _sk_ssim = None
    SSIM_BACKEND = None


def psnr(reference, test):
    """PSNR in dB = 10*log10(255^2 / MSE). `reference` must be the clean image."""
    ref = np.asarray(reference, dtype=np.float64)
    tst = np.asarray(test, dtype=np.float64)
    if ref.shape != tst.shape:
        raise ValueError(f"shape mismatch {ref.shape} vs {tst.shape}")
    mse = float(np.mean((ref - tst) ** 2))
    if mse == 0.0:
        return float("inf")
    return 10.0 * np.log10(cfg.MAX_VAL ** 2 / mse)


def ssim(reference, test):
    """SSIM (scikit-image, 7x7 uniform window, stated explicitly). None if unavailable."""
    if _sk_ssim is None:
        return None
    return float(_sk_ssim(np.asarray(reference, np.uint8), np.asarray(test, np.uint8),
                          data_range=cfg.MAX_VAL, win_size=7,
                          gaussian_weights=False, K1=0.01, K2=0.03))


def cnr(img, signal_roi, background_roi):
    """CNR = |mean_s - mean_b| / sqrt((var_s + var_b) / 2). 0.0 if both boxes are flat."""
    s = crop(img, signal_roi).astype(np.float64)
    b = crop(img, background_roi).astype(np.float64)
    denom = np.sqrt(0.5 * (s.var() + b.var()))
    return 0.0 if denom < 1e-9 else float(abs(s.mean() - b.mean()) / denom)


def roi_std(img, roi):
    """Standard deviation inside one box (noise estimate for a flat region)."""
    return float(crop(img, roi).astype(np.float64).std())


def global_std(img):
    """Spread of all pixel intensities -- ROI-free global contrast."""
    return float(np.asarray(img, np.float64).std())


def entropy(img):
    """Shannon entropy of the 256-bin histogram, in bits."""
    p = np.bincount(np.asarray(img, np.uint8).ravel(), minlength=256).astype(np.float64)
    p = p[p > 0] / p.sum()
    return float(-(p * np.log2(p)).sum())


def stage_metrics(stages, clean=None, signal_roi=None, background_roi=None):
    """
    One row per stage. PSNR/SSIM are None when `clean` is None (a real image
    with no clean reference); CNR is None when no boxes are given.
    """
    rows = []
    for label, key in (("Degraded input", "input"), ("1. Gaussian", "denoised"),
                       ("2. CLAHE", "contrast"), ("3. Unsharp", "output")):
        img = stages[key]
        has_roi = signal_roi is not None and background_roi is not None
        rows.append({
            "stage": label,
            "psnr": None if clean is None else psnr(clean, img),
            "ssim": None if clean is None else ssim(clean, img),
            "cnr": cnr(img, signal_roi, background_roi) if has_roi else None,
            "bg_std": roi_std(img, background_roi) if has_roi else None,
            "global_std": global_std(img),
            "entropy": entropy(img),
        })
    return rows


def agreement(a, b):
    """Pixel-wise comparison of two uint8 images (used for cv-vs-hw and C++ checks)."""
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return {"max_abs_diff": int(d.max()),
            "mean_abs_diff": float(d.mean()),
            "pct_pixels_differing": float(100.0 * (d > 0).mean()),
            "bit_exact": bool(d.max() == 0)}


def time_function(fn, *args, warmup=cfg.TIMING_WARMUP, repeats=cfg.TIMING_REPEATS):
    """
    Time fn(*args): discard `warmup` runs, then time `repeats` runs with
    perf_counter. Returns (result, stats); the median is the headline number.
    """
    for _ in range(warmup):
        fn(*args)
    samples, result = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn(*args)
        samples.append((time.perf_counter() - t0) * 1000.0)
    a = np.asarray(samples)
    med = float(np.median(a))
    return result, {"median_ms": med, "mean_ms": float(a.mean()),
                    "std_ms": float(a.std(ddof=1)) if a.size > 1 else 0.0,
                    "min_ms": float(a.min()), "max_ms": float(a.max()),
                    "repeats": int(a.size), "fps": 1000.0 / med if med > 0 else None}
