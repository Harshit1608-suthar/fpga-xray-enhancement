"""
gui_support.py -- all GUI logic that is not a Streamlit call.

app.py only lays out widgets; every calculation or decision it shows comes
from here, so it can be tested without a browser (tests/test_gui_support.py).
"""

import json
import os

import cv2
import numpy as np

from xray import config as cfg

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
# 512 -> results/baseline/ (run_baseline.py), 1024 -> results/baseline_1024/ (run_baseline_1024.py)
BASELINE_JSON = os.path.join(RESULTS_DIR, "baseline" + ("" if cfg.IMG_SIZE == 512 else f"_{cfg.IMG_SIZE}"),
                             "baseline_metrics.json")
FPGA_JSON = os.path.join(RESULTS_DIR, "fpga_results.json")
DASH = "—"


# ------------------------------------------------------------- formatting
def fmt(value, spec="{:.3f}"):
    """Number -> text; None / NaN -> dash; +inf -> '∞'."""
    if value is None:
        return DASH
    if isinstance(value, float):
        if np.isnan(value):
            return DASH
        if np.isinf(value):
            return "∞" if value > 0 else DASH
    return spec.format(value)


def stage_table(rows):
    """metrics.stage_metrics rows -> list of display dicts (strings) for st.dataframe."""
    return [{"Stage": r["stage"],
             "PSNR (dB)": fmt(r["psnr"], "{:.2f}"),
             "SSIM": fmt(r["ssim"], "{:.4f}"),
             "CNR": fmt(r["cnr"], "{:.3f}"),
             "Bg box std": fmt(r["bg_std"], "{:.2f}"),
             "Global std": fmt(r["global_std"], "{:.2f}"),
             "Entropy (bits)": fmt(r["entropy"], "{:.3f}")} for r in rows]


def param_notes(params):
    """Plain-language notes on what the current slider values mean for hardware."""
    notes = []
    if params.is_hardware_default():
        notes.append("Parameters match config.py -- this is what the FPGA build computes.")
    else:
        notes.append("Parameters differ from config.py; the FPGA build uses "
                     f"clip {cfg.CLAHE_CLIP:g} and K = {cfg.UNSHARP_K}.")
    k = params.unsharp_k
    if k > 0 and k & (k - 1) == 0:
        notes.append(f"K = {k} is a power of two: the unsharp multiply becomes shifts.")
    else:
        notes.append(f"K = {k} is not a power of two: hardware needs a real multiplier.")
    notes.append(f"Integer clip height = {params.clip_height} counts per bin.")
    return notes


# ---------------------------------------------------------------- images
def zoom(img, roi, factor=4):
    """Crop a box and magnify with nearest-neighbour (shows real pixels)."""
    x, y, w, h = roi
    return cv2.resize(img[y:y + h, x:x + w], (w * factor, h * factor),
                      interpolation=cv2.INTER_NEAREST)


def zoom_around(img, roi, factor, size=None, color=(0, 200, 0)):
    """
    Magnify the area AROUND a box by `factor` (nearest-neighbour, real pixels) and draw the
    box on it, so the box is seen in its context. The window is size/factor pixels wide
    (size = image width by default), centred on the box and kept inside the image.
    Returns a BGR image.
    """
    h_img, w_img = img.shape[:2]
    size = size or w_img
    side = max(roi[2], roi[3], size // max(1, factor))
    side = min(side, w_img, h_img)
    cx, cy = roi[0] + roi[2] // 2, roi[1] + roi[3] // 2
    x0 = int(min(max(0, cx - side // 2), w_img - side))
    y0 = int(min(max(0, cy - side // 2), h_img - side))
    crop = img[y0:y0 + side, x0:x0 + side]
    big = cv2.resize(crop, (side * factor, side * factor), interpolation=cv2.INTER_NEAREST)
    big = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
    bx, by = (roi[0] - x0) * factor, (roi[1] - y0) * factor
    cv2.rectangle(big, (bx, by), (bx + roi[2] * factor - 1, by + roi[3] * factor - 1),
                  color, max(2, factor // 2))
    return big


def diff_heatmap(a, b, gain=40):
    """Signed difference a-b as a BGR image: blue = a darker, red = a brighter."""
    d = a.astype(np.int16) - b.astype(np.int16)
    s = np.clip(128 + d * gain, 0, 255).astype(np.int16)
    out = np.empty(a.shape + (3,), np.uint8)
    out[..., 0] = np.clip(255 - (s - 128) * 2, 0, 255)           # blue
    out[..., 1] = np.clip(255 - np.abs(s - 128) * 2, 0, 255)     # green
    out[..., 2] = np.clip(255 + (s - 128) * 2, 0, 255)           # red
    return out


def png_bytes(img):
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()


# ------------------------------------------------------------ results files
def load_json(path):
    """Parsed JSON, or None if missing / malformed."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None


def fpga_template():
    """Contents of results/fpga_results.json before any hardware result exists."""
    return {
        "_README": [
            "Fill in numbers as you obtain them; leave everything else null.",
            "The GUI shows a dash for null. Never type a number you did not measure.",
            "timing.latency_cycles / clock_mhz : from the Vitis HLS csynth report.",
            "timing.ms_per_frame : ONLY if timed on the board (say how in measured_how).",
            "resources.* : csynth estimate or Vivado post-implementation (say which in meta.source).",
            "quality.max_abs_diff_vs_golden : board output vs results/golden/gold_stage3_unsharp.pgm.",
        ],
        "meta": {"board": cfg.BOARD_NAME, "source": None,
                 "vitis_hls_version": None, "vivado_version": None, "date": None},
        "timing": {"clock_mhz": None, "latency_cycles": None, "ms_per_frame": None,
                   "measured_how": None, "arm_ms_per_frame": None},
        "resources": {k: None for k in cfg.BOARD_TOTALS},
        "quality": {"max_abs_diff_vs_golden": None},
        "notes": None,
    }


def ensure_fpga_template(path=FPGA_JSON):
    """Create the template if absent. Never overwrites. Returns True if created."""
    if os.path.exists(path):
        return False
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(fpga_template(), f, indent=2)
    return True


def _num(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    if isinstance(d, bool):
        return None
    return float(d) if isinstance(d, (int, float)) else None


def fpga_status(data):
    """
    Normalise fpga_results.json. ms_per_frame: a board measurement if given,
    otherwise derived from latency_cycles / (clock_mhz * 1000), labelled as such.
    """
    out = {"present": data is not None, "ms_per_frame": None, "ms_source": None,
           "fps": None, "clock_mhz": None, "latency_cycles": None,
           "arm_ms_per_frame": None, "max_abs_diff": None, "source": None,
           "resources": {k: None for k in cfg.BOARD_TOTALS}}
    if not data:
        return out
    out["source"] = (data.get("meta") or {}).get("source")
    out["clock_mhz"] = _num(data, "timing", "clock_mhz")
    out["latency_cycles"] = _num(data, "timing", "latency_cycles")
    out["arm_ms_per_frame"] = _num(data, "timing", "arm_ms_per_frame")
    out["max_abs_diff"] = _num(data, "quality", "max_abs_diff_vs_golden")
    measured = _num(data, "timing", "ms_per_frame")
    if measured:
        out["ms_per_frame"] = measured
        out["ms_source"] = (data.get("timing") or {}).get("measured_how") or "measured on board"
    elif out["latency_cycles"] and out["clock_mhz"]:
        out["ms_per_frame"] = out["latency_cycles"] / (out["clock_mhz"] * 1000.0)
        cosim = data.get("cosim") or {}
        if cosim.get("status") == "Pass" and cosim.get("latency_cycles_max") == out["latency_cycles"]:
            out["ms_source"] = ("C/RTL co-simulation latency (worst case) / clock, PASS; "
                                "excludes real DDR delays, board timing pending")
        else:
            out["ms_source"] = "estimate: HLS latency report / clock"
    if out["ms_per_frame"]:
        out["fps"] = 1000.0 / out["ms_per_frame"]
    for k in cfg.BOARD_TOTALS:
        v = _num(data, "resources", k)
        out["resources"][k] = None if v is None else int(v)
    return out


def baseline_status(data):
    """CPU numbers from results/baseline/baseline_metrics.json (written by run_baseline.py)."""
    out = {"present": data is not None, "ms_per_frame": None, "fps": None,
           "source": None, "timestamp": None, "stages": {}}
    if not data:
        return out
    out["ms_per_frame"] = _num(data, "timing", "cv", "end_to_end", "median_ms")
    out["fps"] = _num(data, "timing", "cv", "end_to_end", "fps")
    out["source"] = data.get("source")
    out["timestamp"] = (data.get("environment") or {}).get("timestamp")
    for name in ("gaussian", "clahe", "unsharp"):
        out["stages"][name] = _num(data, "timing", "cv", name, "median_ms")
    return out


def speedup(cpu_ms, fpga_ms):
    """CPU time / FPGA time, or None unless both are real positive numbers."""
    if not cpu_ms or not fpga_ms:
        return None
    return cpu_ms / fpga_ms
