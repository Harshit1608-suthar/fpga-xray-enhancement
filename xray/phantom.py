"""
phantom.py -- a synthetic chest-radiograph-like test image with KNOWN lesions.

Why: on a real X-ray nobody knows where a lesion is, so a CNR box is a guess.
Here four nodules of known position and contrast (+22, +16, +11, +7 gray
levels) sit inside the lung fields, so CNR boxes can be placed on ground
truth. The nodule-free twin (with_nodules=False) gives a fair background box:
one that would have had the same brightness as the signal box if the lesion
were absent.

Layout (from CPU Opus): air border, body, two lung fields, mediastinum and
spine, ribs, clavicles, diaphragm.
"""

import cv2
import numpy as np

from xray import config as cfg
from xray.io_utils import clamp_roi, crop

# (centre x, centre y, radius, contrast) as fractions of the image size / gray levels
NODULES = [
    (0.300, 0.340, 0.030, 22),   # upper-left lung  - clearest
    (0.690, 0.365, 0.026, 16),   # upper-right lung
    (0.320, 0.515, 0.024, 11),   # lower-left lung
    (0.680, 0.500, 0.022, 7),    # lower-right lung - near invisible
]


def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0 + 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _layers(size):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    u, v = xx / size, yy / size
    cu = u - 0.5

    half_w = 0.40 - 0.06 * np.cos(np.pi * np.clip((v - 0.08) / 0.85, 0, 1))
    body = (_smoothstep(half_w + 0.012, half_w - 0.012, np.abs(cu))
            * _smoothstep(0.045, 0.10, v) * _smoothstep(0.99, 0.93, v))

    lung = np.zeros((size, size))
    for sgn in (-1.0, 1.0):
        r = np.sqrt(((cu - sgn * 0.195) / 0.135) ** 2 + ((v - 0.415) / 0.215) ** 2)
        lung = np.maximum(lung, _smoothstep(1.02, 0.80, r))
    dome = 0.60 + 0.055 * np.cos(np.pi * cu / 0.42)
    lung *= _smoothstep(dome + 0.02, dome - 0.05, v)
    return u, v, cu, body, lung


def make_phantom(size=cfg.IMG_SIZE, with_nodules=True):
    """The clean phantom as a (size, size) uint8 array. No noise is added here."""
    u, v, cu, body, lung = _layers(size)
    img = 6.0 * (1 - body) + (78.0 + 26.0 * v) * body          # air + soft tissue
    img -= 46.0 * lung * body                                   # dark lungs
    img += 50.0 * body * (_smoothstep(0.085, 0.030, np.abs(cu))  # mediastinum
                          * _smoothstep(0.10, 0.20, v) * _smoothstep(0.95, 0.85, v))
    img += 16.0 * body * _smoothstep(0.040, 0.014, np.abs(cu)) \
        * (0.5 + 0.5 * np.cos(2 * np.pi * v / 0.072))           # vertebrae
    ribs = np.clip(np.cos(2 * np.pi * (v - 0.26 * np.abs(cu) - 1.45 * cu ** 2) / 0.082),
                   0, None) ** 1.7
    img += 17.0 * body * ribs * (_smoothstep(0.10, 0.17, v) * _smoothstep(0.68, 0.57, v)
                                 * _smoothstep(0.015, 0.055, np.abs(cu)))
    img += 20.0 * body * _smoothstep(0.05, 0.12, np.abs(cu)) \
        * np.exp(-(((v - 0.175) - 0.16 * np.abs(cu)) / 0.016) ** 2)  # clavicles
    if with_nodules:
        for nu, nv, nr, amp in NODULES:
            img += amp * np.exp(-2.0 * ((u - nu) ** 2 + (v - nv) ** 2) / nr ** 2)
    return np.clip(np.rint(img), 0, cfg.MAX_VAL).astype(np.uint8)


def lung_mask(size=cfg.IMG_SIZE):
    """Boolean mask of the lung fields, taken directly from the phantom geometry."""
    _, _, _, body, lung = _layers(size)
    return (lung * body) > 0.9


def _matched_background(blank, sig, mask, box):
    """
    Background box near `sig` whose mean on the nodule-free twin best matches
    the signal box's mean there. Any contrast measured between the two boxes
    on the real phantom is then caused by the nodule alone.
    """
    x, y, w, h = sig
    cx, cy = x + w // 2, y + h // 2
    target_m = float(crop(blank, sig).mean())
    target_s = float(crop(blank, sig).std())
    r_min, r_max = int(1.15 * box), int(2.6 * box)
    best, best_cost = None, None
    for dy in range(-r_max, r_max + 1, 4):
        for dx in range(-r_max, r_max + 1, 4):
            if not r_min <= np.hypot(dx, dy) <= r_max:
                continue
            cand = clamp_roi((cx + dx - box // 2, cy + dy - box // 2, box, box))
            if abs(cand[0] - x) < box and abs(cand[1] - y) < box:
                continue                                   # overlaps the signal box
            if not crop(mask, cand).all():
                continue                                   # must lie fully in lung
            patch = crop(blank, cand)
            cost = abs(patch.mean() - target_m) + 0.15 * abs(patch.std() - target_s)
            if best_cost is None or cost < best_cost:
                best, best_cost = cand, cost
    return best if best is not None else clamp_roi((x, y + int(1.6 * box), box, box))


def nodule_rois(box=cfg.PHANTOM_ROI_SIZE, size=cfg.IMG_SIZE):
    """
    Ground-truth CNR boxes for every nodule: list of dicts with index,
    contrast, centre, radius_px, signal_roi, background_roi, baseline_bias
    (residual mean difference of the two boxes on the nodule-free twin).
    """
    blank = make_phantom(size, with_nodules=False)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (box + 1, box + 1))
    safe = cv2.erode(lung_mask(size).astype(np.uint8), k).astype(bool)
    out = []
    for i, (nu, nv, nr, amp) in enumerate(NODULES):
        cx, cy = int(round(nu * size)), int(round(nv * size))
        sig = clamp_roi((cx - box // 2, cy - box // 2, box, box))
        bg = _matched_background(blank, sig, safe, box)
        out.append({"index": i, "contrast": amp, "centre": (cx, cy),
                    "radius_px": int(round(nr * size)),
                    "signal_roi": sig, "background_roi": bg,
                    "baseline_bias": abs(float(crop(blank, sig).mean())
                                         - float(crop(blank, bg).mean()))})
    return out
