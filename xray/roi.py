"""
roi.py -- where CNR is measured on REAL images, and drawing the boxes.

Rule (from the weeks 1-3 evaluation, unchanged so results stay comparable):
the boxes are chosen from the CLEAN image only, before any processing, and
the same two boxes are then used at every stage. No result can influence
where the boxes go.

  1. slide an AUTO_ROI_SIZE window over the central region (outer 12.5% ignored)
  2. keep windows whose mean is inside the body range (30..235)
  3. keep the flattest 50% (lowest variance)
  4. background = the flattest window
  5. signal = the flat window, not overlapping the background, whose mean
     differs most from the background

LIMITATION, stated in DECISIONS.md: this measures the separation of two flat
tissue regions, not the visibility of a lesion. CLAHE equalises local
brightness, so this CNR is expected to fall even when the image looks
better. It is reported alongside ROI-free measures (std, entropy).
For the phantom, use xray.phantom.nodule_rois() instead (ground truth).
"""

import cv2
import numpy as np

from xray import config as cfg
from xray.io_utils import crop


def _candidates(clean, size, stride):
    n = clean.shape[0]
    lo, hi = int(n * cfg.AUTO_ROI_MARGIN), int(n * (1 - cfg.AUTO_ROI_MARGIN))
    f = clean.astype(np.float64)
    out = []
    for y in range(lo, hi - size + 1, stride):
        for x in range(lo, hi - size + 1, stride):
            p = f[y:y + size, x:x + size]
            out.append((x, y, p.mean(), p.var()))
    return out


def auto_flat_pair(clean, size=cfg.AUTO_ROI_SIZE, stride=cfg.AUTO_ROI_STRIDE):
    """
    Returns (signal_roi, background_roi, info). info has 'method'
    ('auto' or 'fallback') and 'clean_gap' (mean difference of the two boxes
    on the clean image; below AUTO_ROI_MIN_GAP the CNR is not meaningful).
    """
    cands = [c for c in _candidates(clean, size, stride)
             if cfg.AUTO_ROI_MIN_MEAN <= c[2] <= cfg.AUTO_ROI_MAX_MEAN]
    sig = bg = None
    if len(cands) >= 2:
        cut = np.percentile([c[3] for c in cands], cfg.AUTO_ROI_FLAT_PERCENTILE)
        flat = [c for c in cands if c[3] <= cut]
        b = min(flat, key=lambda c: c[3])
        others = [c for c in flat if abs(c[0] - b[0]) >= size or abs(c[1] - b[1]) >= size]
        if others:
            s = max(others, key=lambda c: abs(c[2] - b[2]))
            sig, bg = (s[0], s[1], size, size), (b[0], b[1], size, size)
    method = "auto"
    if sig is None:  # degenerate image (e.g. blank): two fixed central boxes
        c = clean.shape[0] // 2
        sig, bg, method = (c - size, c - size // 2, size, size), (c, c - size // 2, size, size), "fallback"
    gap = abs(float(crop(clean, sig).mean()) - float(crop(clean, bg).mean()))
    return sig, bg, {"method": method, "clean_gap": gap,
                     "meaningful": gap >= cfg.AUTO_ROI_MIN_GAP}


def annotate(img, signal_roi, background_roi, label=None):
    """BGR copy of `img` with the signal box in green and background in red."""
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for (x, y, w, h), colour in ((signal_roi, (0, 220, 0)), (background_roi, (0, 0, 230))):
        cv2.rectangle(vis, (x, y), (x + w - 1, y + h - 1), colour, 2)
    if label:
        cv2.putText(vis, label, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    return vis
