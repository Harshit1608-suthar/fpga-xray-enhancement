"""CNR box placement: phantom ground truth and the automatic rule for real images."""

import numpy as np

from xray import config as cfg
from xray.io_utils import crop
from xray.phantom import NODULES, lung_mask, make_phantom, nodule_rois
from xray.roi import auto_flat_pair

ROIS = nodule_rois()


def _overlap(a, b):
    return abs(a[0] - b[0]) < a[2] and abs(a[1] - b[1]) < a[3]


def test_phantom_shape_and_twin():
    img, blank = make_phantom(), make_phantom(with_nodules=False)
    assert img.dtype == np.uint8 and img.shape == (512, 512)
    diff = img.astype(int) - blank.astype(int)
    assert diff.min() >= 0 and diff.max() == max(n[3] for n in NODULES)


def test_signal_boxes_sit_on_their_nodules():
    for n in ROIS:
        x, y, w, h = n["signal_roi"]
        assert np.hypot(x + w / 2 - n["centre"][0], y + h / 2 - n["centre"][1]) <= n["radius_px"]


def test_background_boxes_are_fair():
    lungs = lung_mask()
    for n in ROIS:
        bg = n["background_roi"]
        assert crop(lungs, bg).all(), "background must be lung tissue"
        assert not _overlap(n["signal_roi"], bg)
        assert n["baseline_bias"] < 0.5, "boxes must match on the nodule-free twin"
        for other in ROIS:                       # not on any nodule
            cx, cy = other["centre"]
            assert np.hypot(bg[0] + bg[2] / 2 - cx, bg[1] + bg[3] / 2 - cy) > other["radius_px"]


def test_ground_truth_cnr_ranks_nodules_by_contrast_on_clean_image():
    from xray.metrics import cnr
    clean = make_phantom()
    vals = [cnr(clean, n["signal_roi"], n["background_roi"]) for n in ROIS]
    assert vals == sorted(vals, reverse=True)


def test_auto_flat_pair_on_phantom_and_degenerate_images():
    sig, bg, info = auto_flat_pair(make_phantom())
    assert info["method"] == "auto" and not _overlap(sig, bg) and info["clean_gap"] > 0
    lo, hi = int(512 * cfg.AUTO_ROI_MARGIN), int(512 * (1 - cfg.AUTO_ROI_MARGIN))
    for x, y, w, h in (sig, bg):
        assert lo <= x and x + w <= hi and lo <= y and y + h <= hi
    for flat in (np.zeros((512, 512), np.uint8), np.full((512, 512), 255, np.uint8)):
        s, b, i = auto_flat_pair(flat)
        assert i["method"] == "fallback" and not i["meaningful"]
