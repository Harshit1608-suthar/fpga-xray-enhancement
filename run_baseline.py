"""
run_baseline.py -- one image through both pipelines: timing, agreement,
quality, and the golden test vectors for the HLS testbench.

    python run_baseline.py                       # synthetic phantom (default)
    python run_baseline.py --image data/raw/nih_01.png
    python run_baseline.py --sigma 12

Writes
    results/baseline/baseline_metrics.json   every number (the GUI reads this)
    results/baseline/summary.txt             the printed report, verbatim
    results/baseline/stages_hw.png           clean | degraded | denoised | CLAHE | output
    results/golden/input.pgm, gold_stage{1,2,3}_*.pgm   for hls_v1_512/ (make test)

Timing: the OpenCV (_cv) path is the CPU baseline. The integer (_hw) path is
readable NumPy reference code and is ~20x slower; never compare the FPGA
against it.
"""

import argparse
import io
import json
import os
import platform
import sys
from datetime import datetime

import cv2
import numpy as np

from xray import config as cfg
from xray import pipeline as pl
from xray.gui_support import ensure_fpga_template
from xray.io_utils import add_gaussian_noise, load_gray, save_gray, save_pgm
from xray.metrics import SSIM_BACKEND, agreement, stage_metrics, time_function
from xray.phantom import make_phantom, nodule_rois
from xray.roi import auto_flat_pair

ROOT = os.path.dirname(os.path.abspath(__file__))
# 512 (the default) writes where it always has. The 1024 variant
# (XRAY_IMG_SIZE=1024) writes to its own folders so it can never overwrite
# the 512 results that the report and the GUI use.
_SUFFIX = "" if cfg.IMG_SIZE == 512 else f"_{cfg.IMG_SIZE}"
OUT = os.path.join(ROOT, "results", "baseline" + _SUFFIX)
GOLDEN = os.path.join(ROOT, "results", "golden" + _SUFFIX)


def _f(v, spec):
    return "     -" if v is None else ("   inf" if v == float("inf") else spec.format(v))


def timed(img, mode, params):
    """Per-stage and end-to-end timing of one path. Returns (images, timing)."""
    images, timing, cur = {"input": img}, {}, img
    for key, (name, fn) in zip(pl.STAGE_KEYS, pl.stage_functions(mode, params)):
        cur, timing[name.lower()] = time_function(fn, cur)
        images[key] = cur
    _, timing["end_to_end"] = time_function(lambda a: pl.run_pipeline(a, mode, params), img)
    return images, timing


def run(args):
    params = pl.Params()
    if args.image:
        clean, source = load_gray(args.image), args.image
        sig, bg, info = auto_flat_pair(clean)
        roi_source = f"auto flat-pair (clean gap {info['clean_gap']:.1f} levels)"
    else:
        clean, source = make_phantom(), "synthetic phantom"
        n0 = nodule_rois()[0]
        sig, bg = n0["signal_roi"], n0["background_roi"]
        roi_source = "phantom ground truth, nodule 0 (+22)"
    degraded = add_gaussian_noise(clean, args.sigma, args.seed)

    print(f"source      : {source}")
    print(f"degradation : Gaussian noise sigma={args.sigma}, seed={args.seed}")
    print(f"parameters  : CLAHE clip {params.clahe_clip:g} (height {params.clip_height}), "
          f"unsharp K={params.unsharp_k} (amount {params.unsharp_amount:g})")
    print(f"CNR boxes   : signal {sig}, background {bg}  [{roi_source}]")

    runs = {m: timed(degraded, m, params) for m in ("cv", "hw")}

    print("\nQUALITY, integer (_hw) path. PSNR/SSIM vs clean judge stage 1 only;")
    print("they are expected to fall through CLAHE/unsharp.")
    print("  stage            PSNR    SSIM     CNR   bg std  glob std  entropy")
    quality = {m: stage_metrics(runs[m][0], clean, sig, bg) for m in ("cv", "hw")}
    for r in quality["hw"]:
        print(f"  {r['stage']:15s} {_f(r['psnr'], '{:6.2f}')}  {_f(r['ssim'], '{:6.4f}')}  "
              f"{r['cnr']:6.3f}  {r['bg_std']:6.2f}  {r['global_std']:8.2f}  {r['entropy']:7.3f}")

    print(f"\nSPEED (median of {cfg.TIMING_REPEATS}, {cfg.TIMING_WARMUP} warm-up discarded)")
    print("  stage         _cv ms   _hw ms")
    tcv, thw = runs["cv"][1], runs["hw"][1]
    for k in ("gaussian", "clahe", "unsharp", "end_to_end"):
        print(f"  {k:12s} {tcv[k]['median_ms']:7.3f}  {thw[k]['median_ms']:7.2f}")
    print(f"  CPU baseline: {tcv['end_to_end']['median_ms']:.3f} ms/frame "
          f"= {tcv['end_to_end']['fps']:.0f} FPS (this machine, this run)")

    # Isolated: both versions of a stage get the SAME input -> that stage's own error.
    # Cumulative: each path end to end -> includes error carried from earlier stages.
    hw = runs["hw"][0]
    iso = {"denoised": agreement(pl.gaussian_cv(degraded), hw["denoised"]),
           "contrast": agreement(pl.clahe_cv(hw["denoised"]), hw["contrast"]),
           "output": agreement(pl.unsharp_cv(hw["contrast"]), hw["output"])}
    agree = {k: {"isolated": iso[k], "cumulative": agreement(runs["cv"][0][k], hw[k])}
             for k in pl.STAGE_KEYS}
    print("\nAGREEMENT _cv vs _hw   isolated max / %px    cumulative max / %px")
    for k, name in zip(pl.STAGE_KEYS, pl.STAGE_NAMES):
        i, c = agree[k]["isolated"], agree[k]["cumulative"]
        print(f"  {name:9s}            {i['max_abs_diff']:2d} / {i['pct_pixels_differing']:5.1f}%"
              f"          {c['max_abs_diff']:2d} / {c['pct_pixels_differing']:5.1f}%")

    if args.no_save:
        return 0

    for key, name in zip(("input",) + pl.STAGE_KEYS,
                         ("input", "gold_stage1_gaussian", "gold_stage2_clahe",
                          "gold_stage3_unsharp")):
        save_pgm(os.path.join(GOLDEN, f"{name}.pgm"), hw[key])
    save_gray(os.path.join(OUT, "stages_hw.png"),
              np.hstack([clean, degraded, hw["denoised"], hw["contrast"], hw["output"]]))
    payload = {
        "environment": {"timestamp": datetime.now().isoformat(timespec="seconds"),
                        "python": sys.version.split()[0], "numpy": np.__version__,
                        "opencv": cv2.__version__, "ssim_backend": SSIM_BACKEND,
                        "platform": platform.platform(),
                        "processor": platform.processor() or "unknown"},
        "source": source,
        "parameters": {"sigma": args.sigma, "seed": args.seed,
                       "clahe_clip": params.clahe_clip, "clip_height": params.clip_height,
                       "unsharp_k": params.unsharp_k, "signal_roi": list(sig),
                       "background_roi": list(bg), "roi_source": roi_source},
        "quality": quality, "timing": {"cv": tcv, "hw": thw}, "agreement": agree,
    }
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "baseline_metrics.json"), "w") as f:
        json.dump(payload, f, indent=2)
    ensure_fpga_template()
    print(f"\nwrote results/baseline{_SUFFIX}/ and results/golden{_SUFFIX}/ "
          f"(golden vectors come from the _hw path of THIS image)")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", help="real image instead of the phantom")
    p.add_argument("--sigma", type=float, default=cfg.NOISE_SIGMA)
    p.add_argument("--seed", type=int, default=cfg.NOISE_SEED)
    p.add_argument("--no-save", action="store_true")
    args = p.parse_args()

    buf, real = io.StringIO(), sys.stdout

    class Tee:
        def write(self, s):
            real.write(s)
            buf.write(s)

        def flush(self):
            real.flush()

    sys.stdout = Tee()
    try:
        rc = run(args)
    finally:
        sys.stdout = real
    if not args.no_save:
        with open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8") as f:
            f.write(buf.getvalue())
    return rc


if __name__ == "__main__":
    sys.exit(main())
