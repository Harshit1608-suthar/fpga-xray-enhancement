"""
evaluate.py -- the dataset evaluation behind every quality number in the report.

    python evaluate.py              # data/raw/* and the phantom, sigma 8 and 12, 5 seeds
    python evaluate.py --quick      # 1 seed (fast check)

Two tracks, because they answer different questions:

  A. REAL images (data/raw/, e.g. the 10 NIH chest X-rays). Each image is the
     clean reference; it is degraded with noise, then processed by the
     integer (_hw) pipeline -- the one the FPGA reproduces.
       restoration : PSNR, SSIM vs clean (stage 1 is what they judge)
       contrast    : global std, entropy (no boxes) and CNR at automatic
                     flat-pair boxes chosen from the clean image (xray/roi.py)
  B. PHANTOM with ground-truth nodules: CNR of all 4 nodules at every stage.

Results are averaged over noise seeds per image, then summarised across
images (mean, sample std, and on how many images a measure went up).

Writes results/eval/: real_runs.csv, real_summary.csv, phantom_nodules.csv,
summary.md (paste-ready tables), roi_montage.png.
"""

import argparse
import csv
import os
import sys

import numpy as np

from xray import config as cfg
from xray import pipeline as pl
from xray.io_utils import add_gaussian_noise, list_images, load_gray, save_gray
from xray.metrics import cnr, stage_metrics
from xray.phantom import make_phantom, nodule_rois
from xray.roi import annotate, auto_flat_pair

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "results", "eval")
STAGES = ("input", "denoised", "contrast", "output")
LABEL = {"input": "degraded", "denoised": "denoised", "contrast": "CLAHE", "output": "output"}


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def eval_real(paths, sigmas, seeds):
    """Track A. Returns per-run rows (one per image x sigma x seed x stage) and ROI tiles."""
    rows, tiles = [], []
    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0]
        clean = load_gray(path)
        sig, bg, info = auto_flat_pair(clean)          # decided on CLEAN, before processing
        tiles.append(annotate(clean, sig, bg, name))
        for sigma in sigmas:
            for seed in seeds:
                st = pl.run_pipeline(add_gaussian_noise(clean, sigma, seed), "hw")
                for key, r in zip(STAGES, stage_metrics(st, clean, sig, bg)):
                    rows.append({"image": name, "sigma": sigma, "seed": seed,
                                 "stage": LABEL[key], "psnr": r["psnr"], "ssim": r["ssim"],
                                 "cnr": r["cnr"], "global_std": r["global_std"],
                                 "entropy": r["entropy"], "roi_clean_gap": info["clean_gap"]})
        print(f"  {name}: done (boxes {sig} / {bg}, clean gap {info['clean_gap']:.1f})")
    return rows, tiles


def per_image_means(rows, sigma, metric):
    """{image: {stage: mean over seeds}} for one sigma and metric."""
    out = {}
    for r in rows:
        if r["sigma"] == sigma and r[metric] is not None:
            out.setdefault(r["image"], {}).setdefault(r["stage"], []).append(r[metric])
    return {im: {s: float(np.mean(v)) for s, v in d.items()} for im, d in out.items()}


def summarise_real(rows, sigmas):
    """Summary rows: per sigma, metric, stage -> mean / std across images."""
    summary, changes = [], []
    for sigma in sigmas:
        for metric in ("psnr", "ssim", "cnr", "global_std", "entropy"):
            m = per_image_means(rows, sigma, metric)
            if not m:
                continue
            for stage in LABEL.values():
                vals = np.array([d[stage] for d in m.values()])
                summary.append({"sigma": sigma, "metric": metric, "stage": stage,
                                "mean": vals.mean(), "std": vals.std(ddof=1) if len(vals) > 1 else 0.0,
                                "n_images": len(vals)})
            for a, b in (("degraded", "denoised"), ("denoised", "output"), ("degraded", "output")):
                d = np.array([v[b] - v[a] for v in m.values()])
                changes.append({"sigma": sigma, "metric": metric, "from": a, "to": b,
                                "mean_change": d.mean(), "median_change": float(np.median(d)),
                                "improved": int((d > 0).sum()), "n_images": len(d)})
    return summary, changes


def eval_phantom(sigmas, seeds):
    """Track B. Mean/std over seeds of each nodule's CNR at every stage."""
    clean, rois = make_phantom(), nodule_rois()
    rows = []
    for sigma in sigmas:
        acc = {(n["index"], s): [] for n in rois for s in STAGES}
        for seed in seeds:
            st = pl.run_pipeline(add_gaussian_noise(clean, sigma, seed), "hw")
            for n in rois:
                for s in STAGES:
                    acc[(n["index"], s)].append(cnr(st[s], n["signal_roi"], n["background_roi"]))
        for n in rois:
            row = {"sigma": sigma, "nodule": n["index"], "contrast": n["contrast"]}
            for s in STAGES:
                v = np.array(acc[(n["index"], s)])
                row[f"cnr_{LABEL[s]}_mean"] = v.mean()
                row[f"cnr_{LABEL[s]}_std"] = v.std(ddof=1) if len(v) > 1 else 0.0
            rows.append(row)
    return rows


def markdown(summary, changes, phantom_rows, n_images, seeds):
    L = [f"# Evaluation summary\n",
         f"Integer (_hw) pipeline, clip {cfg.CLAHE_CLIP:g}, K = {cfg.UNSHARP_K}. "
         f"{n_images} real images; each value is averaged over {len(seeds)} noise seed(s) "
         f"per image, then mean ± sample std across images.\n"]
    names = {"psnr": "PSNR (dB)", "ssim": "SSIM", "cnr": "CNR (auto flat-pair boxes)",
             "global_std": "Global std", "entropy": "Entropy (bits)"}
    for sigma in sorted({r["sigma"] for r in summary}):
        L.append(f"\n## Real images, noise sigma = {sigma:g}\n")
        L.append("| Measure | degraded | denoised | CLAHE | output |")
        L.append("|---|---|---|---|---|")
        for metric, title in names.items():
            cells = [f"{r['mean']:.3f} ± {r['std']:.3f}" for r in summary
                     if r["sigma"] == sigma and r["metric"] == metric]
            if cells:
                L.append(f"| {title} | " + " | ".join(cells) + " |")
        L.append("\n| Measure | change | mean | median | went up on |")
        L.append("|---|---|---|---|---|")
        for c in changes:
            if c["sigma"] == sigma:
                L.append(f"| {names[c['metric']]} | {c['from']} → {c['to']} | "
                         f"{c['mean_change']:+.3f} | {c['median_change']:+.3f} | "
                         f"{c['improved']}/{c['n_images']} |")
    if phantom_rows:
        L.append("\n## Phantom, ground-truth nodule CNR (mean ± std over seeds)\n")
        L.append("| sigma | nodule (contrast) | degraded | denoised | CLAHE | output |")
        L.append("|---|---|---|---|---|---|")
        for r in phantom_rows:
            cells = [f"{r[f'cnr_{s}_mean']:.3f} ± {r[f'cnr_{s}_std']:.3f}"
                     for s in ("degraded", "denoised", "CLAHE", "output")]
            L.append(f"| {r['sigma']:g} | #{r['nodule']} (+{r['contrast']}) | " + " | ".join(cells) + " |")
    L.append("\nHow to read this: PSNR/SSIM judge restoration and should rise from degraded "
             "to denoised, then fall (enhancement changes the image on purpose). "
             "Contrast claims rest on the std/entropy rows and on the per-stage CNR, "
             "read together -- see DECISIONS.md.")
    return "\n".join(L) + "\n"


def montage(tiles, cols=5, size=256):
    import cv2
    tiles = [cv2.resize(t, (size, size), interpolation=cv2.INTER_AREA) for t in tiles]
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", default=os.path.join(ROOT, "data", "raw"))
    p.add_argument("--sigmas", type=float, nargs="+", default=list(cfg.NOISE_SIGMAS_EVAL))
    p.add_argument("--seeds", type=int, default=cfg.EVAL_SEEDS)
    p.add_argument("--quick", action="store_true", help="one seed only")
    p.add_argument("--no-phantom", action="store_true")
    args = p.parse_args()
    seeds = list(range(1 if args.quick else args.seeds))
    os.makedirs(OUT, exist_ok=True)

    paths = list_images(args.images)
    summary = changes = []
    if paths:
        print(f"Track A: {len(paths)} real image(s), sigma {args.sigmas}, {len(seeds)} seed(s)")
        rows, tiles = eval_real(paths, args.sigmas, seeds)
        write_csv(os.path.join(OUT, "real_runs.csv"), rows)
        summary, changes = summarise_real(rows, args.sigmas)
        write_csv(os.path.join(OUT, "real_summary.csv"), summary + [])
        write_csv(os.path.join(OUT, "real_changes.csv"), changes)
        save_gray(os.path.join(OUT, "roi_montage.png"), montage(tiles))
    else:
        print(f"No images in {args.images} -- skipping track A.")

    phantom_rows = []
    if not args.no_phantom:
        print("Track B: phantom nodules")
        phantom_rows = eval_phantom(args.sigmas, seeds)
        write_csv(os.path.join(OUT, "phantom_nodules.csv"), phantom_rows)

    md = markdown(summary, changes, phantom_rows, len(paths), seeds)
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print("\n" + md)
    print(f"wrote {os.path.relpath(OUT)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
