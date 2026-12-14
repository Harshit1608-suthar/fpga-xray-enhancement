"""
app.py -- Streamlit GUI.   Run from the project folder:   streamlit run app.py

Workflow: upload an X-ray (or tick the phantom demo), set the parameters in
the sidebar, press "Run pipeline" (under the upload box). Nothing is computed before Run, and
changing a parameter afterwards needs another Run.

Tabs
  1. CPU pipeline      timing/FPS summary, every stage, metrics table,
                       PSNR/SSIM chart, histogram, CNR boxes, zoom, timing chart
  2. Golden reference  OpenCV (_cv) vs integer (_hw), per-stage agreement table
  3. FPGA              reads results/fpga_results.json (dash = not measured yet)
  4. CPU vs FPGA       comparison table; speed-up only when both numbers exist

This file contains layout only. Calculations live in xray/ (tested).
Parameters are passed to the pipeline as arguments -- nothing global changes.
"""

import hashlib
import os

# The GUI works at the native 1024 x 1024, the size of the v3_1024 hardware build.
# (Set before the xray package is imported; run_baseline.py and the tests are unaffected.)
os.environ.setdefault("XRAY_IMG_SIZE", "1024")

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from xray import config as cfg
from xray import gui_support as gs
from xray import pipeline as pl
from xray.io_utils import add_gaussian_noise, decode_gray
from xray.metrics import agreement, stage_metrics, time_function
from xray.phantom import make_phantom, nodule_rois
from xray.roi import annotate, auto_flat_pair

st.set_page_config(page_title="FPGA Medical Image Enhancement", layout="wide")
PREVIEW_PX = 110          # width of the thumbnail next to the upload box
BASELINE_SCRIPT = "run_baseline.py" if cfg.IMG_SIZE == 512 else f"run_baseline_{cfg.IMG_SIZE}.py"
GOLDEN_DIR = "golden" if cfg.IMG_SIZE == 512 else f"golden_{cfg.IMG_SIZE}"


def stretch(fn, *args, **kwargs):
    """Call a Streamlit element full-width on both new (width='stretch') and old versions."""
    try:
        return fn(*args, width="stretch", **kwargs)
    except Exception:  # older Streamlit: TypeError or StreamlitAPIException
        return fn(*args, use_container_width=True, **kwargs)


# ---------------------------------------------------------------- cached work
@st.cache_data(show_spinner=False)
def get_phantom():
    return make_phantom(), nodule_rois()


@st.cache_data(show_spinner=False)
def get_upload(data):
    return decode_gray(data)


def run_all(clean, sigma, add_noise, clip, k, mode):
    """Everything the Run button computes: both pipelines and CPU-baseline timing."""
    params = pl.Params(clahe_clip=clip, unsharp_k=k)
    degraded = add_gaussian_noise(clean, sigma, cfg.NOISE_SEED) if add_noise else clean.copy()
    hw = pl.run_pipeline(degraded, "hw", params)
    shown = hw if mode == "hw" else pl.run_pipeline(degraded, "cv", params)
    return {"stages": shown, "hw": hw, "timing": measure(degraded, params)}


def measure(degraded, params):
    """Timing of the OpenCV (_cv) path = the CPU baseline, per stage and end to end."""
    out, cur = {}, degraded
    for name, fn in pl.stage_functions("cv", params):
        cur, out[name] = time_function(fn, cur)
    _, out["Total"] = time_function(lambda a: pl.run_pipeline(a, "cv", params), degraded)
    return out


# ------------------------------------------------------------- header + tabs
st.title("FPGA-Based Real-Time Medical Image Enhancement")
st.caption("Gaussian denoise → CLAHE contrast enhancement → unsharp masking")
tab_cpu, tab_gold, tab_fpga, tab_cmp = st.tabs(
    ["CPU pipeline", "Golden reference", "FPGA", "CPU vs FPGA"])

with tab_cpu:
    c_up, c_prev = st.columns([5, 1])      # uploader with its thumbnail beside it
    up = c_up.file_uploader("Upload a chest X-ray", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])

# ------------------------------------------------------------------- sidebar
sb = st.sidebar
sb.header("Input")
use_phantom = sb.checkbox("Use the synthetic phantom instead (demo with known nodules)", value=False)

clean = phantom_rois = None
source_name = None
if use_phantom:
    clean, phantom_rois = get_phantom()
    source_name = "synthetic phantom"
elif up is not None:
    try:
        clean = get_upload(up.getvalue())
        source_name = up.name
    except ValueError as exc:
        with tab_cpu:
            st.error(str(exc))

sb.header("Degradation")
add_noise = sb.checkbox("Add synthetic noise (gives a clean reference for PSNR/SSIM)", value=True)
sigma = sb.slider("Noise sigma (gray levels)", 2, 25, int(cfg.NOISE_SIGMA), disabled=not add_noise)

sb.header("Pipeline")
clip = sb.slider("CLAHE clip limit", 1.0, 4.0, float(cfg.CLAHE_CLIP), 0.25)
k = sb.slider("Unsharp K (amount = K/16)", 0, 16, int(cfg.UNSHARP_K), 1)
mode = sb.radio("Implementation shown", ["hw", "cv"], horizontal=True,
                format_func=lambda m: "integer golden ref (_hw)" if m == "hw" else "OpenCV (_cv)")
params = pl.Params(clahe_clip=clip, unsharp_k=k)
for note in gs.param_notes(params):
    sb.caption(note)
sb.caption(f"Fixed in hardware: {cfg.KERNEL_SIZE}x{cfg.KERNEL_SIZE} Gaussian, "
           f"{cfg.CLAHE_TILES}x{cfg.CLAHE_TILES} CLAHE tiles, {cfg.IMG_SIZE}x{cfg.IMG_SIZE} 8-bit.")

if clean is not None:
    c_prev.image(clean, caption=source_name, width=PREVIEW_PX, clamp=True)

with tab_cpu:                      # directly under the upload box
    run_clicked = st.button("▶  Run pipeline", type="primary", disabled=clean is None)

# A run is tied to the exact image and settings that produced it.
image_id = None if clean is None else hashlib.sha1(clean.tobytes()).hexdigest()
settings = (image_id, sigma, add_noise, clip, k, mode)
if run_clicked and clean is not None:
    with st.spinner("Running pipeline and measuring CPU timing..."):
        st.session_state.run = {"settings": settings, "clean": clean, "source": source_name,
                                "phantom": use_phantom, "sigma": sigma, "add_noise": add_noise,
                                "params": params, **run_all(clean, sigma, add_noise, clip, k, mode)}
run = st.session_state.get("run")
if run is not None and run["settings"][0] != image_id:
    run = None                                     # a different image is loaded: old results are void
stale = run is not None and run["settings"] != settings

# CNR boxes: chosen live (cheap), applied to the stored run
sig_roi = bg_roi = None
if run is not None:
    sb.header("CNR boxes")
    roi_modes = (["Phantom ground truth"] if run["phantom"] else []) + ["Automatic (flat pair)", "Manual"]
    roi_mode = sb.radio("Placement", roi_modes)
    if roi_mode == "Phantom ground truth":
        rois = get_phantom()[1]
        idx = sb.selectbox("Nodule", range(4), format_func=lambda i: f"#{i} (contrast +{rois[i]['contrast']})")
        sig_roi, bg_roi = rois[idx]["signal_roi"], rois[idx]["background_roi"]
    elif roi_mode.startswith("Automatic"):
        sig_roi, bg_roi, info = auto_flat_pair(run["clean"])
        if not info["meaningful"]:
            sb.warning(f"Boxes differ by only {info['clean_gap']:.1f} levels; CNR is not meaningful.")
    else:
        size = sb.number_input("Box size", 8, 128, cfg.AUTO_ROI_SIZE)
        lim = cfg.IMG_SIZE - size
        c1, c2 = sb.columns(2)
        sx = c1.number_input("Signal x", 0, lim, min(200, lim))
        sy = c2.number_input("Signal y", 0, lim, min(200, lim))
        bx = c1.number_input("Background x", 0, lim, min(300, lim))
        by = c2.number_input("Background y", 0, lim, min(200, lim))
        sig_roi = (int(sx), int(sy), int(size), int(size))
        bg_roi = (int(bx), int(by), int(size), int(size))

# =================================================================== tab 1
with tab_cpu:
    t = run["timing"] if run else None
    p = run["params"] if run else None
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("CPU time / frame", gs.fmt(t and t["Total"]["median_ms"], "{:.2f} ms"),
              help="OpenCV path, median of 20 runs after 5 warm-ups, on this computer.")
    m2.metric("Throughput", gs.fmt(t and t["Total"]["fps"], "{:.0f} FPS"))
    m3.metric("CLAHE clip", gs.fmt(p and p.clahe_clip, "{:.2f}"))
    m4.metric("Unsharp amount", gs.fmt(p and p.unsharp_amount, "{:.3f}"))

    if run is None:
        if clean is None:
            st.info("Upload a chest X-ray above, then press **Run pipeline**. "
                    f"Images are converted to {cfg.IMG_SIZE}x{cfg.IMG_SIZE} 8-bit grayscale.")
        else:
            st.info("Image loaded. Press **Run pipeline** to process it.")
    else:
        if stale:
            st.warning("Settings changed since the last run. The results below are from the "
                       "previous settings; press **Run pipeline** to update.")
        stages, clean_r = run["stages"], run["clean"]
        reference = clean_r if run["add_noise"] else None
        st.caption(f"Image: {run['source']} · noise σ = {run['sigma'] if run['add_noise'] else 'none'} · "
                   f"shown: {'integer golden reference' if run['settings'][5] == 'hw' else 'OpenCV'}")

        st.subheader("Pipeline stages")
        labels = ["Clean" if reference is not None else "Input",
                  "Degraded" if reference is not None else "Input (no noise)",
                  "1 · Denoised", "2 · CLAHE", "3 · Output"]
        imgs = [clean_r, stages["input"], stages["denoised"], stages["contrast"], stages["output"]]
        for col, lab, img in zip(st.columns(5), labels, imgs):
            stretch(col.image, img, caption=lab, clamp=True)
        st.download_button("Download stage strip (PNG)", gs.png_bytes(np.hstack(imgs)),
                           file_name="stages.png", mime="image/png")

        st.subheader("Metrics per stage")
        rows = stage_metrics(stages, reference, sig_roi, bg_roi)
        stretch(st.dataframe, gs.stage_table(rows), hide_index=True)
        st.caption("PSNR/SSIM compare with the clean image, so they judge restoration (stage 1) and "
                   "fall through CLAHE/unsharp by design; they show a dash when no noise was added. "
                   "Global std and entropy need no boxes. CNR depends on where the boxes are.")

        c_fid, c_hist = st.columns(2)      # fidelity chart and histogram side by side
        with c_fid:
            st.subheader("Fidelity to the clean image")
            if reference is None:
                st.info("Needs a clean reference: tick 'Add synthetic noise' and run again.")
            else:
                xs = [r["stage"] for r in rows]
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=xs, y=[r["psnr"] for r in rows], name="PSNR (dB)",
                                         mode="lines+markers", line=dict(color="#4fc3f7", width=3)))
                if rows[0]["ssim"] is not None:
                    fig.add_trace(go.Scatter(x=xs, y=[r["ssim"] for r in rows], name="SSIM",
                                             mode="lines+markers", yaxis="y2",
                                             line=dict(color="#7c5cff", width=3, dash="dot")))
                fig.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10),
                                  yaxis=dict(title="PSNR (dB)"),
                                  yaxis2=dict(title="SSIM", overlaying="y", side="right",
                                              showgrid=False),
                                  legend=dict(orientation="h", y=1.12))
                stretch(st.plotly_chart, fig)
                st.caption("Should peak at stage 1 (restoration), then fall: CLAHE and unsharp "
                           "change the image on purpose.")

        with c_hist:
            st.subheader("Intensity distribution")
            fig = go.Figure()
            hists = [np.bincount(stages[key].ravel(), minlength=256) for key in ("input", "output")]
            # y range from gray levels 1..254, so a spike of pure black/white pixels does not
            # flatten the rest of the curve (the spike just runs off the top)
            y_top = 1.15 * max(int(h[1:255].max()) for h in hists)
            for hist, name, line, fill in (
                    (hists[0], "Degraded" if reference is not None else "Input",
                     "#e8735a", "rgba(232, 115, 90, 0.45)"),
                    (hists[1], "Final output", "#38bdf8", "rgba(56, 189, 248, 0.35)")):
                fig.add_trace(go.Scatter(x=np.arange(256), y=hist,
                                         name=name, mode="lines", fill="tozeroy", fillcolor=fill,
                                         line=dict(color=line, width=1.6),
                                         hovertemplate="gray %{x}: %{y:,} px<extra>" + name + "</extra>"))
            fig.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10),
                              legend=dict(orientation="h", x=0, y=1.12, bgcolor="rgba(0,0,0,0)"),
                              hovermode="x unified", plot_bgcolor="rgba(0,0,0,0)")
            fig.update_xaxes(title="Gray level (0–255)", range=[0, 255], showgrid=False,
                             zeroline=False, ticks="outside", dtick=50)
            fig.update_yaxes(title="Pixel count", showgrid=True, gridcolor="rgba(148, 163, 184, 0.25)",
                             zeroline=False, range=[0, y_top])
            stretch(st.plotly_chart, fig)
            st.caption("CLAHE should visibly widen and flatten the distribution — that spread is the "
                       "contrast gain, made literal.")

        st.subheader("CNR boxes and signal-box zoom")
        factor = st.radio("Zoom", [5, 10], horizontal=True, format_func=lambda z: f"{z}×",
                          key="zoom_factor")   # area around the signal box, magnified
        z0, z1, z2 = st.columns(3)
        stretch(z0.image, annotate(stages["output"], sig_roi, bg_roi), channels="BGR",
                caption="Output with boxes: green = signal, red = background")
        stretch(z1.image, gs.zoom_around(stages["input"], sig_roi, factor), channels="BGR",
                caption=f"Input around the signal box ({factor}× zoom, green = box)")
        stretch(z2.image, gs.zoom_around(stages["output"], sig_roi, factor), channels="BGR",
                caption=f"Output around the signal box ({factor}× zoom, green = box)")

        st.subheader("Where the time goes")
        names = list(pl.STAGE_NAMES)
        bar = go.Figure(go.Bar(x=names, y=[t[n]["median_ms"] for n in names],
                               marker_color=["#4fc3f7", "#ffb74d", "#81c784"],
                               text=[f"{t[n]['median_ms']:.3f} ms" for n in names],
                               textposition="outside"))
        bar.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10),
                          yaxis_title="Time per frame (ms)")
        stretch(st.plotly_chart, bar)
        st.caption("OpenCV (_cv) path = the CPU baseline, measured when you pressed Run. The tallest "
                   "bar is the stage to pipeline hardest in Vitis HLS. The unsharp stage includes its "
                   "own Gaussian blur. Quote the timing from " + BASELINE_SCRIPT + " in the report.")

# =================================================================== tab 2
with tab_gold:
    st.subheader("OpenCV (_cv) vs integer golden reference (_hw)")
    if run is None:
        st.info("Run the pipeline in the CPU pipeline tab first.")
    else:
        st.caption("Isolated = both versions of a stage receive the same input, so the number is that "
                   "stage's own arithmetic difference. Expected: Gaussian 0, CLAHE ≤ 1, unsharp ≤ 1.")
        hw, rp = run["hw"], run["params"]
        pairs = {"Gaussian": (pl.gaussian_cv(hw["input"]), hw["denoised"]),
                 "CLAHE": (pl.clahe_cv(hw["denoised"], rp.clahe_clip), hw["contrast"]),
                 "Unsharp": (pl.unsharp_cv(hw["contrast"], rp.unsharp_k), hw["output"])}
        table = []
        for name, (a, b) in pairs.items():
            ag = agreement(a, b)
            table.append({"Stage": name, "Max |diff|": ag["max_abs_diff"],
                          "Mean |diff|": f"{ag['mean_abs_diff']:.4f}",
                          "% pixels differing": f"{ag['pct_pixels_differing']:.2f}",
                          "Verdict": "bit-exact" if ag["bit_exact"]
                          else ("rounding only" if ag["max_abs_diff"] <= 1 else "CHECK")})
        stretch(st.dataframe, table, hide_index=True)
        st.info(f"The HLS C++ (hls_v3_{cfg.IMG_SIZE}/) is checked against the _hw path by its "
                f"testbench (results/{GOLDEN_DIR}/*.pgm, written by {BASELINE_SCRIPT}).")

# =================================================================== tab 3
fpga_raw = gs.load_json(gs.FPGA_JSON)
fpga = gs.fpga_status(fpga_raw)
fpga_build = ((fpga_raw or {}).get("meta") or {}).get("build")
with tab_fpga:
    st.subheader("FPGA implementation" + (f" — {fpga_build}" if fpga_build else ""))
    if not fpga["present"]:
        st.warning("results/fpga_results.json not found. Run `python run_baseline.py` to create the "
                   "template, then fill in numbers from Vitis HLS / the board.")
    else:
        st.caption(f"Source of these numbers: {fpga['source'] or gs.DASH}")
    f1, f2, f3, f4 = st.columns(4)
    f1.metric("Time / frame", gs.fmt(fpga["ms_per_frame"], "{:.3f} ms"))
    f2.metric("Throughput", gs.fmt(fpga["fps"], "{:.0f} FPS"))
    f3.metric("Clock", gs.fmt(fpga["clock_mhz"], "{:.0f} MHz"))
    f4.metric("Max |diff| vs golden", gs.fmt(fpga["max_abs_diff"], "{:.0f}"))
    if fpga["ms_source"]:
        st.caption(f"Time / frame: {fpga['ms_source']}")
    if fpga_raw and fpga_raw.get("notes"):
        st.caption(fpga_raw["notes"])
    st.subheader(f"Resource utilisation — {cfg.BOARD_NAME}")
    for name, total in cfg.BOARD_TOTALS.items():
        used = fpga["resources"][name]
        if used is None:
            st.progress(0.0, text=f"{name}: {gs.DASH} / {total:,} (not synthesised yet)")
        else:
            st.progress(min(1.0, used / total), text=f"{name}: {used:,} / {total:,} ({100 * used / total:.1f}%)")

# =================================================================== tab 4
cpu = gs.baseline_status(gs.load_json(gs.BASELINE_JSON))
with tab_cmp:
    st.subheader("CPU vs FPGA")
    if not cpu["present"]:
        st.warning(f"No CPU baseline at {cfg.IMG_SIZE}x{cfg.IMG_SIZE} yet: run "
                   f"`python {BASELINE_SCRIPT} --image data/raw/nih_01.png`.")
    else:
        st.caption(f"CPU: OpenCV path, median end-to-end, {cfg.IMG_SIZE}x{cfg.IMG_SIZE}, from {BASELINE_SCRIPT} "
                   f"({cpu['source']}, {cpu['timestamp']}).")
    sp = gs.speedup(cpu["ms_per_frame"], fpga["ms_per_frame"])
    arm_sp = gs.speedup(fpga["arm_ms_per_frame"], fpga["ms_per_frame"])
    stretch(st.dataframe, [
        {"Quantity": "Time per frame (ms)", "CPU (laptop)": gs.fmt(cpu["ms_per_frame"]),
         "PYNQ ARM": gs.fmt(fpga["arm_ms_per_frame"]), "FPGA": gs.fmt(fpga["ms_per_frame"])},
        {"Quantity": "Throughput (FPS)", "CPU (laptop)": gs.fmt(cpu["fps"], "{:.0f}"),
         "PYNQ ARM": gs.fmt(None if not fpga["arm_ms_per_frame"] else 1000 / fpga["arm_ms_per_frame"], "{:.0f}"),
         "FPGA": gs.fmt(fpga["fps"], "{:.0f}")},
        {"Quantity": "Speed-up of FPGA", "CPU (laptop)": gs.fmt(sp, "{:.2f}×"),
         "PYNQ ARM": gs.fmt(arm_sp, "{:.2f}×"), "FPGA": "1×"},
    ], hide_index=True)
    st.caption("Image quality on the FPGA is identical to the _hw path by construction once the board "
               "output matches the golden file (max |diff| = 0), so the quality table is in tab 1 and "
               "results/eval/summary.md. An HLS latency estimate excludes DMA transfer time; a board "
               "measurement includes it — the FPGA tab says which one is shown.")
