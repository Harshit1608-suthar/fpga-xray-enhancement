"""
config.py -- every fixed constant of the project, in one place.

Rule: if a number changes what the hardware computes, it lives here and
nowhere else. `export_hls_header.py` copies these values into
hls_v1_512/xray_config.h, so the Python golden reference and the C++ design cannot
silently disagree. After changing anything in the "pipeline" sections, run:

    python export_hls_header.py
    python run_baseline.py          (regenerates results/golden/*.pgm)
    cd hls && make test

The reasons behind each value are recorded in DECISIONS.md.
"""

# ---------------------------------------------------------------- image format
import os as _os
# Default 512. Set the environment variable XRAY_IMG_SIZE=1024 to build the
# native-resolution variant (the NIH images are 1024 x 1024). Only these two
# sizes are supported: both give power-of-two CLAHE tiles (128 or 256).
IMG_SIZE = int(_os.environ.get("XRAY_IMG_SIZE", "512"))
if IMG_SIZE not in (512, 1024):
    raise ValueError(f"XRAY_IMG_SIZE must be 512 or 1024, got {IMG_SIZE}")
BIT_DEPTH = 8
MAX_VAL = (1 << BIT_DEPTH) - 1      # 255

# ------------------------------------------------------- stage 1: Gaussian 5x5
# Outer product of [1 4 6 4 1]. Weights sum to 256 = 2^8, so the normalising
# divide is (acc + 128) >> 8. Worst-case accumulator 255 * 256 = 65280 (16 bits).
GAUSS_KERNEL = [
    [1,  4,  6,  4, 1],
    [4, 16, 24, 16, 4],
    [6, 24, 36, 24, 6],
    [4, 16, 24, 16, 4],
    [1,  4,  6,  4, 1],
]
KERNEL_SIZE = 5
KERNEL_RADIUS = KERNEL_SIZE // 2    # 2
GAUSS_SUM = 256
GAUSS_SHIFT = 8

# ------------------------------------------------------------ stage 2: CLAHE
CLAHE_TILES = 4                                 # 4 x 4 grid
CLAHE_BINS = 256
CLAHE_TILE_SIZE = IMG_SIZE // CLAHE_TILES       # 128 (power of two -> shifts)
CLAHE_TILE_PIXELS = CLAHE_TILE_SIZE ** 2        # 16384 = 2^14

# Clip limit stored ONCE, as an exact fraction (OpenCV convention: a multiple
# of the mean bin height). Everything else is derived from these two numbers.
CLAHE_CLIP_NUM = 2
CLAHE_CLIP_DEN = 1
CLAHE_CLIP = CLAHE_CLIP_NUM / CLAHE_CLIP_DEN                     # 2.0, for OpenCV
CLAHE_CLIP_HEIGHT = (CLAHE_CLIP_NUM * CLAHE_TILE_PIXELS) // (CLAHE_CLIP_DEN * CLAHE_BINS)  # 128

# Bilinear blend between tile LUTs in fixed point. Weight resolution equals
# the tile size, so every weight is exact.
CLAHE_W_SHIFT = CLAHE_TILE_SIZE.bit_length() - 1  # log2(tile size): 7 at 512, 8 at 1024
CLAHE_W_ONE = 1 << CLAHE_W_SHIFT                # 128 == weight 1.0

# ----------------------------------------------------------- stage 3: unsharp
# out = orig + ((K * (orig - blurred) + 2^(SHIFT-1)) >> SHIFT)
# K = 8, SHIFT = 4 -> amount 0.5, and (8d + 8) >> 4 == (d + 1) >> 1, so the
# hardware needs no multiplier. (Progress report weeks 1-3 used K = 6.)
UNSHARP_K = 8
UNSHARP_SHIFT = 4
UNSHARP_DEN = 1 << UNSHARP_SHIFT                # 16

# ------------------------------------------------------- evaluation conditions
# Noise is a TEST CONDITION, not a design parameter. sigma = 8 matches the
# weeks 1-3 progress report; evaluate.py also runs sigma = 12.
NOISE_SIGMA = 8
NOISE_SIGMAS_EVAL = (8, 12)
NOISE_SEED = 42                     # fixed seed -> reproducible single runs
EVAL_SEEDS = 5                      # evaluate.py averages over seeds 0..4

TIMING_WARMUP = 5
TIMING_REPEATS = 20

# ------------------------------------------------------------------ CNR boxes
# Real images: automatic "two flat patches" rule (xray/roi.py, auto_flat_pair),
# decided on the CLEAN image only, then fixed for every stage.
AUTO_ROI_SIZE = 50
AUTO_ROI_STRIDE = 8
AUTO_ROI_MARGIN = 0.125             # ignore the outer 12.5% of the frame
AUTO_ROI_MIN_MEAN = 30              # reject boxes on black background
AUTO_ROI_MAX_MEAN = 235             # reject boxes on bright labels / markers
AUTO_ROI_FLAT_PERCENTILE = 50       # candidates = flattest 50% of boxes
AUTO_ROI_MIN_GAP = 10               # flag images whose two boxes differ < 10 levels

# Phantom: ground-truth boxes on the known nodules (xray/phantom.py).
PHANTOM_ROI_SIZE = 16

# ---------------------------------------------------------------- target board
BOARD_NAME = "PYNQ-Z2 (Zynq XC7Z020-1CLG400C)"
BOARD_TOTALS = {"LUT": 53200, "FF": 106400, "DSP": 220, "BRAM_18K": 280}
