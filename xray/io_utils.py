"""
io_utils.py -- getting images in and out, and the synthetic degradation.

Every image in the project enters through load_gray / decode_gray, so all
downstream code can assume: shape (IMG_SIZE, IMG_SIZE), dtype uint8.
"""

import os

import cv2
import numpy as np

from xray import config as cfg


def _to_gray8(raw, size):
    """Shared conversion: any OpenCV image -> (size, size) uint8 grayscale."""
    if raw.ndim == 3:
        code = cv2.COLOR_BGRA2GRAY if raw.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        raw = cv2.cvtColor(raw, code)

    if raw.dtype == np.uint16:
        # 16-bit radiographs: stretch the image's own min..max to 0..255
        # instead of dropping the low byte.
        lo, hi = int(raw.min()), int(raw.max())
        scale = cfg.MAX_VAL / (hi - lo) if hi > lo else 0.0
        raw = np.rint((raw.astype(np.float64) - lo) * scale).astype(np.uint8)
    elif raw.dtype != np.uint8:
        raw = np.clip(raw, 0, cfg.MAX_VAL).astype(np.uint8)

    h, w = raw.shape
    # INTER_AREA when shrinking (no aliasing), INTER_CUBIC when enlarging.
    # NOTE: non-square inputs are stretched to a square (see DECISIONS.md).
    interp = cv2.INTER_AREA if (h > size or w > size) else cv2.INTER_CUBIC
    return cv2.resize(raw, (size, size), interpolation=interp).astype(np.uint8)


def load_gray(path, size=cfg.IMG_SIZE):
    """Read an image file as a (size, size) uint8 grayscale array."""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return _to_gray8(raw, size)


def decode_gray(data, size=cfg.IMG_SIZE):
    """Same as load_gray, but from in-memory bytes (used by the GUI upload)."""
    raw = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError("Could not decode the uploaded file as an image")
    return _to_gray8(raw, size)


def save_gray(path, img):
    """Write a uint8 image (gray or BGR) to disk, creating folders as needed."""
    folder = os.path.dirname(str(path))
    if folder:
        os.makedirs(folder, exist_ok=True)
    if not cv2.imwrite(str(path), img):
        raise IOError(f"Failed to write image: {path}")


def save_pgm(path, img):
    """Binary PGM (P5): the format the HLS C++ testbench reads with no library."""
    folder = os.path.dirname(str(path))
    if folder:
        os.makedirs(folder, exist_ok=True)
    h, w = img.shape
    with open(path, "wb") as f:
        f.write(b"P5\n%d %d\n255\n" % (w, h))
        f.write(np.ascontiguousarray(img, dtype=np.uint8).tobytes())


def load_pgm(path):
    """Read a binary PGM written by save_pgm (or by the C++ side)."""
    with open(path, "rb") as f:
        data = f.read()
    tokens, pos = [], 0
    while len(tokens) < 4:
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            while data[pos:pos + 1] not in (b"\n", b""):
                pos += 1
            continue
        start = pos
        while pos < len(data) and not data[pos:pos + 1].isspace():
            pos += 1
        tokens.append(data[start:pos])
    pos += 1
    if tokens[0] != b"P5":
        raise ValueError(f"{path}: not a binary PGM")
    w, h = int(tokens[1]), int(tokens[2])
    return np.frombuffer(data[pos:pos + w * h], np.uint8).reshape(h, w).copy()


def add_gaussian_noise(img, sigma=cfg.NOISE_SIGMA, seed=cfg.NOISE_SEED):
    """
    Add zero-mean Gaussian noise (std `sigma` gray levels), rounded, clipped.

    Rounded with np.rint, not truncated: truncation shrinks the delivered
    sigma (asking for 8 gave 7.62 in the weeks 1-3 code). Clipping to 0..255
    mimics a saturating ADC; in very dark or bright regions the delivered
    noise is therefore slightly below `sigma`.
    """
    if sigma <= 0:
        return img.copy()
    rng = np.random.default_rng(seed)
    noise = np.rint(rng.normal(0.0, float(sigma), img.shape)).astype(np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, cfg.MAX_VAL).astype(np.uint8)


def clamp_roi(roi, size=cfg.IMG_SIZE):
    """Push an (x, y, w, h) box fully inside the image."""
    x, y, w, h = (int(v) for v in roi)
    w, h = max(1, min(w, size)), max(1, min(h, size))
    return (max(0, min(x, size - w)), max(0, min(y, size - h)), w, h)


def crop(img, roi):
    """Extract an (x, y, w, h) region. NumPy indexing is [row=y, col=x]."""
    x, y, w, h = clamp_roi(roi, img.shape[0])
    return img[y:y + h, x:x + w]


def list_images(folder):
    """Sorted list of image files in a folder (png/jpg/bmp/tif)."""
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    if not os.path.isdir(folder):
        return []
    return sorted(os.path.join(folder, f) for f in os.listdir(folder)
                  if f.lower().endswith(exts))
