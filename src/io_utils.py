"""RGBA / PNG / JSON I/O helpers. Filesystem-local only (no S3 stage in PSC Characterization)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image


def load_rgba(path) -> np.ndarray:
    """Load a PNG from a path and return an H×W×4 uint8 RGBA array."""
    img = Image.open(str(path)).convert("RGBA")
    return np.asarray(img)


def load_rgb(path) -> np.ndarray:
    """Load a PNG from a path and return an H×W×3 uint8 RGB array."""
    img = Image.open(str(path)).convert("RGB")
    return np.asarray(img)


def save_rgba(arr: np.ndarray, path) -> None:
    """Save an H×W×4 uint8 array as an RGBA PNG. Creates parent dirs."""
    _mkdir(path)
    Image.fromarray(arr.astype(np.uint8), mode="RGBA").save(str(path))


def save_png_rgb(arr: np.ndarray, path) -> None:
    """Save an H×W×3 uint8 array as an RGB PNG. Creates parent dirs."""
    _mkdir(path)
    Image.fromarray(arr.astype(np.uint8), mode="RGB").save(str(path))


def save_mask(arr: np.ndarray, path) -> None:
    """Save an H×W bool/uint8 array as an 8-bit grayscale PNG (0/255). Creates parent dirs."""
    _mkdir(path)
    out = (arr.astype(bool).astype(np.uint8) * 255)
    Image.fromarray(out, mode="L").save(str(path))


def save_png_gray(arr: np.ndarray, path) -> None:
    """Save an H×W uint8 continuous-tone array as an 8-bit grayscale PNG
    (unlike save_mask, values are kept as-is, not thresholded to 0/255)."""
    _mkdir(path)
    Image.fromarray(arr.astype(np.uint8), mode="L").save(str(path))


def save_array(arr: np.ndarray, path) -> None:
    """Save a float array (e.g. an exact, NaN-masked per-pixel matrix) as a
    .npy file - full precision, no 0-100/0-255 quantization, for numeric
    consumers (O03 correlation) that need more than a PNG's 101/256 buckets
    and an unambiguous "no value" marker (NaN)."""
    _mkdir(path)
    np.save(str(path), arr.astype(np.float32))


def load_mask(path) -> np.ndarray:
    """Load an 8-bit grayscale PNG and return an H×W bool array (>=128 -> True)."""
    arr = np.asarray(Image.open(str(path)).convert("L"))
    return arr >= 128


def write_json(obj, path) -> None:
    """Serialise obj to JSON at path (pretty-printed). Creates parent dirs."""
    _mkdir(path)
    with open(str(path), "w") as f:
        json.dump(obj, f, indent=2)


def read_json(path) -> dict:
    with open(str(path)) as f:
        return json.load(f)


def load_yaml(path) -> dict:
    import yaml
    with open(str(path)) as f:
        return yaml.safe_load(f)


def _mkdir(path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
