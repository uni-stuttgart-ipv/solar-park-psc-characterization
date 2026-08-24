"""Stage 3 - photometric normalization (section 5).

Three things this module exists to get right, in order:
1. Linearize BEFORE any ratio (section 5.2) - the single easiest correctness bug
   to ship in PSC Characterization. `Gamma=2.2` and `BlackLevel=0.31` mean stored pixels are
   gamma-encoded and offset; a ratio taken on encoded values is wrong by a
   power of 2.2 (a cell truly at 50% irradiance reads ~73% brightness, i.e.
   27% shading when the truth is 50% - see test_reference.py's explicit
   regression test).
2. The in-scene anchor (section 5.1) cancels the auto-exposure loop's gain decision
   per frame, using a static, constant-reflectance scene region (concrete
   wall / mounting rails) - never recorded exposure/gain, which does not
   exist (sections 1.3a and 5.1).
3. `I_ref` is per-module, rolling, and binned by sun position (section 5.4) - never
   derived from neighbouring modules (section 1.3b) and never a fixed baseline (so
   slow soiling/browning is absorbed as reference drift, not shading).

`s_weak` computed here is a weak-label source and a sanity check only - it is
never a model input (section 5.5).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..io_utils import read_json, write_json

BLACK_LEVEL_DN = 0.31 / 255.0
GAMMA = 2.2

# Rec. 709 luma weights, applied to LINEAR rgb (not gamma-encoded).
_LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722])


def linearize(pixel: np.ndarray, black_level: float = BLACK_LEVEL_DN) -> np.ndarray:
    """Undo the capture's Gamma=2.2 encoding + BlackLevel offset (section 5.2).

    Required order: dn = pixel/255 -> subtract black_level -> clip[0,1] -> **2.2.
    Operates on uint8 or float pixel arrays of any shape; returns float64 in [0,1].
    """
    dn = np.asarray(pixel, dtype=np.float64) / 255.0
    dn = np.clip(dn - black_level, 0.0, 1.0)
    return dn ** GAMMA


def encode(linear: np.ndarray, black_level: float = BLACK_LEVEL_DN) -> np.ndarray:
    """Inverse of linearize() - re-encode a linear [0,1] array to an 8-bit
    gamma+black-level-encoded frame, i.e. what the camera would have stored.

    Used by Stage 4's synthetic compositor (section 6a): shadow/glare attenuation
    is applied physically in linear space, then re-encoded so the composited
    training image matches the statistics of a real capture.
    """
    encoded = np.clip(np.clip(linear, 0.0, 1.0) ** (1.0 / GAMMA) + black_level, 0.0, 1.0)
    return np.round(encoded * 255.0).astype(np.uint8)


def luminance(linear_rgb: np.ndarray) -> np.ndarray:
    """Rec.709 luma of a linearized (...,3) RGB array."""
    return linear_rgb[..., :3] @ _LUMA_WEIGHTS


def chromaticity(linear_rgb: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Normalized (r,g,b) chromaticity of a linearized (...,3) RGB array.

    Brightness-independent by construction - the model must compare this
    against a module's own lit region, never as an absolute color (section 8).
    """
    s = linear_rgb[..., :3].sum(axis=-1, keepdims=True)
    return linear_rgb[..., :3] / (s + eps)


def estimate_frame_anchor_luminance(raw_frame_rgb: np.ndarray, roi: tuple) -> float:
    """Mean linearized luminance over the campaign's in-scene anchor ROI (section 5.1).

    roi is (y0, y1, x0, x1) pixel bounds, e.g. from
    src.campaigns.anchor_roi_px(). This value tracks the camera's
    auto-exposure gain decision for the frame - divide module signals by it.
    """
    y0, y1, x0, x1 = roi
    patch = raw_frame_rgb[y0:y1, x0:x1, :3]
    lin = linearize(patch)
    return float(luminance(lin).mean())


def normalized_module_luminance(
    module_rgb: np.ndarray, valid_mask: np.ndarray, frame_anchor_luminance: float, eps: float = 1e-6
):
    """Mean linearized luminance of a module's valid pixels, divided by the
    frame's anchor luminance - cancels the frame's auto-exposure gain,
    leaving a value comparable across frames of the same campaign.

    Returns None if valid_mask is empty.
    """
    if valid_mask.sum() == 0:
        return None
    lin = linearize(module_rgb)
    Y = luminance(lin)
    mean_Y = float(Y[valid_mask].mean())
    return mean_Y / max(frame_anchor_luminance, eps)


def normalized_strip_luminance(
    module_rgb: np.ndarray, valid_mask: np.ndarray, row_band: tuple, frame_anchor_luminance: float, eps: float = 1e-6
):
    """Same as normalized_module_luminance, restricted to one strip's y-band
    (row_band = (y0, y1), from src.matrix.grid.cell_bounds) - the per-strip
    counterpart feeding ReferenceStore's strip-level entries."""
    y0, y1 = row_band
    return normalized_module_luminance(module_rgb[y0:y1], valid_mask[y0:y1], frame_anchor_luminance, eps)


def sun_position(source_timestamp: str, site_cfg: dict) -> tuple:
    """(elevation_deg, azimuth_deg) for this timestamp at the configured site."""
    from datetime import datetime, timezone

    from astral import Observer
    from astral.sun import azimuth, elevation

    obs = Observer(latitude=site_cfg["latitude"], longitude=site_cfg["longitude"])
    ts = source_timestamp.replace("Z", "+00:00")
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return float(elevation(obs, dt)), float(azimuth(obs, dt))


def sun_bin_key(elevation_deg: float, azimuth_deg: float, elevation_bin_deg=5.0, azimuth_bin_deg=45.0) -> str:
    """Discretize sun position into a bin key for I_ref binning (section 5.4)."""
    e_bin = int(round(elevation_deg / elevation_bin_deg))
    a_bin = int(round((azimuth_deg % 360.0) / azimuth_bin_deg))
    return f"e{e_bin}_a{a_bin}"


def s_weak(i_normalized, i_ref):
    """Weak per-pixel/per-module shading estimate (section 5.5). Never a model input."""
    if i_ref is None or i_ref <= 0:
        return None
    return float(np.clip(1.0 - i_normalized / i_ref, 0.0, 1.0))


class ReferenceStore:
    """Per-module (or per-strip) rolling high-percentile unshaded-luminance
    reference (section 5.4).

    Keyed by (campaign_id, panel_id, sun_bin), optionally further split by
    `strip_row` (one entry per P1/P2/P3 strip, section 2's confirmed grid) so
    each strip's own natural brightness baseline - not just the whole
    module's - absorbs slow drift rather than being misread as shading.
    `strip_row=None` (the default throughout) keeps the original whole-module
    behavior unchanged. Rolling window (not a fixed baseline) so slow
    soiling/encapsulant browning is absorbed as reference drift rather than
    misreported as shading.
    """

    def __init__(self, rolling_window: int = 20, percentile: float = 90.0):
        self.rolling_window = rolling_window
        self.percentile = percentile
        self._data: dict = {}

    @classmethod
    def load(cls, path, rolling_window: int = 20, percentile: float = 90.0) -> "ReferenceStore":
        store = cls(rolling_window=rolling_window, percentile=percentile)
        if Path(path).exists():
            store._data = read_json(path)
        return store

    def save(self, path) -> None:
        write_json(self._data, path)

    @staticmethod
    def _key(campaign_id: str, panel_id: str, sun_bin: str, strip_row=None) -> str:
        if strip_row is None:
            return f"{campaign_id}__{panel_id}__{sun_bin}"
        return f"{campaign_id}__{panel_id}__s{strip_row}__{sun_bin}"

    def update(self, campaign_id: str, panel_id: str, sun_bin: str, sample: float, strip_row=None) -> None:
        k = self._key(campaign_id, panel_id, sun_bin, strip_row)
        hist = self._data.setdefault(k, [])
        hist.append(float(sample))
        if len(hist) > self.rolling_window:
            del hist[: len(hist) - self.rolling_window]

    def get_i_ref(self, campaign_id: str, panel_id: str, sun_bin: str, strip_row=None):
        k = self._key(campaign_id, panel_id, sun_bin, strip_row)
        hist = self._data.get(k, [])
        if not hist:
            return None
        return float(np.percentile(hist, self.percentile))

    def get_i_ref_with_fallback(
        self, campaign_id: str, panel_id: str, sun_bin: str, strip_row: int, min_history: int = 5,
    ):
        """Per-strip i_ref when that strip/sun_bin has enough history, else
        fall back to the whole-module i_ref for the same sun_bin. A 92-way
        split of the same real dataset means many strip/sun_bin bins start
        thin - this keeps weak-label coverage from silently collapsing while
        that history builds up."""
        k_strip = self._key(campaign_id, panel_id, sun_bin, strip_row)
        hist = self._data.get(k_strip, [])
        if len(hist) >= min_history:
            return float(np.percentile(hist, self.percentile))
        return self.get_i_ref(campaign_id, panel_id, sun_bin)

    def update_and_get(self, campaign_id: str, panel_id: str, sun_bin: str, sample: float) -> float:
        self.update(campaign_id, panel_id, sun_bin, sample)
        return self.get_i_ref(campaign_id, panel_id, sun_bin)
