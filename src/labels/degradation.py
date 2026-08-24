"""Degradation weak-label signal: population-relative chromaticity anomaly.

This is NOT a temporal self-history comparison like i_ref (section 5.4) - there
is no reliable "before" period to compare a module against (a module could
have looked this way since the very first photo on file), so a rolling-
window baseline can't detect it. Instead this compares a module/strip's own
edge-vs-center red-share chromaticity against its PEERS captured under the
same conditions (same frame, or a comparable population) - real degradation
shows up as a persistent, large, edge-concentrated red-share shift that sits
far outside what every other module shows at the same moment (validated in
practice: this exact method cleanly separated one genuinely degraded real
module, M_r3_c1, from ~4,900 others - see the PSC Characterization
degradation investigation).

This module is intentionally standalone and NOT wired into Stage 3/4's
per-module training loop - scoring "relative to peers" requires comparing
across many modules at once, a different shape of computation from the
existing per-module pipeline, and integrating it as a live weak-training
signal is future work, not assumed complete here. Use it to validate the
model's degradation branch against real data, or as an offline dataset
survey tool.
"""
from __future__ import annotations

import numpy as np

from ..photometry.reference import linearize


def edge_center_red_shift(rgb_u8: np.ndarray, valid_mask: np.ndarray, edge_frac: float = 0.15, center_frac: float = 0.3):
    """Red chromaticity share at the module's edges minus its center.

    A mild positive shift is a normal vignette-like effect present in most
    modules; a LARGE positive shift is the validated real-degradation
    signature (edge-concentrated red-up/blue-down, per the PSC Characterization
    degradation investigation). Returns None if there aren't enough valid
    pixels in either region to measure reliably.
    """
    h, w = valid_mask.shape
    left = valid_mask.copy()
    left[:, int(w * edge_frac):] = False
    right = valid_mask.copy()
    right[:, :int(w * (1 - edge_frac))] = False
    edge = left | right

    center = valid_mask.copy()
    center[:, :int(w * (0.5 - center_frac / 2))] = False
    center[:, int(w * (0.5 + center_frac / 2)):] = False

    if edge.sum() < 50 or center.sum() < 50:
        return None

    lin = linearize(rgb_u8).astype(np.float64)

    def _mean_red_share(mask):
        px = lin[mask]
        s = px.sum(axis=1)
        return float((px[:, 0] / np.clip(s, 1e-9, None)).mean())

    return _mean_red_share(edge) - _mean_red_share(center)


def population_z_scores(shifts: dict) -> dict:
    """Population-relative anomaly score: {key: red_shift} -> {key: z_score}.

    z = (this module's shift - population mean) / population std, computed
    over whatever population is passed in (e.g. all modules in one frame, or
    a whole campaign) - the more directly comparable the population (same
    frame/lighting), the more meaningful the score. None values are dropped,
    not scored. A degenerate population (std ~ 0, e.g. a single module) maps
    every key to z=0.0 rather than dividing by zero.
    """
    valid_items = {k: v for k, v in shifts.items() if v is not None}
    if not valid_items:
        return {}
    values = np.array(list(valid_items.values()), dtype=np.float64)
    mu, sigma = values.mean(), values.std()
    if sigma < 1e-9:
        return {k: 0.0 for k in valid_items}
    return {k: float((v - mu) / sigma) for k, v in valid_items.items()}
