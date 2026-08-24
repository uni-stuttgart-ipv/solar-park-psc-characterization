"""Stage 4b - weak labels from Stage 3's s_weak (section 6b). Secondary supervision,
low loss weight, real accepted modules only. Never trained-on data's substitute
for the synthetic primary supervision (section 6a) or the hand-annotated eval set (section 6c).
"""
from __future__ import annotations

import numpy as np

from ..photometry.reference import linearize, luminance
from ..labels.synthetic import OBSTRUCTION, UNSHADED, SHADOW


def _i_ref_map(i_ref, h: int, w: int) -> np.ndarray:
    """Broadcast i_ref to an (h, w) array: a scalar applies uniformly (the
    original whole-module behavior); a per-strip array (one value per
    P1/P2/P3 row, section 2) applies each strip's own reference to its own rows."""
    if np.isscalar(i_ref):
        return np.full((h, w), float(i_ref))

    from ..matrix.grid import cell_bounds

    i_ref_arr = np.asarray(i_ref, dtype=np.float64)
    out = np.empty((h, w), dtype=np.float64)
    for band in cell_bounds(h, w, len(i_ref_arr), 1):
        out[band["y0"]:band["y1"], :] = i_ref_arr[band["row"]]
    return out


def build_weak_label(
    module_rgb_u8: np.ndarray,
    valid_mask: np.ndarray,
    frame_anchor_luminance: float,
    i_ref,
    shadow_threshold: float = 0.03,
):
    """Per-pixel weak shading estimate from a real (non-synthetic) module.

    i_ref may be a scalar (whole-module reference) or a per-strip array (one
    value per P1/P2/P3 row) - see _i_ref_map.

    Returns (weak_shading [0,1] float HxW or None, class_map uint8 HxW or None).
    Returns (None, None) when i_ref is not yet available (module hasn't
    accumulated enough history in its sun-position bin yet) - callers must
    skip this module for weak supervision in that case, not substitute a
    fabricated reference.
    """
    if i_ref is None:
        return None, None
    if np.isscalar(i_ref) and i_ref <= 0:
        return None, None

    lin = linearize(module_rgb_u8)
    Y = luminance(lin)
    i_normalized = Y / max(frame_anchor_luminance, 1e-6)
    i_ref_map = _i_ref_map(i_ref, *Y.shape)
    weak_shading = np.clip(1.0 - i_normalized / np.maximum(i_ref_map, 1e-6), 0.0, 1.0)

    class_map = np.where(valid_mask, UNSHADED, OBSTRUCTION).astype(np.uint8)
    class_map[(weak_shading > shadow_threshold) & valid_mask] = SHADOW
    weak_shading = np.where(valid_mask, weak_shading, 0.0)
    return weak_shading, class_map
