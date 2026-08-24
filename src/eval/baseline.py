"""Stage 11 - no-ML baseline (section 11): the Stage-3 `s_weak` + cutoff
threshold. The U-Net must beat this honestly - report it either way.
"""
from __future__ import annotations

import numpy as np

from ..labels.synthetic import REFLECTION, OBSTRUCTION, UNSHADED, SHADOW
from ..labels.weak import _i_ref_map
from ..photometry.reference import linearize, luminance


def baseline_predict(
    module_rgb_u8: np.ndarray,
    valid_mask: np.ndarray,
    frame_anchor_luminance: float,
    i_ref,
    shadow_threshold: float = 0.10,
):
    """No-ML prediction: per-pixel s_weak thresholded into lit/shadow.

    This baseline has no glare concept (it is exactly the "bright => unshaded"
    naive rule the U-Net's classification head is designed to beat, section 8) -
    class_map never contains REFLECTION. i_ref may be a scalar (whole-module) or a
    per-strip array (see src.labels.weak._i_ref_map) - kept consistent with
    build_weak_label so the baseline is compared at the same reference
    granularity as whatever the model/weak labels use, not a coarser one.

    Returns (shading_map [0,1] float HxW, class_map uint8 HxW), or (None, None)
    if i_ref isn't available yet.
    """
    if i_ref is None:
        return None, None
    if np.isscalar(i_ref) and i_ref <= 0:
        return None, None

    lin = linearize(module_rgb_u8)
    Y = luminance(lin)
    i_normalized = Y / max(frame_anchor_luminance, 1e-6)
    i_ref_map = _i_ref_map(i_ref, *Y.shape)
    shading_map = np.clip(1.0 - i_normalized / np.maximum(i_ref_map, 1e-6), 0.0, 1.0)

    class_map = np.where(valid_mask, UNSHADED, OBSTRUCTION).astype(np.uint8)
    class_map[(shading_map > shadow_threshold) & valid_mask] = SHADOW
    return shading_map, class_map
