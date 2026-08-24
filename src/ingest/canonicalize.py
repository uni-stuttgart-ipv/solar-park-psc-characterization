"""Stage 1 - Ingest & canonicalize (section 3): the bridge from Module Level
Segmentation to PSC Characterization.

Module Level Segmentation's cutouts are axis-aligned bbox crops; the module
inside is still rotated/keystoned. A grid matrix cannot be defined on a bbox
crop, so this stage warps every module onto a geometrically identical
canonical canvas.

Coordinate-space note (verified against real output, not assumed): the
`masks_positive/`, `masks_negative/` PNGs and the `polygon` field in
instances.json are all in FULL-FRAME pixel coordinates, while the
`cutouts/*_rgba.png` file is bbox-cropped with `cutout_pad_px` padding
(see solar-park-module-level-segmentation/module_level_segmentation/postprocess.py). The
cutout's own alpha channel is exactly the cropped positive mask (both
derive from the same SAM mask array),
so no separate crop of masks_positive is strictly required for the positive
mask - but masks_negative/ is only available full-frame and must be cropped
with the same window to align with the cutout.
"""
from __future__ import annotations

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Canonical destination-corner order this module produces and expects:
# [top_left, top_right, bottom_right, bottom_left] in the array's own
# row/col-aligned basis (see order_corners_).


def crop_window_from_bbox(bbox, pad: int, frame_h: int, frame_w: int):
    """Return (x1, y1, x2, y2) matching solar-park-module-level-segmentation's postprocess.py cutout crop.

    bbox is [x, y, w, h] (the tight mask bbox, instances.json's 'bbox' field).
    """
    bx, by, bw, bh = bbox
    x1 = max(0, bx - pad)
    y1 = max(0, by - pad)
    x2 = min(frame_w, bx + bw + pad)
    y2 = min(frame_h, by + bh + pad)
    return x1, y1, x2, y2


def compute_row_col_vectors(frame_modules: list) -> tuple:
    """Estimate the array's dominant (row_vec, col_vec) direction in image space.

    row_vec: average image-space direction of increasing `col` (module width axis).
    col_vec: average image-space direction of increasing `row` (module height axis).
    Falls back to image axes when the frame doesn't have enough neighbouring
    modules to estimate a direction (e.g. a single-module frame).

    This is what lets corner ordering agree across neighbouring modules in the
    same frame (section 3.3) rather than each module resolving its own corners
    in isolation.
    """
    by_rc = {(m["row"], m["col"]): np.asarray(m["centroid"], dtype=float) for m in frame_modules}

    row_deltas = []
    col_deltas = []
    for (r, c), centroid in by_rc.items():
        if (r, c + 1) in by_rc:
            row_deltas.append(by_rc[(r, c + 1)] - centroid)
        if (r + 1, c) in by_rc:
            col_deltas.append(by_rc[(r + 1, c)] - centroid)

    if row_deltas:
        row_vec = np.mean(row_deltas, axis=0)
    else:
        row_vec = np.array([1.0, 0.0])
    if col_deltas:
        col_vec = np.mean(col_deltas, axis=0)
    else:
        col_vec = np.array([0.0, 1.0])

    row_norm = np.linalg.norm(row_vec)
    col_norm = np.linalg.norm(col_vec)
    row_vec = row_vec / row_norm if row_norm > 1e-6 else np.array([1.0, 0.0])
    col_vec = col_vec / col_norm if col_norm > 1e-6 else np.array([0.0, 1.0])
    return row_vec, col_vec


def extract_quad(pos_mask: np.ndarray, eps_fracs=None):
    """Fit a 4-point quadrilateral to a binary mask (section 3.2).

    Tries cv2.approxPolyDP over a range of epsilon fractions (of the contour's
    arc length) searching for one that converges to exactly 4 vertices. Falls
    back to cv2.minAreaRect (always 4 points) when no epsilon converges - this
    is required because ~22% of Module Level Segmentation polygons are not
    quadrilaterals (section 1.2).

    Returns (corners [4,2] float32, method: 'approxPolyDP'|'minAreaRect',
    n_vertices_original: int).
    """
    if eps_fracs is None:
        eps_fracs = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.18]

    mask_u8 = (pos_mask.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("extract_quad: empty mask, no contour found")
    cnt = max(contours, key=cv2.contourArea)
    n_vertices_original = int(len(cnt))
    arclen = cv2.arcLength(cnt, True)

    for frac in eps_fracs:
        approx = cv2.approxPolyDP(cnt, frac * arclen, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32), "approxPolyDP", n_vertices_original

    rect = cv2.minAreaRect(cnt)
    box = cv2.boxPoints(rect).astype(np.float32)
    return box, "minAreaRect", n_vertices_original


def order_corners(corners: np.ndarray, row_vec: np.ndarray, col_vec: np.ndarray) -> np.ndarray:
    """Deterministically order 4 corners as [top_left, top_right, bottom_right,
    bottom_left] in the array's own (row_vec, col_vec) basis (section 3.3).

    Projects each corner onto the row/col basis around the quad centroid, sorts
    by angle (fixes the cyclic/reflection ambiguity), then rotates the cycle so
    the corner nearest "top-left" in that basis comes first (fixes the
    remaining 4-fold rotational ambiguity) - the same row_vec/col_vec is used
    for every module in a frame, so all modules resolve consistently.
    """
    centroid = corners.mean(axis=0)
    rel = corners - centroid
    u = rel @ row_vec
    v = rel @ col_vec
    angles = np.arctan2(v, u)
    order = np.argsort(angles)
    pts = corners[order]
    scores = (u[order] + v[order])
    start = int(np.argmin(scores))
    pts = np.roll(pts, -start, axis=0)
    return pts


def warp_module(
    rgb: np.ndarray,
    pos_mask: np.ndarray,
    neg_mask: np.ndarray,
    corners: np.ndarray,
    canonical_w: int,
    canonical_h: int,
):
    """Homography-warp RGB + positive/negative masks to the canonical canvas.

    Returns dict: warped_rgb (H,W,3 uint8), warped_pos (H,W bool),
    warped_neg (H,W bool), valid_mask (H,W bool), warp_iou (float).
    """
    dst = np.array(
        [[0, 0], [canonical_w - 1, 0], [canonical_w - 1, canonical_h - 1], [0, canonical_h - 1]],
        dtype=np.float32,
    )
    H = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)

    warped_rgb = cv2.warpPerspective(
        rgb, H, (canonical_w, canonical_h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0)
    )
    warped_pos = cv2.warpPerspective(
        pos_mask.astype(np.uint8), H, (canonical_w, canonical_h),
        flags=cv2.INTER_NEAREST, borderValue=0,
    ).astype(bool)
    warped_neg = cv2.warpPerspective(
        neg_mask.astype(np.uint8), H, (canonical_w, canonical_h),
        flags=cv2.INTER_NEAREST, borderValue=0,
    ).astype(bool)

    valid_mask = warped_pos & ~warped_neg

    # Warp-quality check (section 3.6): IoU between the warped positive mask and
    # the full canonical rectangle. A clean warp should nearly fill the
    # rectangle; a bad quad fit leaves gaps or spills, lowering this fraction.
    full = np.ones_like(warped_pos, dtype=bool)
    inter = np.logical_and(warped_pos, full).sum()
    union = np.logical_or(warped_pos, full).sum()
    warp_iou = float(inter) / float(union) if union > 0 else 0.0

    return {
        "warped_rgb": warped_rgb,
        "warped_pos": warped_pos,
        "warped_neg": warped_neg,
        "valid_mask": valid_mask,
        "warp_iou": warp_iou,
    }


def canonicalize_module(
    cutout_rgba: np.ndarray,
    neg_mask_full: np.ndarray,
    module_record: dict,
    row_vec: np.ndarray,
    col_vec: np.ndarray,
    cutout_pad_px: int,
    frame_h: int,
    frame_w: int,
    canonical_w: int,
    canonical_h: int,
) -> dict:
    """Canonicalize one module. Pure function - no file I/O, no gate decision.

    Args:
        cutout_rgba:    the bbox-cropped RGBA cutout (alpha = positive mask, local coords).
        neg_mask_full:  full-frame negative mask (needs cropping to align).
        module_record:  this module's dict from instances.json['modules'].
        row_vec, col_vec: from compute_row_col_vectors() for this frame.
        cutout_pad_px:  from this frame's meta.json config.postprocess.cutout_pad_px.
        frame_h, frame_w: full rectified frame dimensions.

    Returns a dict with the warped arrays/metrics from warp_module(), plus
    'method', 'n_vertices_original', 'corners' (local-to-cutout float32 [4,2]).
    """
    rgb = cutout_rgba[:, :, :3]
    pos_mask_local = cutout_rgba[:, :, 3] >= 128

    x1, y1, x2, y2 = crop_window_from_bbox(module_record["bbox"], cutout_pad_px, frame_h, frame_w)
    neg_mask_local = neg_mask_full[y1:y2, x1:x2]
    if neg_mask_local.shape != pos_mask_local.shape:
        # Defensive resize for any off-by-one rounding; should not trigger in practice.
        neg_mask_local = cv2.resize(
            neg_mask_local.astype(np.uint8),
            (pos_mask_local.shape[1], pos_mask_local.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)

    corners, method, n_vertices_original = extract_quad(pos_mask_local)
    ordered = order_corners(corners, row_vec, col_vec)

    result = warp_module(rgb, pos_mask_local, neg_mask_local, ordered, canonical_w, canonical_h)
    result["method"] = method
    result["n_vertices_original"] = n_vertices_original
    result["corners"] = ordered
    return result
