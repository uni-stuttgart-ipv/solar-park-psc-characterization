"""Tests for src.ingest.canonicalize - Stage 1 quad extraction, ordering, warp."""
import cv2
import numpy as np
import pytest

from src.ingest.canonicalize import (
    canonicalize_module,
    compute_row_col_vectors,
    crop_window_from_bbox,
    extract_quad,
    order_corners,
    warp_module,
)


def make_quad_mask(h=300, w=400, corners=None, angle_deg=8):
    """A filled, slightly rotated quadrilateral mask (simulating a keystoned module)."""
    if corners is None:
        cx, cy = w / 2, h / 2
        hw, hh = w * 0.35, h * 0.35
        base = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=np.float32)
        theta = np.radians(angle_deg)
        R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        corners = (base @ R.T) + np.array([cx, cy])
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, corners.astype(np.int32), 1)
    return mask.astype(bool), corners.astype(np.float32)


# -- extract_quad ------------------------------------------------------------

def test_extract_quad_clean_rectangle_gives_4_points():
    mask, _ = make_quad_mask()
    corners, method, n_orig = extract_quad(mask)
    assert corners.shape == (4, 2)
    assert method == "approxPolyDP"


def test_extract_quad_irregular_shape_falls_back_to_minarearect():
    # A star-ish / highly irregular polygon that approxPolyDP won't reduce to 4
    # points at any reasonable epsilon without the minAreaRect fallback kicking in.
    h, w = 200, 200
    mask = np.zeros((h, w), dtype=np.uint8)
    n = 9
    cx, cy = w / 2, h / 2
    pts = []
    for i in range(n):
        ang = 2 * np.pi * i / n
        r = 80 if i % 2 == 0 else 40
        pts.append([cx + r * np.cos(ang), cy + r * np.sin(ang)])
    pts = np.array(pts, dtype=np.int32)
    cv2.fillPoly(mask, [pts], 1)
    corners, method, n_orig = extract_quad(mask.astype(bool), eps_fracs=[0.001, 0.002])
    assert corners.shape == (4, 2)
    assert method == "minAreaRect"


def test_extract_quad_empty_mask_raises():
    mask = np.zeros((50, 50), dtype=bool)
    with pytest.raises(ValueError):
        extract_quad(mask)


# -- compute_row_col_vectors --------------------------------------------------

def test_compute_row_col_vectors_regular_grid():
    modules = []
    for r in range(3):
        for c in range(2):
            modules.append({"row": r, "col": c, "centroid": [c * 100.0, r * 50.0]})
    row_vec, col_vec = compute_row_col_vectors(modules)
    assert row_vec == pytest.approx([1.0, 0.0], abs=1e-6)
    assert col_vec == pytest.approx([0.0, 1.0], abs=1e-6)


def test_compute_row_col_vectors_single_module_falls_back_to_image_axes():
    modules = [{"row": 0, "col": 0, "centroid": [10.0, 10.0]}]
    row_vec, col_vec = compute_row_col_vectors(modules)
    assert row_vec == pytest.approx([1.0, 0.0])
    assert col_vec == pytest.approx([0.0, 1.0])


# -- order_corners ------------------------------------------------------------

def test_order_corners_consistent_across_rotation_of_input_order():
    _, corners = make_quad_mask(angle_deg=5)
    row_vec, col_vec = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    ordered_a = order_corners(corners, row_vec, col_vec)
    # Same physical quad, but input array rolled -> must resolve to the same order.
    ordered_b = order_corners(np.roll(corners, 2, axis=0), row_vec, col_vec)
    assert np.allclose(ordered_a, ordered_b, atol=1e-3)


def test_order_corners_top_left_first():
    corners = np.array([[0, 0], [100, 0], [100, 50], [0, 50]], dtype=np.float32)
    row_vec, col_vec = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    ordered = order_corners(corners, row_vec, col_vec)
    assert tuple(ordered[0]) == (0, 0)
    assert tuple(ordered[1]) == (100, 0)
    assert tuple(ordered[2]) == (100, 50)
    assert tuple(ordered[3]) == (0, 50)


# -- warp_module --------------------------------------------------------------

def test_warp_module_clean_quad_high_iou():
    h, w = 220, 300
    mask, corners = make_quad_mask(h, w, angle_deg=6)
    rgb = np.full((h, w, 3), 180, dtype=np.uint8)
    neg = np.zeros((h, w), dtype=bool)
    row_vec, col_vec = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    ordered = order_corners(corners, row_vec, col_vec)
    result = warp_module(rgb, mask, neg, ordered, canonical_w=512, canonical_h=200)
    assert result["warped_rgb"].shape == (200, 512, 3)
    assert result["warp_iou"] > 0.85
    assert result["valid_mask"].sum() > 0


def test_warp_module_negative_mask_excluded_from_valid():
    h, w = 220, 300
    mask, corners = make_quad_mask(h, w, angle_deg=0)
    rgb = np.full((h, w, 3), 180, dtype=np.uint8)
    neg = np.zeros((h, w), dtype=bool)
    neg[:, : w // 2] = True  # left half occluded
    row_vec, col_vec = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    ordered = order_corners(corners, row_vec, col_vec)
    result = warp_module(rgb, mask, neg, ordered, canonical_w=512, canonical_h=200)
    left_half_valid = result["valid_mask"][:, :256].sum()
    right_half_valid = result["valid_mask"][:, 256:].sum()
    assert left_half_valid < right_half_valid


# -- crop_window_from_bbox ----------------------------------------------------

def test_crop_window_from_bbox_matches_manual_formula():
    x1, y1, x2, y2 = crop_window_from_bbox([20, 0, 404, 435], pad=4, frame_h=1877, frame_w=1540)
    assert (x1, y1, x2, y2) == (16, 0, 428, 439)


def test_crop_window_from_bbox_clips_at_frame_edges():
    x1, y1, x2, y2 = crop_window_from_bbox([0, 0, 10, 10], pad=4, frame_h=20, frame_w=20)
    assert x1 == 0 and y1 == 0
    assert x2 == 14 and y2 == 14


# -- canonicalize_module (integration of the above) --------------------------

def test_canonicalize_module_end_to_end():
    frame_h, frame_w = 300, 400
    cutout_pad = 4
    bbox = [50, 50, 200, 150]
    x1, y1, x2, y2 = crop_window_from_bbox(bbox, cutout_pad, frame_h, frame_w)
    ch, cw = y2 - y1, x2 - x1

    local_mask, _ = make_quad_mask(ch, cw, angle_deg=4)
    cutout_rgba = np.zeros((ch, cw, 4), dtype=np.uint8)
    cutout_rgba[:, :, :3] = 150
    cutout_rgba[:, :, 3] = local_mask.astype(np.uint8) * 255

    neg_full = np.zeros((frame_h, frame_w), dtype=bool)

    module_record = {"bbox": bbox, "row": 0, "col": 0, "centroid": [150.0, 125.0]}
    row_vec, col_vec = np.array([1.0, 0.0]), np.array([0.0, 1.0])

    result = canonicalize_module(
        cutout_rgba, neg_full, module_record, row_vec, col_vec,
        cutout_pad_px=cutout_pad, frame_h=frame_h, frame_w=frame_w,
        canonical_w=512, canonical_h=200,
    )
    assert result["warped_rgb"].shape == (200, 512, 3)
    assert result["warp_iou"] > 0.5
    assert result["method"] in ("approxPolyDP", "minAreaRect")
