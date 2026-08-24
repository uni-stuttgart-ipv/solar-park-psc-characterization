"""Tests for src.gate.quality_gate - Stage 2 three-way deterministic gate."""
import numpy as np
import pytest

from src.gate.quality_gate import (
    ACCEPTED,
    REJECTED,
    REVIEW,
    border_touch_px,
    frame_geometry_consistency,
    gate_frame,
    gate_module,
    laplacian_sharpness,
    saturation_clipped_frac,
    summarize_counts,
    sun_elevation_deg,
)
from src.io_utils import load_yaml

SITE_CFG = load_yaml("configs/site.yaml")
GATE_CFG = load_yaml("configs/gate.yaml")


def make_module(row, col, area_px=200000, score=0.98, bbox=(0, 0, 400, 200)):
    return {
        "row": row, "col": col, "area_px": area_px, "score": score,
        "bbox": list(bbox), "low_confidence": False,
        "centroid": [bbox[0] + bbox[2] / 2, bbox[1] + bbox[3] / 2],
    }


# -- sun_elevation_deg ---------------------------------------------------------

def test_sun_elevation_noon_higher_than_midnight():
    noon = sun_elevation_deg("2025-11-03T11:00:00Z", SITE_CFG)
    midnight = sun_elevation_deg("2025-11-03T23:00:00Z", SITE_CFG)
    assert noon > midnight
    assert noon > 0
    assert midnight < 0


# -- frame_geometry_consistency -----------------------------------------------

def test_frame_geometry_regular_grid_ok():
    modules = [make_module(r, c, area_px=200000 + (r * 10)) for r in range(6) for c in range(2)]
    result = frame_geometry_consistency(modules, GATE_CFG)
    assert result["ok"] is True


def test_frame_geometry_irregular_area_spread_rejected():
    # Mimics the real "6x9=54 modules" nonsense-grid frame: some modules at ~1/4 area.
    modules = [make_module(r, c, area_px=200000) for r in range(6) for c in range(2)]
    for m in modules[:8]:
        m["area_px"] = 50000
    result = frame_geometry_consistency(modules, GATE_CFG)
    assert result["ok"] is False
    assert result["reason"] == "irregular_area_spread"


def test_frame_geometry_bad_aspect_ratio_rejected():
    modules = [make_module(r, c, bbox=(0, 0, 100, 100)) for r in range(3) for c in range(2)]
    result = frame_geometry_consistency(modules, GATE_CFG)
    assert result["ok"] is False
    assert result["reason"] == "bad_aspect_ratio"


def test_frame_geometry_no_modules():
    result = frame_geometry_consistency([], GATE_CFG)
    assert result["ok"] is False
    assert result["reason"] == "no_modules"


# -- gate_frame ----------------------------------------------------------------

def test_gate_frame_accepts_clean_frame():
    modules = [make_module(r, c) for r in range(6) for c in range(2)]
    meta = {"source_timestamp": "2025-11-03T11:03:05Z", "input_ok": True, "modules": modules}
    selfcheck = {"passed": True}
    result = gate_frame(meta, selfcheck, SITE_CFG, GATE_CFG, raw_rect_frame_exists=True)
    assert result["frame_ok"] is True
    assert result["reasons"] == []


def test_gate_frame_rejects_missing_raw_frame():
    modules = [make_module(r, c) for r in range(6) for c in range(2)]
    meta = {"source_timestamp": "2025-11-03T11:03:05Z", "input_ok": True, "modules": modules}
    selfcheck = {"passed": True}
    result = gate_frame(meta, selfcheck, SITE_CFG, GATE_CFG, raw_rect_frame_exists=False)
    assert result["frame_ok"] is False
    assert "raw_rect_frame_missing" in result["reasons"]


def test_gate_frame_rejects_night():
    modules = [make_module(r, c) for r in range(6) for c in range(2)]
    meta = {"source_timestamp": "2025-11-03T23:00:00Z", "input_ok": True, "modules": modules}
    selfcheck = {"passed": True}
    result = gate_frame(meta, selfcheck, SITE_CFG, GATE_CFG, raw_rect_frame_exists=True)
    assert result["frame_ok"] is False
    assert "sun_below_elevation_threshold" in result["reasons"]


def test_gate_frame_rejects_selfcheck_failure():
    modules = [make_module(r, c) for r in range(6) for c in range(2)]
    meta = {"source_timestamp": "2025-11-03T11:03:05Z", "input_ok": True, "modules": modules}
    selfcheck = {"passed": False}
    result = gate_frame(meta, selfcheck, SITE_CFG, GATE_CFG, raw_rect_frame_exists=True)
    assert result["frame_ok"] is False
    assert "selfcheck_failed" in result["reasons"]


# -- sharpness / saturation / border helpers ---------------------------------

def test_laplacian_sharpness_sharp_gt_blurry():
    import cv2
    sharp = np.zeros((100, 100), dtype=np.uint8)
    sharp[::2, :] = 255  # high-frequency stripes
    blurry = cv2.GaussianBlur(sharp, (15, 15), 0)
    assert laplacian_sharpness(sharp) > laplacian_sharpness(blurry)


def test_saturation_clipped_frac_all_midtone_is_zero():
    rgb = np.full((50, 50, 3), 128, dtype=np.uint8)
    valid = np.ones((50, 50), dtype=bool)
    assert saturation_clipped_frac(rgb, valid) == 0.0


def test_saturation_clipped_frac_blown_out():
    rgb = np.full((50, 50, 3), 255, dtype=np.uint8)
    valid = np.ones((50, 50), dtype=bool)
    assert saturation_clipped_frac(rgb, valid) == 1.0


def test_saturation_clipped_frac_no_valid_pixels():
    rgb = np.zeros((10, 10, 3), dtype=np.uint8)
    valid = np.zeros((10, 10), dtype=bool)
    assert saturation_clipped_frac(rgb, valid) == 1.0


def test_border_touch_px_center_module_far_from_edge():
    d = border_touch_px([100, 100, 50, 50], frame_h=1000, frame_w=1000)
    assert d == 100


def test_border_touch_px_touching_edge():
    d = border_touch_px([0, 100, 50, 50], frame_h=1000, frame_w=1000)
    assert d == 0


# -- gate_module three-way outcomes ------------------------------------------

GOOD_KWARGS = dict(
    frame_median_area=200000.0, warp_iou=0.98, mask_coverage=0.95,
    sharpness=50.0, sat_clipped_frac=0.0, border_touch=50,
)


def test_gate_module_accepts_clean_module():
    m = make_module(0, 0, area_px=200000, score=0.98)
    result = gate_module(m, gate_cfg=GATE_CFG, **GOOD_KWARGS)
    assert result["outcome"] == ACCEPTED
    assert result["reject_reasons"] == []
    assert result["review_reasons"] == []


def test_gate_module_rejects_catastrophic_area():
    # Mirrors the real dataset's min area_px = 3% of frame median (section 1.2).
    m = make_module(0, 0, area_px=6000, score=0.98)
    kwargs = dict(GOOD_KWARGS)
    result = gate_module(m, gate_cfg=GATE_CFG, **kwargs)
    assert result["outcome"] == REJECTED
    assert any("area_ratio_too_low" in r for r in result["reject_reasons"])


def test_gate_module_reviews_borderline_score():
    m = make_module(0, 0, area_px=200000, score=0.60)
    result = gate_module(m, gate_cfg=GATE_CFG, **GOOD_KWARGS)
    assert result["outcome"] == REVIEW
    assert any("sam_score_low" in r for r in result["review_reasons"])


def test_gate_module_rejects_very_low_score():
    # Mirrors the real dataset's min SAM score = 0.001 (section 1.2).
    m = make_module(0, 0, area_px=200000, score=0.001)
    result = gate_module(m, gate_cfg=GATE_CFG, **GOOD_KWARGS)
    assert result["outcome"] == REJECTED


def test_gate_module_low_confidence_forces_review_not_reject():
    m = make_module(0, 0, area_px=200000, score=0.98)
    m["low_confidence"] = True
    result = gate_module(m, gate_cfg=GATE_CFG, **GOOD_KWARGS)
    assert result["outcome"] == REVIEW
    assert "low_confidence_segmentation" in result["review_reasons"]


def test_gate_module_border_truncation_is_review_only():
    m = make_module(0, 0, area_px=200000, score=0.98)
    kwargs = dict(GOOD_KWARGS)
    kwargs["border_touch"] = 1
    result = gate_module(m, gate_cfg=GATE_CFG, **kwargs)
    assert result["outcome"] == REVIEW
    assert any("border_truncated" in r for r in result["review_reasons"])


def test_gate_module_bad_warp_rejected():
    m = make_module(0, 0, area_px=200000, score=0.98)
    kwargs = dict(GOOD_KWARGS)
    kwargs["warp_iou"] = 0.3
    result = gate_module(m, gate_cfg=GATE_CFG, **kwargs)
    assert result["outcome"] == REJECTED


# -- summarize_counts ---------------------------------------------------------

def test_summarize_counts():
    outcomes = [ACCEPTED] * 7 + [REVIEW] * 2 + [REJECTED]
    summary = summarize_counts(outcomes)
    assert summary["counts"] == {ACCEPTED: 7, REVIEW: 2, REJECTED: 1}
    assert summary["total"] == 10
    assert summary["pct"][ACCEPTED] == 70.0
