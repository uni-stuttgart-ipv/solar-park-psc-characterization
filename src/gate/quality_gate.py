"""Stage 2 - quality gate (section 4): deterministic, three-way, array-agnostic.

Array-agnostic means: do NOT allow-list array grids (a column can be removed
between capture sessions). Instead check that modules are mutually consistent
*within their own frame* - this still rejects Module Level Segmentation's
known grid-detection failures (measured: frames with grid shapes
(4,3),(5,3),(8,4),(6,8),(6,9) - all already carry Module Level Segmentation's
own `low_confidence: true`, reused here as one signal,
not a substitute for the independent checks below) without hard-coding how
many modules an array should have.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone

import numpy as np

logger = logging.getLogger(__name__)

ACCEPTED = "accepted"
REVIEW = "review"
REJECTED = "rejected"


# -- frame level (section 4 table, row "Frame") --------------------------------

def sun_elevation_deg(source_timestamp: str, site_cfg: dict) -> float:
    from astral import Observer
    from astral.sun import elevation

    obs = Observer(latitude=site_cfg["latitude"], longitude=site_cfg["longitude"])
    ts = source_timestamp.replace("Z", "+00:00")
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return float(elevation(obs, dt))


def frame_geometry_consistency(modules: list, gate_cfg: dict) -> dict:
    """Independent, array-agnostic geometric-consistency check (section 4).

    Uses each module's own bbox aspect ratio and the frame's own area_px
    spread - never a hard-coded module count or grid shape.
    """
    fcfg = gate_cfg["frame"]
    if not modules:
        return {"ok": False, "reason": "no_modules", "aspect_ratio_median": None, "area_iqr_ratio": None}

    aspects = []
    areas = []
    for m in modules:
        bw, bh = m["bbox"][2], m["bbox"][3]
        if bh > 0:
            aspects.append(max(bw, bh) / min(bw, bh))
        areas.append(m["area_px"])

    aspect_median = float(np.median(aspects)) if aspects else None
    expected = fcfg["aspect_ratio_expected"]
    tol = fcfg["aspect_ratio_tolerance_frac"]
    aspect_ok = (
        aspect_median is not None
        and (expected * (1 - tol)) <= aspect_median <= (expected * (1 + tol))
    )

    areas_arr = np.asarray(areas, dtype=float)
    median_area = float(np.median(areas_arr)) if len(areas_arr) else 0.0
    if median_area > 0 and len(areas_arr) >= 2:
        p25, p75 = np.percentile(areas_arr, [25, 75])
        area_iqr_ratio = float((p75 - p25) / median_area)
    else:
        area_iqr_ratio = 0.0
    area_ok = area_iqr_ratio <= fcfg["area_iqr_over_median_max"]

    ok = bool(aspect_ok and area_ok)
    reason = None if ok else ("bad_aspect_ratio" if not aspect_ok else "irregular_area_spread")
    return {
        "ok": ok,
        "reason": reason,
        "aspect_ratio_median": aspect_median,
        "area_iqr_ratio": area_iqr_ratio,
    }


def gate_frame(
    meta: dict,
    selfcheck: dict,
    site_cfg: dict,
    gate_cfg: dict,
    raw_rect_frame_exists: bool,
) -> dict:
    """Frame-level gate. Returns dict(frame_ok, reasons, sun_elevation_deg, geometry)."""
    fcfg = gate_cfg["frame"]
    reasons = []

    if fcfg.get("require_input_ok", True) and not meta.get("input_ok", False):
        reasons.append("input_not_ok")
    if fcfg.get("require_selfcheck_passed", True) and not selfcheck.get("passed", False):
        reasons.append("selfcheck_failed")
    if fcfg.get("require_raw_rect_frame", True) and not raw_rect_frame_exists:
        reasons.append("raw_rect_frame_missing")

    try:
        elev = sun_elevation_deg(meta["source_timestamp"], site_cfg)
    except Exception as exc:
        logger.warning("sun_elevation_deg failed for %s: %s", meta.get("image_stem"), exc)
        elev = None
    if elev is None or elev < fcfg["sun_elevation_min_deg"]:
        reasons.append("sun_below_elevation_threshold")

    geometry = frame_geometry_consistency(meta.get("modules", []), gate_cfg)
    if not geometry["ok"]:
        reasons.append(f"geometric_inconsistency:{geometry['reason']}")

    return {
        "frame_ok": len(reasons) == 0,
        "reasons": reasons,
        "sun_elevation_deg": elev,
        "geometry": geometry,
    }


# -- module level (section 4 table, row "Module") ------------------------------

def laplacian_sharpness(gray: np.ndarray) -> float:
    import cv2
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def saturation_clipped_frac(rgb: np.ndarray, valid: np.ndarray) -> float:
    if valid.sum() == 0:
        return 1.0
    gray = rgb.astype(np.int32).max(axis=2)
    clipped = ((gray <= 1) | (gray >= 254)) & valid
    return float(clipped.sum()) / float(valid.sum())


def border_touch_px(bbox: list, frame_h: int, frame_w: int) -> int:
    """Min distance in px from the module's bbox to the nearest frame edge."""
    x, y, w, h = bbox
    return int(min(x, y, frame_w - (x + w), frame_h - (y + h)))


def gate_module(
    module_record: dict,
    frame_median_area: float,
    warp_iou: float,
    mask_coverage: float,
    sharpness: float,
    sat_clipped_frac: float,
    border_touch: int,
    gate_cfg: dict,
) -> dict:
    """Module-level three-way gate. Returns dict(outcome, reasons)."""
    mcfg = gate_cfg["module"]
    reject_reasons = []
    review_reasons = []

    area_ratio = (module_record["area_px"] / frame_median_area) if frame_median_area > 0 else 0.0
    if area_ratio < mcfg["area_ratio_reject_below"]:
        reject_reasons.append(f"area_ratio_too_low:{area_ratio:.4f}")
    elif area_ratio < mcfg["area_ratio_review_below"]:
        review_reasons.append(f"area_ratio_low:{area_ratio:.4f}")

    score = module_record.get("score", 0.0)
    if score < mcfg["sam_score_reject_below"]:
        reject_reasons.append(f"sam_score_too_low:{score:.4f}")
    elif score < mcfg["sam_score_review_below"]:
        review_reasons.append(f"sam_score_low:{score:.4f}")

    if warp_iou < mcfg["warp_iou_reject_below"]:
        reject_reasons.append(f"warp_iou_too_low:{warp_iou:.4f}")
    elif warp_iou < mcfg["warp_iou_review_below"]:
        review_reasons.append(f"warp_iou_low:{warp_iou:.4f}")

    if mask_coverage < mcfg["mask_coverage_min_review"]:
        reject_reasons.append(f"mask_coverage_too_low:{mask_coverage:.4f}")
    elif mask_coverage < mcfg["mask_coverage_min_accept"]:
        review_reasons.append(f"mask_coverage_low:{mask_coverage:.4f}")

    if sharpness < mcfg["laplacian_sharpness_reject_below"]:
        reject_reasons.append(f"too_blurry:{sharpness:.2f}")
    elif sharpness < mcfg["laplacian_sharpness_review_below"]:
        review_reasons.append(f"blurry:{sharpness:.2f}")

    if sat_clipped_frac > mcfg["saturation_clipped_frac_max"]:
        reject_reasons.append(f"too_saturated:{sat_clipped_frac:.4f}")
    elif sat_clipped_frac > mcfg["saturation_clipped_frac_review"]:
        review_reasons.append(f"saturated:{sat_clipped_frac:.4f}")

    if border_touch <= mcfg["border_touch_max_px"]:
        review_reasons.append(f"border_truncated:{border_touch}px")

    if module_record.get("low_confidence", False):
        review_reasons.append("low_confidence_segmentation")

    if reject_reasons:
        outcome = REJECTED
    elif review_reasons:
        outcome = REVIEW
    else:
        outcome = ACCEPTED

    return {"outcome": outcome, "reject_reasons": reject_reasons, "review_reasons": review_reasons}


def summarize_counts(outcomes: list) -> dict:
    """Emit the accept/review/reject counts table (section 4)."""
    counts = {ACCEPTED: 0, REVIEW: 0, REJECTED: 0}
    for o in outcomes:
        counts[o] = counts.get(o, 0) + 1
    total = sum(counts.values())
    return {
        "counts": counts,
        "total": total,
        "pct": {k: (round(100.0 * v / total, 2) if total else 0.0) for k, v in counts.items()},
    }
