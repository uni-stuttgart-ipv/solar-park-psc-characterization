"""Orchestration: ties the pure per-stage functions in src/ to real files on
disk (solar-park-module-level-segmentation's outputs in, data/ and results/
out). Mirrors solar-park-module-level-segmentation's cli.py/core.py split -
cli.py stays argparse-only, this module holds the actual multi-stage glue.
"""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from .campaigns import anchor_roi_px, resolve_campaign
from .gate.quality_gate import (
    ACCEPTED,
    REJECTED,
    border_touch_px,
    gate_frame,
    gate_module,
    laplacian_sharpness,
    saturation_clipped_frac,
    summarize_counts,
)
from .ingest.canonicalize import canonicalize_module, compute_row_col_vectors
from .io_utils import (
    load_mask, load_rgb, load_rgba, read_json, save_array, save_mask, save_png_gray, save_png_rgb, write_json,
)

logger = logging.getLogger(__name__)


def primary_key(campaign_id: str, stem: str, panel_id: str) -> str:
    return f"{campaign_id}__{stem}__{panel_id}"


def run_stage1_2(segmentation_root, out_root, module_type_cfg: dict, site_cfg: dict, gate_cfg: dict, limit=None) -> dict:
    """Run Stage 1 (canonicalize) + Stage 2 (gate) over every frame under
    <segmentation_root>/results/sam/module_cutouts/. Writes
    data/canonical/{accepted,review,rejected}/<key>/{rgb.png,valid_mask.png,record.json}
    under out_root. Returns the run summary (per-frame + overall counts).
    """
    segmentation_root = Path(segmentation_root)
    out_root = Path(out_root)
    cutouts_root = segmentation_root / "results" / "sam" / "module_cutouts"
    raw_root = segmentation_root / "raw" / "input_rect_rgba"

    canonical_w = module_type_cfg["canonical_width"]
    canonical_h = module_type_cfg["canonical_height"]

    frame_dirs = sorted(p for p in cutouts_root.iterdir() if p.is_dir())
    if limit:
        frame_dirs = frame_dirs[:limit]
    all_outcomes = []
    per_frame_summary = []

    for frame_dir in frame_dirs:
        stem = frame_dir.name
        instances_path = frame_dir / "instances.json"
        meta_path = frame_dir / "meta.json"
        selfcheck_path = frame_dir / "selfcheck.json"
        if not (instances_path.exists() and meta_path.exists() and selfcheck_path.exists()):
            logger.warning("skipping %s: missing instances/meta/selfcheck.json", stem)
            continue

        instances_doc = read_json(instances_path)
        meta = read_json(meta_path)
        selfcheck = read_json(selfcheck_path)
        modules = instances_doc.get("modules", [])

        raw_frame_path = raw_root / f"{stem}.png"
        raw_frame_exists = raw_frame_path.exists()

        try:
            campaign_id = resolve_campaign(instances_doc["source_timestamp"], site_cfg)
        except ValueError as exc:
            logger.warning("skipping %s: %s", stem, exc)
            continue

        meta_for_gate = dict(meta)
        meta_for_gate["modules"] = modules
        frame_result = gate_frame(meta_for_gate, selfcheck, site_cfg, gate_cfg, raw_frame_exists)

        areas = np.array([m["area_px"] for m in modules], dtype=float) if modules else np.array([])
        frame_median_area = float(np.median(areas)) if len(areas) else 0.0
        row_vec, col_vec = compute_row_col_vectors(modules)
        cutout_pad_px = int(meta.get("config", {}).get("postprocess", {}).get("cutout_pad_px", 4))

        # frame dimensions: from the raw frame if present, else fall back to the
        # negative-mask PNG (always full-frame per Module Level Segmentation's postprocess.py).
        if raw_frame_exists:
            frame_h, frame_w = load_rgba(raw_frame_path).shape[:2]
        elif modules:
            sample_neg = load_mask(frame_dir / "masks_negative" / f"{modules[0]['panel_id']}.png")
            frame_h, frame_w = sample_neg.shape
        else:
            frame_h, frame_w = None, None

        frame_outcomes = []
        for m in modules:
            panel_id = m["panel_id"]
            key = primary_key(campaign_id, stem, panel_id)

            cutout_path = frame_dir / "cutouts" / f"{panel_id}_rgba.png"
            neg_path = frame_dir / "masks_negative" / f"{panel_id}.png"
            if not (cutout_path.exists() and neg_path.exists() and frame_h is not None):
                all_outcomes.append(REJECTED)
                frame_outcomes.append(REJECTED)
                continue

            cutout_rgba = load_rgba(cutout_path)
            neg_mask_full = load_mask(neg_path)

            canon = canonicalize_module(
                cutout_rgba, neg_mask_full, m, row_vec, col_vec,
                cutout_pad_px=cutout_pad_px, frame_h=frame_h, frame_w=frame_w,
                canonical_w=canonical_w, canonical_h=canonical_h,
            )

            warped_rgb = canon["warped_rgb"]
            valid_mask = canon["valid_mask"]
            warped_pos = canon["warped_pos"]
            mask_coverage = float(valid_mask.sum()) / max(float(warped_pos.sum()), 1.0)
            gray = cv2.cvtColor(warped_rgb, cv2.COLOR_RGB2GRAY)
            sharpness = laplacian_sharpness(gray)
            sat_frac = saturation_clipped_frac(warped_rgb, valid_mask)
            b_touch = border_touch_px(m["bbox"], frame_h, frame_w)

            gate_result = gate_module(
                m, frame_median_area, canon["warp_iou"], mask_coverage, sharpness, sat_frac, b_touch, gate_cfg,
            )
            outcome = gate_result["outcome"]
            if not frame_result["frame_ok"]:
                outcome = REJECTED
                gate_result["reject_reasons"] = gate_result["reject_reasons"] + [f"frame:{r}" for r in frame_result["reasons"]]

            bucket_dir = out_root / "data" / "canonical" / outcome / key
            save_png_rgb(warped_rgb, bucket_dir / "rgb.png")
            save_mask(valid_mask, bucket_dir / "valid_mask.png")
            record = {
                "key": key, "campaign_id": campaign_id, "stem": stem, "panel_id": panel_id,
                "row": m["row"], "col": m["col"], "source_timestamp": instances_doc["source_timestamp"],
                "qc_status": outcome, "warp_method": canon["method"],
                "n_vertices_original": canon["n_vertices_original"], "warp_iou": canon["warp_iou"],
                "mask_coverage": mask_coverage, "sharpness": sharpness, "saturation_clipped_frac": sat_frac,
                "border_touch_px": b_touch, "area_px": m["area_px"], "score": m["score"],
                "low_confidence": m.get("low_confidence", False),
                "reject_reasons": gate_result["reject_reasons"], "review_reasons": gate_result["review_reasons"],
                "frame_ok": frame_result["frame_ok"], "frame_reasons": frame_result["reasons"],
            }
            write_json(record, bucket_dir / "record.json")

            all_outcomes.append(outcome)
            frame_outcomes.append(outcome)

        per_frame_summary.append({
            "stem": stem, "campaign_id": campaign_id, "frame_ok": frame_result["frame_ok"],
            "frame_reasons": frame_result["reasons"], "n_modules": len(modules),
            "counts": summarize_counts(frame_outcomes)["counts"] if frame_outcomes else {},
        })

    overall = summarize_counts(all_outcomes)
    return {"overall": overall, "frames": per_frame_summary}


def _iter_canonical_records(canonical_root, buckets=("accepted", "review")):
    for bucket in buckets:
        bucket_dir = Path(canonical_root) / bucket
        if not bucket_dir.exists():
            continue
        for module_dir in sorted(bucket_dir.iterdir()):
            record_path = module_dir / "record.json"
            if record_path.exists():
                yield module_dir, read_json(record_path)


def build_stage3_4_artifacts(
    canonical_root, segmentation_root, site_cfg: dict, out_dir, module_type_cfg: dict = None,
    rolling_window=20, percentile=90.0, clean_shading_max=0.05,
) -> dict:
    """Stage 3 (I_ref build-up) + Stage 4b prep (sections 5.4 and 6b).

    Two passes over every accepted/review canonical module:
      1. Feed each module's normalized luminance into its (campaign, panel_id,
         sun_bin) bucket in a ReferenceStore - both the whole-module bucket
         AND, when module_type_cfg is given, one bucket per P1/P2/P3 strip
         row (section 2), so each strip's own baseline brightness is tracked
         separately rather than assuming the whole module shares one baseline.
      2. With the store now populated, compute each module's own s_weak and
         split modules into `clean_keys` (Stage 4a's synthetic-source pool -
         real, accepted, provably close to unshaded) and a `weak_manifest`
         (every module with an available i_ref, for Stage 4b's weak labels).
         weak_manifest entries carry both the original scalar `i_ref`
         (whole-module, unchanged) and a new `i_ref_per_strip` list (one
         value per row, each already resolved with panel-level fallback -
         see ReferenceStore.get_i_ref_with_fallback).

    Writes reference_store.json, clean_keys.json, weak_manifest.json under
    out_dir. Returns a summary dict.
    """
    from .matrix.grid import cell_bounds
    from .photometry.reference import (
        ReferenceStore, estimate_frame_anchor_luminance, normalized_module_luminance,
        normalized_strip_luminance, s_weak, sun_bin_key, sun_position,
    )

    out_dir = Path(out_dir)
    raw_root = Path(segmentation_root) / "raw" / "input_rect_rgba"
    store = ReferenceStore(rolling_window=rolling_window, percentile=percentile)
    anchor_cache = {}
    grid_rows = module_type_cfg["grid_rows"] if module_type_cfg else None

    def _anchor_for(stem, campaign_id):
        if stem not in anchor_cache:
            raw_path = raw_root / f"{stem}.png"
            if not raw_path.exists():
                anchor_cache[stem] = None
            else:
                raw_rgb = load_rgba(raw_path)[:, :, :3]
                roi = anchor_roi_px(campaign_id, site_cfg, raw_rgb.shape[0], raw_rgb.shape[1])
                anchor_cache[stem] = estimate_frame_anchor_luminance(raw_rgb, roi)
        return anchor_cache[stem]

    entries = []
    for module_dir, record in _iter_canonical_records(canonical_root):
        anchor = _anchor_for(record["stem"], record["campaign_id"])
        if anchor is None:
            continue
        rgb = load_rgb(module_dir / "rgb.png")
        valid = load_mask(module_dir / "valid_mask.png")
        i_norm = normalized_module_luminance(rgb, valid, anchor)
        if i_norm is None:
            continue
        elev, azim = sun_position(record["source_timestamp"], site_cfg)
        sbin = sun_bin_key(elev, azim)
        store.update(record["campaign_id"], record["panel_id"], sbin, i_norm)

        row_bands = None
        if grid_rows:
            h, w = rgb.shape[:2]
            row_bands = cell_bounds(h, w, grid_rows, 1)
            for band in row_bands:
                strip_i_norm = normalized_strip_luminance(rgb, valid, (band["y0"], band["y1"]), anchor)
                if strip_i_norm is not None:
                    store.update(record["campaign_id"], record["panel_id"], sbin, strip_i_norm, strip_row=band["row"])

        entries.append({
            "module_dir": module_dir, "record": record, "anchor": anchor, "i_norm": i_norm,
            "sun_bin": sbin, "row_bands": row_bands,
        })

    clean_keys = []
    weak_manifest = []
    for e in entries:
        record = e["record"]
        i_ref = store.get_i_ref(record["campaign_id"], record["panel_id"], e["sun_bin"])
        if i_ref is None:
            continue
        shading = s_weak(e["i_norm"], i_ref)
        manifest_entry = {"key": record["key"], "i_ref": i_ref, "frame_anchor_luminance": e["anchor"]}
        if e["row_bands"] is not None:
            manifest_entry["i_ref_per_strip"] = [
                store.get_i_ref_with_fallback(record["campaign_id"], record["panel_id"], e["sun_bin"], band["row"])
                for band in e["row_bands"]
            ]
        weak_manifest.append(manifest_entry)
        if record["qc_status"] == ACCEPTED and shading is not None and shading <= clean_shading_max:
            clean_keys.append(record["key"])

    store.save(out_dir / "reference_store.json")
    write_json(clean_keys, out_dir / "clean_keys.json")
    write_json(weak_manifest, out_dir / "weak_manifest.json")

    return {
        "n_modules_seen": len(entries),
        "n_clean_keys": len(clean_keys),
        "n_weak_manifest": len(weak_manifest),
    }


def materialize_weak_samples(weak_manifest: list, canonical_root, max_samples=None) -> list:
    """Load a weak_manifest (from build_stage3_4_artifacts) into the in-memory
    sample dicts src.data.dataset.ShadingDataset expects."""
    from .labels.weak import build_weak_label

    samples = []
    for entry in weak_manifest[:max_samples] if max_samples else weak_manifest:
        try:
            from .data.dataset import load_canonical_module

            rgb, valid = load_canonical_module(entry["key"], canonical_root)
        except FileNotFoundError:
            continue
        # Prefer the per-strip reference when Stage 3-4 produced one (each strip
        # compared to its own history); fall back to the whole-module scalar
        # for older manifests or when module_type_cfg wasn't supplied.
        i_ref = entry.get("i_ref_per_strip", entry["i_ref"])
        shading, class_map = build_weak_label(rgb, valid, entry["frame_anchor_luminance"], i_ref)
        if shading is None:
            continue
        samples.append({"rgb": rgb, "valid_mask": valid, "weak_shading": shading, "weak_class": class_map})
    return samples


# QA-overlay preview grid: a DISPLAY-ONLY average-pooled summary of the real
# per-pixel prediction, sized purely for legibility - NOT a claim about a
# confirmed sub-cell count (see src.matrix.aggregate's module docstring on
# why the stored matrix is per-pixel). 8x20 keeps close to the canonical
# image's real 512x200 (2.56:1) aspect ratio (20/8 = 2.5) while staying
# legible; each preview cell averages ~640 real pixels.
_PREVIEW_GRID_ROWS = 8
_PREVIEW_GRID_COLS = 20


def _as_fraction_grid(grid_0_100: list) -> list:
    """Converts aggregate_matrix's 0-100 int|None grid to a 0.0-1.0 float|None
    grid for JSON output - display convenience only. The internal 0-100 scale
    (and _DEGRADATION_THRESHOLD's comparison against it) is untouched; this
    conversion happens only at the point of writing the human-facing JSON."""
    return [[None if v is None else round(v / 100, 2) for v in row] for row in grid_0_100]


def run_infer_aggregate_qa(
    canonical_root, checkpoint_path, model_cfg: dict, module_type_cfg: dict, out_root,
    device: str = "cpu", buckets=("accepted", "review"), limit=None,
) -> dict:
    """Stage 8 (inference) + Stage 9 (matrix output + QA overlay).

    Reports shading (relative-irradiance) and the independent degradation
    severity at NATIVE PER-PIXEL RESOLUTION, not aggregated into a sub-cell
    grid: module_type.yaml's grid_rows/grid_cols count P1/P2/P3 laser-scribe
    LINES (boundaries), not confirmed sub-cells, so there is no verified cell
    count to average into (see src.matrix.aggregate's module docstring).

    Output layout, one folder per module cutout, grouped by source frame
    (mirrors Module Level Segmentation's own module_cutouts/<stem>/ convention):

        results/<stem>/<panel_id>/
            shading_matrix.png          uint8 0-100 (255=masked), curated/masked
            shading_matrix.npy          float32 0.0-1.0 (NaN=masked), EXACT per-pixel values - for O03
            shading_map.png             uint8 0-255, raw/unmasked, same polarity as the matrix
            degradation_matrix.png      uint8 0-100 (255=masked)
            degradation_matrix.npy      float32 0.0-1.0 (NaN=masked), EXACT per-pixel values
            degradation_map.png         uint8 0-255, raw/unmasked
            qa_overlay.png              full-res heatmap + preview grid + legend
            record.json                 qc_status, timestamps, model/grid metadata, preview grid

    The two .npy files ARE the per-pixel characterization matrix in numeric
    form - shading_matrix.npy and degradation_matrix.npy are symmetric,
    both exact float32 with NaN masking, one per quantity. Neither the .png
    matrices nor record.json carry the full per-pixel array (the .png is
    quantized to 101 buckets; record.json only carries the small preview
    grid) - .npy is the one full-precision, full-resolution numeric source.

    results/manifest.json is the one run-level file (config/checkpoint
    identity + counts) - no separate run-id folder layer; traceability lives
    in record.json's model_checkpoint field and here instead, not in the path.

    The QA overlay prints numbers/gridlines directly on the heatmap (single
    image) at a legible _PREVIEW_GRID_ROWS x _PREVIEW_GRID_COLS resolution,
    computed via aggregate_matrix/aggregate_degradation_matrix directly on
    the raw prediction (real, masking-aware averaging) - never by
    re-averaging the already-encoded per-pixel PNG, whose MASKED sentinel
    would corrupt any further mean. The heatmap itself is always full
    per-pixel resolution - only the printed numbers are the coarser preview.
    """
    from .matrix.aggregate import (
        MASKED,
        aggregate_degradation_matrix,
        aggregate_matrix,
        degradation_map_raw,
        per_pixel_degradation_matrix,
        per_pixel_degradation_matrix_exact,
        per_pixel_matrix,
        per_pixel_matrix_exact,
        shading_map_raw,
    )
    from .model.infer import infer_module, load_checkpoint
    from .qa.overlay import render_qa_overlay

    model = load_checkpoint(checkpoint_path, model_cfg, device=device)
    out_root = Path(out_root)
    results_root = out_root / "results"

    logger.info("inference on %s over buckets %s ...", device, list(buckets))
    n = 0
    for module_dir, record in _iter_canonical_records(canonical_root, buckets):
        if limit and n >= limit:
            break
        if n and n % 250 == 0:
            logger.info("  ... %d modules done", n)
        rgb = load_rgb(module_dir / "rgb.png")
        valid = load_mask(module_dir / "valid_mask.png")
        result = infer_module(model, rgb, valid, device=device)
        shading_pred, class_pred, degradation_pred = result["shading_map"], result["class_map"], result["degradation_map"]

        matrix_u8 = per_pixel_matrix(shading_pred, class_pred, valid)
        matrix_exact = per_pixel_matrix_exact(shading_pred, class_pred, valid)
        map_u8 = shading_map_raw(shading_pred, class_pred, valid)
        deg_matrix_u8 = per_pixel_degradation_matrix(degradation_pred, class_pred, valid)
        deg_matrix_exact = per_pixel_degradation_matrix_exact(degradation_pred, class_pred, valid)
        deg_map_u8 = degradation_map_raw(degradation_pred)

        preview = aggregate_matrix(shading_pred, class_pred, valid, _PREVIEW_GRID_ROWS, _PREVIEW_GRID_COLS)
        deg_preview = aggregate_degradation_matrix(
            degradation_pred, class_pred, valid, _PREVIEW_GRID_ROWS, _PREVIEW_GRID_COLS,
        )

        module_dir_out = results_root / record["stem"] / record["panel_id"]

        write_json(
            {
                "key": record["key"], "stem": record["stem"], "panel_id": record["panel_id"],
                "shading_matrix_encoding": "shading_matrix.png: uint8 0-100 = relative irradiance "
                                            f"(100=unshaded), {MASKED}=masked (reflection/obstruction/out-of-module). "
                                            "shading_matrix.npy: same quantity/masking, float32 0.0-1.0, NaN=masked.",
                "degradation_matrix_encoding": "degradation_matrix.png: uint8 0-100 = severity, "
                                                f"{MASKED}=masked (obstruction/out-of-module). "
                                                "degradation_matrix.npy: same quantity/masking, float32 0.0-1.0, NaN=masked.",
                "map_encoding": "shading_map.png / degradation_map.png: uint8 0-255, RAW/UNMASKED, same "
                                 "polarity/quantity as the matrix above at finer (non-rounded) precision - "
                                 "not reliable at masked locations, use the matrix for anything masking-sensitive.",
                "preview_matrix": _as_fraction_grid(preview["matrix"]),
                "preview_degradation_matrix": _as_fraction_grid(deg_preview["matrix"]),
                "preview_note": f"DISPLAY-ONLY {_PREVIEW_GRID_ROWS}x{_PREVIEW_GRID_COLS} average-pooled summary "
                                "of the per-pixel data above (0.0-1.0 fraction, null = masked), for QA legibility "
                                "- not the stored ground truth and not a physical sub-cell claim.",
                "qc_status": record["qc_status"],
                "model_checkpoint": str(checkpoint_path), "source_timestamp": record["source_timestamp"],
                "campaign_id": record["campaign_id"],
            },
            module_dir_out / "record.json",
        )
        save_png_gray(matrix_u8, module_dir_out / "shading_matrix.png")
        save_array(matrix_exact, module_dir_out / "shading_matrix.npy")
        save_png_gray(map_u8, module_dir_out / "shading_map.png")
        save_png_gray(deg_matrix_u8, module_dir_out / "degradation_matrix.png")
        save_array(deg_matrix_exact, module_dir_out / "degradation_matrix.npy")
        save_png_gray(deg_map_u8, module_dir_out / "degradation_map.png")
        overlay = render_qa_overlay(rgb, shading_pred, preview["matrix"], degradation_matrix=deg_preview["matrix"])
        save_png_rgb(overlay, module_dir_out / "qa_overlay.png")
        n += 1

    manifest = {"n_processed": n, "checkpoint": str(checkpoint_path), "resolution": "per-pixel",
                "qa_preview_grid": [_PREVIEW_GRID_ROWS, _PREVIEW_GRID_COLS]}
    write_json(manifest, results_root / "manifest.json")
    return manifest


_EVAL_CLASS_NAMES = ["unshaded", "shadow", "reflection", "obstruction"]
_SYNTHETIC_EVAL_SEED_BASE = 999_000_000  # far outside any training seed range (train uses seed+idx, idx<=~4000)


def _synthetic_holdout_eval(model, test_clean: list, canonical_root, device, n_samples: int) -> dict:
    """Regression MAE/RMSE + classification confusion/precision/recall/F1
    against FRESH synthetic composites drawn only from the TEST split's own
    clean modules (never seen in train/val), with exact known ground truth -
    the only place in Stage 10 that can measure the regression head's actual
    accuracy, since no real module carries a numeric shading label.
    """
    from .data.dataset import load_canonical_module
    from .eval.metrics import (
        finalize_regression_error, new_confusion_matrix, new_regression_error_state,
        precision_recall_f1, update_confusion_matrix, update_regression_error,
    )
    from .labels.synthetic import OBSTRUCTION, REFLECTION, composite_random_with_degradation
    from .model.infer import infer_module

    if not test_clean:
        return {"status": "skipped - no test-split clean modules available", "mae": None, "rmse": None,
                "confusion_matrix": None, "precision_recall_f1": None, "n_samples": 0}

    cm = new_confusion_matrix(len(_EVAL_CLASS_NAMES))
    reg_state = new_regression_error_state()
    rng = np.random.default_rng(_SYNTHETIC_EVAL_SEED_BASE)

    for i in range(n_samples):
        key = test_clean[int(rng.integers(len(test_clean)))]
        try:
            rgb, valid = load_canonical_module(key, canonical_root)
        except FileNotFoundError:
            continue
        sample_rng = np.random.default_rng(_SYNTHETIC_EVAL_SEED_BASE + i)
        comp_rgb, shading_target, class_target, _degradation_target = composite_random_with_degradation(
            rgb, valid, sample_rng,
        )
        result = infer_module(model, comp_rgb, valid, device=device)

        update_confusion_matrix(cm, class_target, result["class_map"], valid)

        reg_ignore = np.isnan(shading_target)
        reg_mask = valid & ~reg_ignore & (class_target != REFLECTION) & (class_target != OBSTRUCTION)
        target_filled = np.where(reg_ignore, 0.0, shading_target)
        update_regression_error(reg_state, result["shading_map"], target_filled, reg_mask)

    return {
        "status": "ok", **finalize_regression_error(reg_state),
        "confusion_matrix": cm.tolist(), "confusion_matrix_class_order": _EVAL_CLASS_NAMES,
        "precision_recall_f1": precision_recall_f1(cm, _EVAL_CLASS_NAMES),
        "n_samples": min(n_samples, len(test_clean) * 100),  # informational only, not a hard cap
    }


def _degradation_consistency_check(model, keys: list, canonical_root, device, max_modules: int = 300) -> dict:
    """NON-AUTHORITATIVE sanity check for the degradation head - there is no
    ground-truth degradation label anywhere in this dataset (future work,
    not a settled measurement). Compares the trained head's
    mean per-module degradation output against src.labels.degradation's
    independent population-relative chromaticity z-score, via rank
    correlation. Agreement is a weak positive sign; disagreement is a real
    warning sign; neither proves either signal is correct.
    """
    from .data.dataset import load_canonical_module
    from .eval.metrics import rank_consistency
    from .labels.degradation import edge_center_red_shift, population_z_scores
    from .model.infer import infer_module

    sample_keys = keys[:max_modules]
    head_means, shifts = {}, {}
    for key in sample_keys:
        try:
            rgb, valid = load_canonical_module(key, canonical_root)
        except FileNotFoundError:
            continue
        if valid.sum() == 0:
            continue
        result = infer_module(model, rgb, valid, device=device)
        head_means[key] = float(result["degradation_map"][valid].mean())
        shifts[key] = edge_center_red_shift(rgb, valid)

    z_scores = population_z_scores(shifts)
    consistency = rank_consistency(head_means, z_scores)
    return {
        "note": "NON-AUTHORITATIVE - no ground-truth degradation label exists for this dataset. "
                "This only checks whether the trained head's per-module ranking agrees with an "
                "independent population-relative chromaticity signal, as a future-work sanity "
                "check, not a validated accuracy metric.",
        "n_modules_compared": consistency["n"],
        "rank_correlation_spearman": consistency["spearman"],
    }


def run_evaluation(
    canonical_root, checkpoint_path, model_cfg: dict, clean_keys: list, weak_manifest: list,
    splits: dict, device: str = "cpu", n_synthetic_eval_samples: int = 300,
) -> dict:
    """Stage 10/11 (section 11): false-shading rate (model vs baseline) on real
    near-unshaded modules, plus a descriptive OOD summary (no ground truth
    exists for Nov-2025 yet, so this is honestly reported as descriptive, not
    a metric against labels). Hand-annotated shadow/reflection/obstruction IoU is
    computed against data/annotated/coco_annotations.json when present
    (section 6c); reported as pending if that export doesn't exist yet.

    Also runs a held-out SYNTHETIC evaluation (regression MAE/RMSE +
    classification confusion/precision/recall/F1, exact known ground truth,
    test-split-only source modules) and a non-authoritative degradation-head
    consistency check - see _synthetic_holdout_eval / _degradation_consistency_check.
    """
    from .data.dataset import load_canonical_module
    from .eval.baseline import baseline_predict
    from .eval.metrics import false_shading_rate, hand_annotated_iou, load_roboflow_export
    from .model.infer import infer_module, load_checkpoint

    model = load_checkpoint(checkpoint_path, model_cfg, device=device)
    manifest_by_key = {m["key"]: m for m in weak_manifest}

    model_shadings, model_valids = [], []
    baseline_shadings, baseline_valids = [], []
    for key in clean_keys:
        try:
            rgb, valid = load_canonical_module(key, canonical_root)
        except FileNotFoundError:
            continue
        result = infer_module(model, rgb, valid, device=device)
        model_shadings.append(result["shading_map"])
        model_valids.append(valid)

        entry = manifest_by_key.get(key)
        if entry:
            i_ref = entry.get("i_ref_per_strip", entry["i_ref"])
            b_shading, _ = baseline_predict(rgb, valid, entry["frame_anchor_luminance"], i_ref)
            if b_shading is not None:
                baseline_shadings.append(b_shading)
                baseline_valids.append(valid)

    model_fsr = false_shading_rate(model_shadings, model_valids) if model_shadings else None
    baseline_fsr = false_shading_rate(baseline_shadings, baseline_valids) if baseline_shadings else None

    ood_records = splits.get("test_ood", [])
    ood_shadings = []
    for r in ood_records:
        try:
            rgb, valid = load_canonical_module(r["key"], canonical_root)
        except (FileNotFoundError, KeyError):
            continue
        result = infer_module(model, rgb, valid, device=device)
        if valid.sum() > 0:
            ood_shadings.append(float(result["shading_map"][valid].mean()))

    ood_summary = {
        "n_modules": len(ood_shadings),
        "mean_shading": float(np.mean(ood_shadings)) if ood_shadings else None,
        "note": "descriptive only - no ground-truth shading exists for the Nov-2025 OOD campaign",
    }

    annotated_path = Path(canonical_root).parent / "annotated" / "coco_annotations.json"
    export = load_roboflow_export(annotated_path)
    if export is None:
        hand_annotated = "pending annotation - data/annotated/coco_annotations.json not found (section 6c)"
    else:
        class_maps = {}
        for filename in export:
            key = filename[:-4] if filename.endswith(".png") else filename
            try:
                rgb, valid = load_canonical_module(key, canonical_root)
            except FileNotFoundError:
                continue
            result = infer_module(model, rgb, valid, device=device)
            class_maps[filename] = result["class_map"]
        hand_annotated = hand_annotated_iou(export, class_maps)

    # Held-out synthetic eval: TEST split's own clean modules only (never
    # used as a train/val synthetic source) - the one place regression
    # MAE/RMSE and a real confusion matrix can be measured, since real
    # modules carry no numeric shading ground truth.
    test_keys = {r["key"] for r in splits.get("test", [])}
    test_clean = [k for k in clean_keys if k in test_keys]
    synthetic_eval = _synthetic_holdout_eval(model, test_clean, canonical_root, device, n_synthetic_eval_samples)

    degradation_consistency = _degradation_consistency_check(model, clean_keys, canonical_root, device)

    return {
        "false_shading_rate_model": model_fsr,
        "false_shading_rate_baseline": baseline_fsr,
        "ood_descriptive": ood_summary,
        "hand_annotated_iou": hand_annotated,
        "synthetic_holdout_eval": synthetic_eval,
        "degradation_head_consistency_check": degradation_consistency,
    }
