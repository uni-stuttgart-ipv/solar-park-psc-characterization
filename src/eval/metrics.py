"""Stage 10/11 - evaluation (section 11).

- Shadow/reflection/obstruction IoU, precision/recall/F1, and a pixel-level
  confusion matrix against the hand-annotated set (classification head).
- Regression MAE/RMSE against a held-out SYNTHETIC set with exact known
  ground truth (matrix_mae, below, is the separate real-data per-cell
  variant - it stays unused until the hand-annotated set carries numeric
  shading ground truth, which it does not today).
- False-shading rate on clear-sky frames - must be ~0 (the decisive metric:
  proves the model hasn't learned the specular gradient as shading, section 1.3b).
- rank_consistency: a non-authoritative sanity check for the degradation
  head (no ground truth exists for it at all - see its own docstring).
- OOD results are just these same metrics restricted to the Test-OOD split
  (the entire Nov-2025 campaign, per src.data.splits).

The hand-annotated set (section 6c) is a manual Roboflow annotation task;
data/annotated/coco_annotations.json currently holds ~80 annotated images,
unevenly split across categories - treat per-category numbers from a
thin category (few images) as high-variance, not as a settled result.
`load_roboflow_export` reads a COCO-style export
(same convention as solar-park-module-level-segmentation/training/evaluation/eval_sam_85gold.py):
polygon segmentation needs no extra dependency; RLE segmentation lazily
imports pycocotools (only if actually encountered in the export).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..io_utils import read_json

SHADOW_CAT = "shadow"
GLARE_CAT = "glare"
INVALID_CAT = "invalid"
_CATEGORIES = (SHADOW_CAT, GLARE_CAT, INVALID_CAT)


def mask_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    inter = int((pred & gt).sum())
    union = int((pred | gt).sum())
    return inter / union if union > 0 else 1.0


# -- confusion matrix / precision / recall / F1 (classification head) --------

def new_confusion_matrix(num_classes: int = 4) -> np.ndarray:
    return np.zeros((num_classes, num_classes), dtype=np.int64)


def update_confusion_matrix(
    cm: np.ndarray, class_target: np.ndarray, class_pred: np.ndarray, valid_mask: np.ndarray,
) -> np.ndarray:
    """Accumulates one sample's pixel-level confusion counts into cm
    in-place (rows=ground truth, cols=predicted) and returns it, so callers
    can chain calls across many held-out samples into one report-level matrix.
    Restricted to valid_mask - background pixels carry no class signal."""
    num_classes = cm.shape[0]
    gt = class_target[valid_mask].astype(np.int64)
    pr = class_pred[valid_mask].astype(np.int64)
    idx = gt * num_classes + pr
    counts = np.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    cm += counts
    return cm


def precision_recall_f1(cm: np.ndarray, class_names: list) -> dict:
    """Per-class precision/recall/F1 from an accumulated confusion matrix
    (rows=gt, cols=pred). None where the denominator is 0 (e.g. a class that
    never appeared as ground truth or was never predicted), rather than a
    misleading 0.0."""
    result = {}
    for i, name in enumerate(class_names):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        precision = tp / (tp + fp) if (tp + fp) > 0 else None
        recall = tp / (tp + fn) if (tp + fn) > 0 else None
        f1 = (2 * precision * recall / (precision + recall)) if (precision and recall and (precision + recall) > 0) else None
        result[name] = {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}
    return result


# -- regression error accumulation (MAE/RMSE, held-out synthetic ground truth) -

def new_regression_error_state() -> dict:
    return {"abs_sum": 0.0, "sq_sum": 0.0, "n": 0}


def update_regression_error(state: dict, pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> dict:
    """Accumulates masked |pred-target| and (pred-target)^2 sums in-place -
    same mask convention as src.model.train's reg_mask (valid AND NOT
    ignore AND NOT reflection/obstruction), so this measures the regression
    head exactly where it was trained/loss-scored, never over pixels with no
    defined ground truth."""
    diff = (pred - target)[mask]
    state["abs_sum"] += float(np.abs(diff).sum())
    state["sq_sum"] += float(np.square(diff).sum())
    state["n"] += int(mask.sum())
    return state


def finalize_regression_error(state: dict) -> dict:
    n = state["n"]
    if n == 0:
        return {"mae": None, "rmse": None, "n": 0}
    return {"mae": state["abs_sum"] / n, "rmse": float(np.sqrt(state["sq_sum"] / n)), "n": n}


# -- degradation-head consistency check (no ground truth - non-authoritative) -

def _rankdata_average_ties(x: np.ndarray) -> np.ndarray:
    """Ranks x (ascending, 0-indexed), assigning the AVERAGE rank to tied
    values - unlike plain argsort(argsort()), which silently breaks ties by
    array position and would understate how constant a tie-heavy series
    (e.g. many modules with an identical head output) really is."""
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
        i = j + 1
    return ranks


def rank_consistency(a: dict, b: dict) -> dict:
    """Spearman rank correlation between two {key: score} dicts, over keys
    present in both. NOT an accuracy metric - there is no ground-truth
    degradation label to validate against (this is a first-attempt,
    unestablished measurement). This only checks whether the trained
    degradation head's per-module ranking agrees with an independent
    population-relative signal (src.labels.degradation) - agreement is a
    weak positive sign, disagreement is a real warning sign, neither proves
    correctness. Returns {"spearman": float|None, "n": int}; None if fewer
    than 2 shared keys or either series is constant (undefined correlation).
    """
    keys = sorted(set(a) & set(b))
    n = len(keys)
    if n < 2:
        return {"spearman": None, "n": n}
    av = np.array([a[k] for k in keys], dtype=np.float64)
    bv = np.array([b[k] for k in keys], dtype=np.float64)
    if av.std() < 1e-9 or bv.std() < 1e-9:
        return {"spearman": None, "n": n}
    ar = _rankdata_average_ties(av)
    br = _rankdata_average_ties(bv)
    corr = float(np.corrcoef(ar, br)[0, 1])
    return {"spearman": corr, "n": n}


def matrix_mae(pred_matrix: list, gt_matrix: list) -> dict:
    """Per-cell MAE over cells where BOTH pred and gt are non-null.

    Returns dict(mae, n_compared, n_pred_null, n_gt_null).
    """
    diffs = []
    n_pred_null = 0
    n_gt_null = 0
    for pred_row, gt_row in zip(pred_matrix, gt_matrix):
        for p, g in zip(pred_row, gt_row):
            if p is None:
                n_pred_null += 1
            if g is None:
                n_gt_null += 1
            if p is not None and g is not None:
                diffs.append(abs(p - g))
    mae = float(np.mean(diffs)) if diffs else None
    return {"mae": mae, "n_compared": len(diffs), "n_pred_null": n_pred_null, "n_gt_null": n_gt_null}


def false_shading_rate(pred_shading_maps: list, valid_masks: list, shading_threshold: float = 0.10) -> dict:
    """Fraction of valid pixels flagged as shaded on frames that should carry
    NO real shading (clear-sky / synthetic-clean samples). Must be ~0 (the
    decisive metric for section 11).
    """
    total = 0
    flagged = 0
    for shading, valid in zip(pred_shading_maps, valid_masks):
        total += int(valid.sum())
        flagged += int(((shading > shading_threshold) & valid).sum())
    rate = flagged / total if total > 0 else None
    return {"rate": rate, "n_valid_px": total, "n_flagged_px": flagged}


def hand_annotated_iou(export: dict, class_maps: dict) -> dict:
    """Per-category IoU against the hand-annotated set (section 11).

    export: output of load_roboflow_export (key -> {height, width, masks}).
    class_maps: {key -> predicted class_map [H,W] uint8, values from
    src.labels.synthetic (UNSHADED/SHADOW/REFLECTION/OBSTRUCTION)} - one entry per
    annotated module the caller ran inference on.

    Only scores a category on images where it's actually present in the
    ground truth (an empty/empty pair is not informative and would inflate
    the mean with trivial 1.0s).

    No matrix MAE here: Roboflow's polygon export gives pixel masks, not the
    per-cell numeric shading values matrix_mae() compares - that ground
    truth does not exist for this hand-annotated set.
    """
    from ..labels.synthetic import REFLECTION, OBSTRUCTION, SHADOW

    cat_to_class_id = {SHADOW_CAT: SHADOW, GLARE_CAT: REFLECTION, INVALID_CAT: OBSTRUCTION}
    per_cat_ious = {cat: [] for cat in _CATEGORIES}
    n_compared = 0

    for key, entry in export.items():
        class_map = class_maps.get(key)
        if class_map is None:
            continue
        n_compared += 1
        for cat in _CATEGORIES:
            gt = entry["masks"][cat]
            if gt.sum() == 0:
                continue
            pred = class_map == cat_to_class_id[cat]
            per_cat_ious[cat].append(mask_iou(pred, gt))

    result = {
        f"{cat}_iou": {"mean": float(np.mean(ious)) if ious else None, "n": len(ious)}
        for cat, ious in per_cat_ious.items()
    }
    result["n_images_compared"] = n_compared
    result["n_images_in_export"] = len(export)
    return result


def _decode_rle_mask(seg: dict, h: int, w: int) -> np.ndarray:
    from pycocotools import mask as mask_utils  # optional dep, only needed for RLE exports

    rle = seg
    if isinstance(rle.get("counts"), list):
        rle = mask_utils.frPyObjects(rle, h, w)
    return mask_utils.decode(rle).astype(bool)


def _decode_polygon_mask(seg: list, h: int, w: int) -> np.ndarray:
    import cv2

    m = np.zeros((h, w), dtype=np.uint8)
    for poly in seg:
        pts = np.array(poly, dtype=np.float64).reshape(-1, 2).round().astype(np.int32)
        cv2.fillPoly(m, [pts], 1)
    return m.astype(bool)


def load_roboflow_export(json_path):
    """Load a Roboflow COCO-style hand-annotation export (section 6c).

    Returns {file_name: {"height","width","masks": {category: bool HxW}}},
    or None if json_path doesn't exist yet (annotation is a pending manual
    task - callers must report this honestly, never fabricate a result).
    """
    if not Path(json_path).exists():
        return None

    data = read_json(json_path)
    cat_id_to_name = {c["id"]: c["name"] for c in data["categories"]}
    images = {im["id"]: im for im in data["images"]}

    def _key(img: dict) -> str:
        # Roboflow re-encodes uploads and appends a content hash to file_name
        # (e.g. "foo_png.rf.<hash>.jpg"); the original name survives in
        # extra.name when present. Fall back to file_name for exports that
        # don't have this (e.g. hand-built test fixtures).
        return img.get("extra", {}).get("name") or img["file_name"]

    key_by_image_id = {}
    out = {}
    for img in images.values():
        key = _key(img)
        key_by_image_id[img["id"]] = key
        out[key] = {
            "height": img["height"], "width": img["width"],
            "masks": {cat: np.zeros((img["height"], img["width"]), dtype=bool) for cat in _CATEGORIES},
        }

    for ann in data["annotations"]:
        img = images[ann["image_id"]]
        entry = out[key_by_image_id[img["id"]]]
        cat_name = cat_id_to_name.get(ann["category_id"])
        if cat_name not in _CATEGORIES:
            continue
        seg = ann["segmentation"]
        mask = _decode_rle_mask(seg, img["height"], img["width"]) if isinstance(seg, dict) else _decode_polygon_mask(seg, img["height"], img["width"])
        entry["masks"][cat_name] |= mask

    return out
