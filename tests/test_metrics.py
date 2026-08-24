"""Tests for src.eval.metrics - Stage 10/11 IoU, matrix MAE, false-shading rate, Roboflow loader."""
import json

import numpy as np
import pytest

from src.eval.metrics import (
    false_shading_rate,
    finalize_regression_error,
    load_roboflow_export,
    mask_iou,
    matrix_mae,
    new_confusion_matrix,
    new_regression_error_state,
    precision_recall_f1,
    rank_consistency,
    update_confusion_matrix,
    update_regression_error,
)


def test_mask_iou_identical_masks_is_one():
    m = np.zeros((20, 20), dtype=bool)
    m[5:15, 5:15] = True
    assert mask_iou(m, m) == pytest.approx(1.0)


def test_mask_iou_disjoint_masks_is_zero():
    a = np.zeros((20, 20), dtype=bool)
    b = np.zeros((20, 20), dtype=bool)
    a[:5, :] = True
    b[15:, :] = True
    assert mask_iou(a, b) == 0.0


def test_mask_iou_partial_overlap():
    a = np.zeros((10, 10), dtype=bool)
    b = np.zeros((10, 10), dtype=bool)
    a[:6, :] = True
    b[4:, :] = True
    # intersection rows 4-5 (2 rows), union rows 0-9 (10 rows), all 10 cols
    assert mask_iou(a, b) == pytest.approx(20 / 100)


def test_matrix_mae_basic():
    pred = [[10, 20], [30, None]]
    gt = [[12, 18], [None, 40]]
    result = matrix_mae(pred, gt)
    assert result["n_compared"] == 2
    assert result["mae"] == pytest.approx((2 + 2) / 2)
    assert result["n_pred_null"] == 1
    assert result["n_gt_null"] == 1


def test_matrix_mae_no_comparable_cells():
    pred = [[None, None]]
    gt = [[5, 6]]
    result = matrix_mae(pred, gt)
    assert result["mae"] is None
    assert result["n_compared"] == 0


def test_false_shading_rate_all_lit_is_zero():
    shading = [np.full((10, 10), 0.02, dtype=np.float32)]
    valid = [np.ones((10, 10), dtype=bool)]
    result = false_shading_rate(shading, valid, shading_threshold=0.10)
    assert result["rate"] == 0.0


def test_false_shading_rate_flags_over_threshold():
    shading = np.zeros((10, 10), dtype=np.float32)
    shading[:5, :] = 0.5  # half the module falsely predicted as shaded
    valid = np.ones((10, 10), dtype=bool)
    result = false_shading_rate([shading], [valid], shading_threshold=0.10)
    assert result["rate"] == pytest.approx(0.5)


def test_false_shading_rate_respects_valid_mask():
    shading = np.full((10, 10), 0.5, dtype=np.float32)
    valid = np.zeros((10, 10), dtype=bool)
    valid[:2, :] = True
    result = false_shading_rate([shading], [valid], shading_threshold=0.10)
    assert result["n_valid_px"] == 20
    assert result["rate"] == 1.0


# -- load_roboflow_export -----------------------------------------------------

def test_load_roboflow_export_missing_file_returns_none(tmp_path):
    assert load_roboflow_export(tmp_path / "nonexistent.json") is None


def test_load_roboflow_export_polygon_format(tmp_path):
    coco = {
        "categories": [{"id": 1, "name": "shadow"}, {"id": 2, "name": "glare"}],
        "images": [{"id": 1, "file_name": "mod_0001.png", "height": 20, "width": 20}],
        "annotations": [
            {"image_id": 1, "category_id": 1, "segmentation": [[2, 2, 10, 2, 10, 10, 2, 10]]},
        ],
    }
    path = tmp_path / "export.json"
    path.write_text(json.dumps(coco))

    result = load_roboflow_export(path)
    assert "mod_0001.png" in result
    masks = result["mod_0001.png"]["masks"]
    assert masks["shadow"].sum() > 0
    assert masks["glare"].sum() == 0


# -- confusion matrix / precision / recall / F1 -------------------------------

def test_confusion_matrix_perfect_prediction_is_diagonal():
    cm = new_confusion_matrix(4)
    target = np.array([[0, 1], [2, 3]])
    pred = target.copy()
    valid = np.ones((2, 2), dtype=bool)
    update_confusion_matrix(cm, target, pred, valid)
    assert np.array_equal(cm, np.diag([1, 1, 1, 1]))


def test_confusion_matrix_respects_valid_mask():
    cm = new_confusion_matrix(2)
    target = np.array([[0, 1]])
    pred = np.array([[1, 0]])  # both wrong, but only column 0 is valid
    valid = np.array([[True, False]])
    update_confusion_matrix(cm, target, pred, valid)
    assert cm.sum() == 1
    assert cm[0, 1] == 1  # gt=0 predicted as 1


def test_confusion_matrix_accumulates_across_calls():
    cm = new_confusion_matrix(2)
    valid = np.ones((1, 1), dtype=bool)
    update_confusion_matrix(cm, np.array([[0]]), np.array([[0]]), valid)
    update_confusion_matrix(cm, np.array([[0]]), np.array([[0]]), valid)
    assert cm[0, 0] == 2


def test_precision_recall_f1_perfect_classifier():
    cm = np.diag([3, 5])
    result = precision_recall_f1(cm, ["a", "b"])
    assert result["a"]["precision"] == pytest.approx(1.0)
    assert result["a"]["recall"] == pytest.approx(1.0)
    assert result["a"]["f1"] == pytest.approx(1.0)


def test_precision_recall_f1_class_never_predicted_or_present_is_none():
    cm = new_confusion_matrix(2)  # all zero
    result = precision_recall_f1(cm, ["a", "b"])
    assert result["a"]["precision"] is None
    assert result["a"]["recall"] is None
    assert result["a"]["f1"] is None


def test_precision_recall_f1_known_values():
    # gt=0: 2 correct, 1 predicted as class 1 (false negative for 0)
    # gt=1: 1 correct, 1 predicted as class 0 (false positive for 0)
    cm = np.array([[2, 1], [1, 1]])
    result = precision_recall_f1(cm, ["a", "b"])
    # class a: tp=2, fp=1 (from row b), fn=1
    assert result["a"]["precision"] == pytest.approx(2 / 3)
    assert result["a"]["recall"] == pytest.approx(2 / 3)


# -- regression error accumulation (MAE/RMSE) ---------------------------------

def test_regression_error_zero_when_pred_equals_target():
    state = new_regression_error_state()
    pred = np.full((5, 5), 0.3, dtype=np.float32)
    target = np.full((5, 5), 0.3, dtype=np.float32)
    mask = np.ones((5, 5), dtype=bool)
    update_regression_error(state, pred, target, mask)
    result = finalize_regression_error(state)
    assert result["mae"] == pytest.approx(0.0)
    assert result["rmse"] == pytest.approx(0.0)
    assert result["n"] == 25


def test_regression_error_known_mae_rmse():
    state = new_regression_error_state()
    pred = np.array([[0.0, 1.0]], dtype=np.float32)
    target = np.array([[0.5, 0.5]], dtype=np.float32)
    mask = np.ones((1, 2), dtype=bool)
    update_regression_error(state, pred, target, mask)
    result = finalize_regression_error(state)
    assert result["mae"] == pytest.approx(0.5)
    assert result["rmse"] == pytest.approx(0.5)


def test_regression_error_respects_mask():
    state = new_regression_error_state()
    pred = np.array([[10.0, 0.0]], dtype=np.float32)  # huge error, but masked out
    target = np.array([[0.0, 0.0]], dtype=np.float32)
    mask = np.array([[False, True]])
    update_regression_error(state, pred, target, mask)
    result = finalize_regression_error(state)
    assert result["mae"] == pytest.approx(0.0)
    assert result["n"] == 1


def test_regression_error_no_samples_returns_none():
    result = finalize_regression_error(new_regression_error_state())
    assert result == {"mae": None, "rmse": None, "n": 0}


def test_regression_error_accumulates_across_calls():
    state = new_regression_error_state()
    mask = np.ones((1, 1), dtype=bool)
    update_regression_error(state, np.array([[1.0]]), np.array([[0.0]]), mask)
    update_regression_error(state, np.array([[0.0]]), np.array([[0.0]]), mask)
    result = finalize_regression_error(state)
    assert result["n"] == 2
    assert result["mae"] == pytest.approx(0.5)


# -- degradation-head rank consistency (non-authoritative sanity check) ------

def test_rank_consistency_identical_rankings_is_one():
    a = {"m1": 1.0, "m2": 2.0, "m3": 3.0}
    b = {"m1": 10.0, "m2": 20.0, "m3": 30.0}  # same order, different scale
    result = rank_consistency(a, b)
    assert result["spearman"] == pytest.approx(1.0)
    assert result["n"] == 3


def test_rank_consistency_inverted_rankings_is_negative_one():
    a = {"m1": 1.0, "m2": 2.0, "m3": 3.0}
    b = {"m1": 30.0, "m2": 20.0, "m3": 10.0}
    result = rank_consistency(a, b)
    assert result["spearman"] == pytest.approx(-1.0)


def test_rank_consistency_only_uses_shared_keys():
    a = {"m1": 1.0, "m2": 2.0, "m3": 3.0, "m4": 9.0}
    b = {"m1": 1.0, "m2": 2.0, "m3": 3.0}
    result = rank_consistency(a, b)
    assert result["n"] == 3


def test_rank_consistency_fewer_than_two_shared_keys_is_none():
    result = rank_consistency({"m1": 1.0}, {"m1": 1.0})
    assert result["spearman"] is None
    assert result["n"] == 1


def test_rank_consistency_constant_series_is_none():
    a = {"m1": 5.0, "m2": 5.0, "m3": 5.0}
    b = {"m1": 1.0, "m2": 2.0, "m3": 3.0}
    result = rank_consistency(a, b)
    assert result["spearman"] is None
