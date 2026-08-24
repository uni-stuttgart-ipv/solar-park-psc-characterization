"""Tests for src.eval.plots - figure-generation helpers for each pipeline stage."""
import numpy as np

from src.eval.plots import (
    plot_stage1_before_after,
    plot_stage4_label_gallery,
    plot_stage8_qa_gallery,
    plot_stage10_evaluation,
    plot_training_history,
)


def _history(heads):
    return [
        {"epoch": e, "train": {h: 1.0 / (e + 1) for h in heads}, "val": {h: 1.2 / (e + 1) for h in heads}}
        for e in range(5)
    ]


def test_plot_training_history_writes_a_nonempty_file(tmp_path):
    out = tmp_path / "loss_curves.png"
    plot_training_history(_history(["total", "regression", "classification"]), out)
    assert out.exists()
    assert out.stat().st_size > 0


def test_plot_training_history_handles_degradation_head(tmp_path):
    out = tmp_path / "loss_curves.png"
    plot_training_history(_history(["total", "regression", "classification", "degradation"]), out)
    assert out.exists()


def test_plot_training_history_creates_parent_dirs(tmp_path):
    out = tmp_path / "nested" / "run_dir" / "loss_curves.png"
    plot_training_history(_history(["total"]), out)
    assert out.exists()


def test_plot_training_history_empty_history_is_a_noop(tmp_path):
    out = tmp_path / "loss_curves.png"
    plot_training_history([], out)
    assert not out.exists()


# -- Stage 1: before/after ----------------------------------------------------

def test_plot_stage1_before_after_writes_a_file(tmp_path):
    cutout_rgb = np.full((120, 150, 3), 100, dtype=np.uint8)
    corners = np.array([[10, 10], [140, 15], [135, 110], [8, 105]], dtype=np.float32)
    warped_rgb = np.full((200, 512, 3), 80, dtype=np.uint8)
    out = tmp_path / "stage1.png"
    plot_stage1_before_after(cutout_rgb, corners, warped_rgb, out, title="test module")
    assert out.exists()
    assert out.stat().st_size > 0


# -- Stage 4: synthetic label gallery -----------------------------------------

def test_plot_stage4_label_gallery_writes_a_file(tmp_path):
    h, w = 40, 80
    rgb = np.full((h, w, 3), 90, dtype=np.uint8)
    valid = np.ones((h, w), dtype=bool)
    out = tmp_path / "stage4.png"
    plot_stage4_label_gallery(rgb, valid, out, seed=0)
    assert out.exists()
    assert out.stat().st_size > 0


# -- Stage 8-9: QA overlay gallery --------------------------------------------

def test_plot_stage8_qa_gallery_writes_a_file(tmp_path):
    items = [
        {"label": "clear", "overlay": np.full((60, 90, 3), 120, dtype=np.uint8)},
        {"label": "shaded", "overlay": np.full((60, 90, 3), 60, dtype=np.uint8)},
    ]
    out = tmp_path / "stage9.png"
    plot_stage8_qa_gallery(items, out)
    assert out.exists()
    assert out.stat().st_size > 0


def test_plot_stage8_qa_gallery_handles_single_item(tmp_path):
    items = [{"label": "only one", "overlay": np.full((30, 30, 3), 200, dtype=np.uint8)}]
    out = tmp_path / "stage9_single.png"
    plot_stage8_qa_gallery(items, out)
    assert out.exists()


# -- Stage 10: evaluation charts ----------------------------------------------

def test_plot_stage10_evaluation_handles_full_report(tmp_path):
    report = {
        "false_shading_rate_model": {"rate": 0.02},
        "false_shading_rate_baseline": {"rate": 0.23},
        "ood_descriptive": {"n_modules": 143, "mean_shading": 0.004},
        "hand_annotated_iou": {
            "shadow_iou": {"mean": 0.6, "n": 4}, "glare_iou": {"mean": 0.01, "n": 18},
            "invalid_iou": {"mean": 0.0, "n": 51}, "n_images_compared": 80, "n_images_in_export": 80,
        },
        "synthetic_holdout_eval": {
            "mae": 0.05, "rmse": 0.08, "n": 300,
            "confusion_matrix": [[10, 1, 0, 0], [2, 8, 0, 0], [0, 0, 5, 1], [0, 0, 0, 5]],
            "confusion_matrix_class_order": ["unshaded", "shadow", "reflection", "obstruction"],
            "precision_recall_f1": {
                "unshaded": {"precision": 0.9, "recall": 0.9, "f1": 0.9},
                "shadow": {"precision": 0.8, "recall": 0.7, "f1": 0.75},
                "reflection": {"precision": 0.7, "recall": 0.6, "f1": 0.65},
                "obstruction": {"precision": 0.9, "recall": 0.85, "f1": 0.87},
            },
        },
    }
    out = tmp_path / "stage10.png"
    plot_stage10_evaluation(report, out, title="test run")
    assert out.exists()
    assert out.stat().st_size > 0


def test_plot_stage10_evaluation_handles_missing_fields_gracefully(tmp_path):
    """An older evaluation_report.json (predating synthetic_holdout_eval)
    must render placeholders, never crash."""
    report = {
        "false_shading_rate_model": {"rate": 0.02},
        "false_shading_rate_baseline": {"rate": 0.23},
        "ood_descriptive": {"n_modules": 143, "mean_shading": 0.004},
        "hand_annotated_iou": {
            "shadow_iou": {"mean": 0.6, "n": 4}, "glare_iou": {"mean": 0.01, "n": 18},
            "invalid_iou": {"mean": 0.0, "n": 51}, "n_images_compared": 80, "n_images_in_export": 80,
        },
    }
    out = tmp_path / "stage10_old.png"
    plot_stage10_evaluation(report, out)
    assert out.exists()


def test_plot_stage10_evaluation_handles_empty_report(tmp_path):
    out = tmp_path / "stage10_empty.png"
    plot_stage10_evaluation({}, out)
    assert out.exists()
