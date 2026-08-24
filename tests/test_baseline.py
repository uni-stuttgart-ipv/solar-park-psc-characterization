"""Tests for src.eval.baseline - Stage 11 no-ML s_weak+cutoff comparison baseline."""
import numpy as np
import pytest

from src.eval.baseline import baseline_predict
from src.labels.synthetic import REFLECTION, OBSTRUCTION, UNSHADED, SHADOW
from src.photometry.reference import linearize, luminance


def test_baseline_predict_none_without_reference():
    rgb = np.full((20, 20, 3), 100, dtype=np.uint8)
    valid = np.ones((20, 20), dtype=bool)
    shading, class_map = baseline_predict(rgb, valid, frame_anchor_luminance=0.5, i_ref=None)
    assert shading is None and class_map is None


def test_baseline_predict_never_emits_glare():
    valid = np.ones((20, 20), dtype=bool)
    bright_rgb = np.full((20, 20, 3), 255, dtype=np.uint8)  # would confuse a naive "bright=glare" rule
    anchor = 0.5
    i_ref = float(luminance(linearize(np.full((20, 20, 3), 150, dtype=np.uint8))).mean()) / anchor

    _, class_map = baseline_predict(bright_rgb, valid, frame_anchor_luminance=anchor, i_ref=i_ref)
    assert not (class_map == REFLECTION).any()


def test_baseline_predict_dark_module_flagged_shadow():
    valid = np.ones((20, 20), dtype=bool)
    dark_rgb = np.full((20, 20, 3), 60, dtype=np.uint8)
    anchor = 0.5
    i_ref = float(luminance(linearize(np.full((20, 20, 3), 200, dtype=np.uint8))).mean()) / anchor

    shading, class_map = baseline_predict(dark_rgb, valid, frame_anchor_luminance=anchor, i_ref=i_ref)
    assert (shading > 0).all()
    assert (class_map == SHADOW).all()


def test_baseline_predict_invalid_pixels_marked():
    valid = np.ones((20, 20), dtype=bool)
    valid[:3, :] = False
    rgb = np.full((20, 20, 3), 150, dtype=np.uint8)
    _, class_map = baseline_predict(rgb, valid, frame_anchor_luminance=0.4, i_ref=0.9)
    assert (class_map[~valid] == OBSTRUCTION).all()
