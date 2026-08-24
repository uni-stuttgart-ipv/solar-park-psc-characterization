"""Tests for src.labels.weak - Stage 4b weak labels from Stage 3's s_weak."""
import numpy as np

from src.labels.weak import build_weak_label
from src.labels.synthetic import OBSTRUCTION, UNSHADED, SHADOW
from src.photometry.reference import linearize, luminance


def test_build_weak_label_none_without_reference():
    rgb = np.full((20, 20, 3), 150, dtype=np.uint8)
    valid = np.ones((20, 20), dtype=bool)
    shading, class_map = build_weak_label(rgb, valid, frame_anchor_luminance=0.5, i_ref=None)
    assert shading is None and class_map is None


def test_build_weak_label_darker_module_flagged_shadow():
    valid = np.ones((20, 20), dtype=bool)
    bright_rgb = np.full((20, 20, 3), 200, dtype=np.uint8)
    dark_rgb = np.full((20, 20, 3), 80, dtype=np.uint8)

    anchor = 0.5
    i_ref = float(luminance(linearize(bright_rgb)).mean()) / anchor

    shading, class_map = build_weak_label(dark_rgb, valid, frame_anchor_luminance=anchor, i_ref=i_ref)
    assert shading is not None
    assert (shading > 0).all()
    assert (class_map == SHADOW).all()


def test_build_weak_label_matches_reference_is_lit():
    valid = np.ones((20, 20), dtype=bool)
    rgb = np.full((20, 20, 3), 150, dtype=np.uint8)
    anchor = 0.5
    i_ref = float(luminance(linearize(rgb)).mean()) / anchor

    shading, class_map = build_weak_label(rgb, valid, frame_anchor_luminance=anchor, i_ref=i_ref)
    assert shading.max() < 0.05
    assert (class_map == UNSHADED).all()


def test_build_weak_label_invalid_pixels_marked():
    valid = np.ones((20, 20), dtype=bool)
    valid[:5, :] = False
    rgb = np.full((20, 20, 3), 100, dtype=np.uint8)
    shading, class_map = build_weak_label(rgb, valid, frame_anchor_luminance=0.3, i_ref=0.8)
    assert (class_map[~valid] == OBSTRUCTION).all()
    assert (shading[~valid] == 0).all()
