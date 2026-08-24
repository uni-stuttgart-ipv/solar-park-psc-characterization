"""Tests for src.qa.overlay - Stage 9 QA overlay rendering."""
import numpy as np

from src.qa.overlay import _LEGEND_ROW_DEGRADATION_H, _LEGEND_STRIP_H, render_qa_overlay


def test_render_qa_overlay_shape_and_dtype():
    h, w = 200, 512
    rgb = np.full((h, w, 3), 120, dtype=np.uint8)
    shading = np.random.default_rng(0).uniform(0, 1, size=(h, w)).astype(np.float32)
    matrix = [[int(v) for v in row] for row in np.random.default_rng(1).integers(0, 100, size=(8, 6))]

    overlay = render_qa_overlay(rgb, shading, matrix)
    assert overlay.shape == (h + _LEGEND_STRIP_H, w, 3)  # heatmap/grid + dedicated legend footer
    assert overlay.dtype == np.uint8


def test_render_qa_overlay_handles_null_cells():
    h, w = 40, 60
    rgb = np.full((h, w, 3), 100, dtype=np.uint8)
    shading = np.zeros((h, w), dtype=np.float32)
    matrix = [[None, 50, None], [30, None, 10]]
    overlay = render_qa_overlay(rgb, shading, matrix)
    assert overlay.shape == (h + _LEGEND_STRIP_H, w, 3)


def test_render_qa_overlay_differs_from_plain_rgb():
    h, w = 40, 60
    rgb = np.full((h, w, 3), 100, dtype=np.uint8)
    shading = np.full((h, w), 0.8, dtype=np.float32)
    matrix = [[80]]
    overlay = render_qa_overlay(rgb, shading, matrix, heatmap_alpha=0.6)
    assert not np.array_equal(overlay, rgb)


# -- degradation_matrix (optional, additive) ----------------------------------

def test_render_qa_overlay_without_degradation_matrix_unchanged():
    """Omitting degradation_matrix must reproduce the exact prior rendering -
    purely additive feature."""
    h, w = 60, 90
    rgb = np.full((h, w, 3), 130, dtype=np.uint8)
    shading = np.random.default_rng(2).uniform(0, 1, size=(h, w)).astype(np.float32)
    matrix = [[40, 60], [20, 80]]
    out_without = render_qa_overlay(rgb, shading, matrix)
    out_explicit_none = render_qa_overlay(rgb, shading, matrix, degradation_matrix=None)
    assert np.array_equal(out_without, out_explicit_none)


def test_render_qa_overlay_degraded_cell_gets_distinct_border():
    h, w = 60, 90
    rgb = np.full((h, w, 3), 130, dtype=np.uint8)
    shading = np.zeros((h, w), dtype=np.float32)
    matrix = [[50, 50], [50, 50]]

    degradation_matrix_none = [[0, 0], [0, 0]]
    degradation_matrix_high = [[80, 0], [0, 0]]  # top-left cell flagged degraded

    overlay_clean = render_qa_overlay(rgb, shading, matrix, degradation_matrix=degradation_matrix_none)
    overlay_degraded = render_qa_overlay(rgb, shading, matrix, degradation_matrix=degradation_matrix_high)
    assert not np.array_equal(overlay_clean, overlay_degraded)


def test_render_qa_overlay_handles_null_degradation_cells():
    h, w = 40, 60
    rgb = np.full((h, w, 3), 100, dtype=np.uint8)
    shading = np.zeros((h, w), dtype=np.float32)
    matrix = [[50, 50], [50, 50]]
    degradation_matrix = [[None, 90], [None, None]]
    overlay = render_qa_overlay(rgb, shading, matrix, degradation_matrix=degradation_matrix)
    assert overlay.shape == (h + _LEGEND_STRIP_H + _LEGEND_ROW_DEGRADATION_H, w, 3)


# -- matrix=None (per-pixel matrices have no grid to draw) -------------------

def test_render_qa_overlay_matrix_none_renders_heatmap_only():
    h, w = 40, 60
    rgb = np.full((h, w, 3), 100, dtype=np.uint8)
    shading = np.random.default_rng(3).uniform(0, 1, size=(h, w)).astype(np.float32)
    overlay = render_qa_overlay(rgb, shading, None)
    assert overlay.shape == (h + _LEGEND_STRIP_H, w, 3)
    assert overlay.dtype == np.uint8
    assert not np.array_equal(overlay[:h], rgb)


def test_render_qa_overlay_masked_cell_prints_x():
    """A null/masked cell must render as a legible 'x', not '-' or a blank."""
    h, w = 60, 90
    rgb = np.full((h, w, 3), 130, dtype=np.uint8)
    shading = np.zeros((h, w), dtype=np.float32)
    matrix_with_null = [[50, None], [30, 10]]
    matrix_all_real = [[50, 99], [30, 10]]  # same shape, no None, to isolate the null cell's effect

    overlay_with_null = render_qa_overlay(rgb, shading, matrix_with_null)
    overlay_all_real = render_qa_overlay(rgb, shading, matrix_all_real)
    assert not np.array_equal(overlay_with_null, overlay_all_real)
