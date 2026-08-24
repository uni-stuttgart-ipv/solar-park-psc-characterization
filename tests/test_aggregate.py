"""Tests for src.matrix.aggregate - Stage 9 per-cell shading aggregation."""
import numpy as np

from src.labels.synthetic import REFLECTION, OBSTRUCTION, UNSHADED, SHADOW
from src.matrix.aggregate import (
    MASKED, aggregate_degradation_matrix, aggregate_matrix, per_pixel_degradation_matrix, per_pixel_matrix,
)


def test_aggregate_matrix_uniform_shading():
    h, w = 40, 60
    shading = np.full((h, w), 0.5, dtype=np.float32)  # 50% shading loss -> 50% relative irradiance
    class_pred = np.full((h, w), UNSHADED, dtype=np.uint8)
    valid = np.ones((h, w), dtype=bool)
    result = aggregate_matrix(shading, class_pred, valid, grid_rows=2, grid_cols=3, min_valid_coverage=0.3)
    for row in result["matrix"]:
        for v in row:
            assert v == 50


def test_aggregate_matrix_never_emits_zero_for_unmeasured_cell():
    h, w = 40, 60
    shading = np.zeros((h, w), dtype=np.float32)
    class_pred = np.full((h, w), OBSTRUCTION, dtype=np.uint8)  # everything unmeasurable
    valid = np.zeros((h, w), dtype=bool)
    result = aggregate_matrix(shading, class_pred, valid, grid_rows=2, grid_cols=3, min_valid_coverage=0.3)
    for row in result["matrix"]:
        for v in row:
            assert v is None
    assert len(result["reasons"]) == 6


def test_aggregate_matrix_glare_excluded_from_mean():
    h, w = 20, 20
    shading = np.zeros((h, w), dtype=np.float32)
    shading[:, :10] = 0.2   # lit half: 20% shading loss -> 80% relative irradiance
    shading[:, 10:] = 0.9   # glare half - would skew the mean if included
    class_pred = np.full((h, w), UNSHADED, dtype=np.uint8)
    class_pred[:, 10:] = REFLECTION
    valid = np.ones((h, w), dtype=bool)
    result = aggregate_matrix(shading, class_pred, valid, grid_rows=1, grid_cols=1, min_valid_coverage=0.1)
    assert result["matrix"][0][0] == 80  # only the lit half's 0.2 loss -> 80% relative irradiance, glare half excluded


def test_aggregate_matrix_partial_coverage_below_threshold_is_null():
    h, w = 20, 20
    shading = np.full((h, w), 0.7, dtype=np.float32)
    class_pred = np.full((h, w), OBSTRUCTION, dtype=np.uint8)
    class_pred[:2, :2] = UNSHADED  # tiny sliver of measurable pixels
    valid = np.zeros((h, w), dtype=bool)
    valid[:2, :2] = True
    result = aggregate_matrix(shading, class_pred, valid, grid_rows=1, grid_cols=1, min_valid_coverage=0.3)
    assert result["matrix"][0][0] is None
    assert "insufficient_valid_coverage" in result["reasons"]["0_0"]


def test_aggregate_matrix_shape_matches_grid():
    h, w = 200, 512
    shading = np.random.default_rng(0).uniform(0, 1, size=(h, w)).astype(np.float32)
    class_pred = np.full((h, w), UNSHADED, dtype=np.uint8)
    valid = np.ones((h, w), dtype=bool)
    result = aggregate_matrix(shading, class_pred, valid, grid_rows=8, grid_cols=6)
    assert len(result["matrix"]) == 8
    assert all(len(row) == 6 for row in result["matrix"])


# -- aggregate_degradation_matrix ---------------------------------------------

def test_aggregate_degradation_matrix_uniform_severity():
    h, w = 40, 60
    degradation = np.full((h, w), 0.6, dtype=np.float32)
    class_pred = np.full((h, w), UNSHADED, dtype=np.uint8)
    valid = np.ones((h, w), dtype=bool)
    result = aggregate_degradation_matrix(degradation, class_pred, valid, grid_rows=2, grid_cols=3, min_valid_coverage=0.3)
    for row in result["matrix"]:
        for v in row:
            assert v == 60


def test_aggregate_degradation_matrix_includes_glare_pixels():
    """Unlike aggregate_matrix, glare pixels ARE included - degradation is
    independent of instantaneous lit/shadow/glare state."""
    h, w = 20, 20
    degradation = np.full((h, w), 0.4, dtype=np.float32)
    class_pred = np.full((h, w), REFLECTION, dtype=np.uint8)  # entirely glare-classed
    valid = np.ones((h, w), dtype=bool)
    result = aggregate_degradation_matrix(degradation, class_pred, valid, grid_rows=1, grid_cols=1, min_valid_coverage=0.1)
    assert result["matrix"][0][0] == 40  # not excluded/nulled just because it's glare


def test_aggregate_degradation_matrix_excludes_invalid_pixels():
    h, w = 20, 20
    degradation = np.zeros((h, w), dtype=np.float32)
    degradation[:, :10] = 0.2   # measurable half
    degradation[:, 10:] = 0.9   # invalid half - would skew the mean if included
    class_pred = np.full((h, w), UNSHADED, dtype=np.uint8)
    class_pred[:, 10:] = OBSTRUCTION
    valid = np.ones((h, w), dtype=bool)
    result = aggregate_degradation_matrix(degradation, class_pred, valid, grid_rows=1, grid_cols=1, min_valid_coverage=0.1)
    assert result["matrix"][0][0] == 20


def test_aggregate_degradation_matrix_partial_coverage_below_threshold_is_null():
    h, w = 20, 20
    degradation = np.full((h, w), 0.5, dtype=np.float32)
    class_pred = np.full((h, w), OBSTRUCTION, dtype=np.uint8)
    class_pred[:2, :2] = UNSHADED
    valid = np.zeros((h, w), dtype=bool)
    valid[:2, :2] = True
    result = aggregate_degradation_matrix(degradation, class_pred, valid, grid_rows=1, grid_cols=1, min_valid_coverage=0.3)
    assert result["matrix"][0][0] is None
    assert "insufficient_valid_coverage" in result["reasons"]["0_0"]


# -- per_pixel_matrix / per_pixel_degradation_matrix (no confirmed sub-cell grid) --

def test_per_pixel_matrix_shape_and_dtype():
    h, w = 40, 60
    shading = np.full((h, w), 0.3, dtype=np.float32)
    class_pred = np.full((h, w), UNSHADED, dtype=np.uint8)
    valid = np.ones((h, w), dtype=bool)
    out = per_pixel_matrix(shading, class_pred, valid)
    assert out.shape == (h, w)
    assert out.dtype == np.uint8
    assert np.all(out == 70)  # 30% shading loss -> 70% relative irradiance


def test_per_pixel_matrix_masks_invalid_and_glare_pixels():
    h, w = 4, 4
    shading = np.zeros((h, w), dtype=np.float32)
    class_pred = np.full((h, w), UNSHADED, dtype=np.uint8)
    class_pred[0, :] = REFLECTION
    class_pred[1, :] = OBSTRUCTION
    valid = np.ones((h, w), dtype=bool)
    valid[2, :] = False  # out-of-module

    out = per_pixel_matrix(shading, class_pred, valid)
    assert np.all(out[0, :] == MASKED)
    assert np.all(out[1, :] == MASKED)
    assert np.all(out[2, :] == MASKED)
    assert np.all(out[3, :] == 100)  # lit, valid, unshaded


def test_per_pixel_degradation_matrix_includes_glare_excludes_invalid():
    h, w = 3, 4
    degradation = np.full((h, w), 0.4, dtype=np.float32)
    class_pred = np.full((h, w), UNSHADED, dtype=np.uint8)
    class_pred[0, :] = REFLECTION
    class_pred[1, :] = OBSTRUCTION
    valid = np.ones((h, w), dtype=bool)

    out = per_pixel_degradation_matrix(degradation, class_pred, valid)
    assert np.all(out[0, :] == 40)  # glare NOT excluded from degradation
    assert np.all(out[1, :] == MASKED)  # invalid IS excluded
    assert np.all(out[2, :] == 40)
