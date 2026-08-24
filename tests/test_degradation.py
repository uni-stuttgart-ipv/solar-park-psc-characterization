"""Tests for src.labels.degradation - population-relative chromaticity
degradation signal (no i_ref / temporal baseline required)."""
import numpy as np

from src.labels.degradation import edge_center_red_shift, population_z_scores


def _module(h=60, w=100, edge_boost=0.0):
    """A synthetic module: uniform gray, optionally with a stronger red-share
    at the edges (simulating the real degradation signature)."""
    rgb = np.full((h, w, 3), 120, dtype=np.float64)
    if edge_boost:
        edge_w = int(w * 0.15)
        rgb[:, :edge_w, 0] += edge_boost * 255
        rgb[:, -edge_w:, 0] += edge_boost * 255
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    valid = np.ones((h, w), dtype=bool)
    return rgb, valid


def test_edge_center_red_shift_near_zero_for_uniform_module():
    rgb, valid = _module(edge_boost=0.0)
    shift = edge_center_red_shift(rgb, valid)
    assert shift is not None
    assert abs(shift) < 1e-6


def test_edge_center_red_shift_positive_when_edges_are_redder():
    rgb, valid = _module(edge_boost=0.15)
    shift = edge_center_red_shift(rgb, valid)
    assert shift is not None
    assert shift > 0.01


def test_edge_center_red_shift_none_when_insufficient_valid_pixels():
    rgb, valid = _module(h=10, w=10)
    valid[:] = False
    valid[0, 0] = True  # far too few pixels to measure edge vs center
    assert edge_center_red_shift(rgb, valid) is None


def test_population_z_scores_flags_the_outlier():
    """Mirrors the real finding: one module with a much stronger red-shift
    than everyone else in its population gets a clearly separated z-score."""
    shifts = {f"normal_{i}": 0.01 + 0.002 * i for i in range(20)}
    shifts["degraded_module"] = 0.15  # far outside the normal population's range
    z = population_z_scores(shifts)
    assert z["degraded_module"] > 3.0
    assert all(abs(z[k]) < 3.0 for k in z if k != "degraded_module")


def test_population_z_scores_drops_none_values():
    shifts = {"a": 0.05, "b": None, "c": 0.06}
    z = population_z_scores(shifts)
    assert "b" not in z
    assert set(z) == {"a", "c"}


def test_population_z_scores_degenerate_population_returns_zero():
    shifts = {"only_one": 0.05}
    z = population_z_scores(shifts)
    assert z["only_one"] == 0.0

    shifts_identical = {"a": 0.05, "b": 0.05, "c": 0.05}
    z2 = population_z_scores(shifts_identical)
    assert all(v == 0.0 for v in z2.values())


def test_population_z_scores_empty_input():
    assert population_z_scores({}) == {}
