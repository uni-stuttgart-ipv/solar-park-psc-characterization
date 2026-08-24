"""Tests for src.photometry.reference - Stage 3 linearization + reference tracking."""
import numpy as np
import pytest

from src.photometry.reference import (
    BLACK_LEVEL_DN,
    GAMMA,
    ReferenceStore,
    chromaticity,
    encode,
    estimate_frame_anchor_luminance,
    linearize,
    luminance,
    normalized_module_luminance,
    s_weak,
    sun_bin_key,
)


def _encode(linear: float, black_level: float = BLACK_LEVEL_DN) -> int:
    """Forward camera model (inverse of linearize()): the exact encoding
    opencamera.py's Gamma=2.2 + BlackLevel=0.31 nodes apply, used here only to
    build a synthetic ground-truth pixel for the regression test below."""
    encoded = np.clip(linear ** (1.0 / GAMMA) + black_level, 0.0, 1.0)
    return int(round(encoded * 255))


# -- THE explicitly required regression test (section 5.2) --------------------------

def test_linearize_50pct_attenuation_gives_s_050_not_027():
    """A synthetic 50%-attenuated patch must return s = 0.50, not 0.27.

    This is section 5.2's own words - the single easiest correctness bug to
    ship in PSC Characterization is computing the shading ratio on gamma-encoded pixels
    instead of linearized ones (wrong by a power of 2.2).
    """
    pixel_ref = _encode(1.0)     # fully unshaded reference patch
    pixel_shadow = _encode(0.5)  # truly 50%-irradiance patch

    linear_ref = linearize(np.array([pixel_ref], dtype=np.float64))[0]
    linear_shadow = linearize(np.array([pixel_shadow], dtype=np.float64))[0]

    s = 1.0 - linear_shadow / linear_ref
    assert s == pytest.approx(0.50, abs=0.02)

    # The buggy path (this module's own worked example): skip linearization, take
    # the ratio directly on encoded pixel values -> ~27% shading, not 50%.
    s_buggy = 1.0 - pixel_shadow / pixel_ref
    assert s_buggy == pytest.approx(0.27, abs=0.02)
    assert s_buggy < s - 0.15  # the two must clearly disagree


def test_linearize_black_level_and_gamma_applied():
    # Pure black level pixel (DN = black_level*255) must linearize to 0.
    bl_pixel = BLACK_LEVEL_DN * 255.0
    assert linearize(np.array([bl_pixel]))[0] == pytest.approx(0.0, abs=1e-6)
    # Full white must linearize close to 1 (black level subtraction leaves ~0.9988, **2.2 ~0.997).
    assert linearize(np.array([255.0]))[0] == pytest.approx(1.0, abs=0.01)


def test_encode_linearize_roundtrip():
    pixels = np.array([10.0, 80.0, 150.0, 220.0, 255.0])
    lin = linearize(pixels)
    back = encode(lin)
    assert np.allclose(back.astype(np.float64), pixels, atol=1.0)


def test_linearize_monotonic():
    pixels = np.array([0, 50, 100, 150, 200, 255], dtype=np.float64)
    lin = linearize(pixels)
    assert np.all(np.diff(lin) >= 0)


# -- luminance / chromaticity -------------------------------------------------

def test_luminance_grey_equals_channel_value():
    rgb = np.array([[[0.5, 0.5, 0.5]]])
    assert luminance(rgb)[0, 0] == pytest.approx(0.5, abs=1e-6)


def test_chromaticity_is_brightness_invariant():
    dim = np.array([[[0.1, 0.2, 0.3]]])
    bright = dim * 5.0
    c1 = chromaticity(dim)
    c2 = chromaticity(bright)
    assert np.allclose(c1, c2, atol=1e-6)


def test_chromaticity_sums_to_one():
    rgb = np.array([[[0.3, 0.5, 0.9]]])
    c = chromaticity(rgb)
    assert c.sum() == pytest.approx(1.0, abs=1e-6)


# -- in-scene anchor -----------------------------------------------------------

def test_estimate_frame_anchor_luminance_brighter_frame_gives_higher_anchor():
    dim_frame = np.full((100, 100, 4), 100, dtype=np.uint8)
    bright_frame = np.full((100, 100, 4), 200, dtype=np.uint8)
    roi = (0, 100, 0, 20)
    dim_anchor = estimate_frame_anchor_luminance(dim_frame, roi)
    bright_anchor = estimate_frame_anchor_luminance(bright_frame, roi)
    assert bright_anchor > dim_anchor


def test_normalized_module_luminance_cancels_frame_gain():
    """Same physical module signal captured at two different AE gains must
    normalize to (approximately) the same value once divided by each frame's
    own anchor luminance - this is the point of section 5.1's in-scene anchor."""
    valid = np.ones((50, 50), dtype=bool)

    module_dim_frame = np.full((50, 50, 3), 80, dtype=np.uint8)
    module_bright_frame = np.full((50, 50, 3), 160, dtype=np.uint8)  # same scene, AE brightened it
    anchor_dim = 80.0 / 255.0  # pretend anchor tracked the same gain shift as the module
    anchor_bright = 160.0 / 255.0

    anchor_dim_lum = linearize(np.array([anchor_dim * 255]))[0]
    anchor_bright_lum = linearize(np.array([anchor_bright * 255]))[0]

    n_dim = normalized_module_luminance(module_dim_frame, valid, anchor_dim_lum)
    n_bright = normalized_module_luminance(module_bright_frame, valid, anchor_bright_lum)
    assert n_dim == pytest.approx(n_bright, rel=0.05)


def test_normalized_module_luminance_empty_mask_returns_none():
    valid = np.zeros((10, 10), dtype=bool)
    module = np.full((10, 10, 3), 100, dtype=np.uint8)
    assert normalized_module_luminance(module, valid, frame_anchor_luminance=0.5) is None


# -- sun_bin_key --------------------------------------------------------------

def test_sun_bin_key_deterministic_and_groups_nearby_positions():
    k1 = sun_bin_key(30.2, 180.4)
    k2 = sun_bin_key(31.8, 178.9)
    assert k1 == k2  # both round to the same 5deg/45deg bin


def test_sun_bin_key_different_bins_differ():
    k1 = sun_bin_key(10.0, 90.0)
    k2 = sun_bin_key(60.0, 270.0)
    assert k1 != k2


# -- s_weak -------------------------------------------------------------------

def test_s_weak_no_shading_when_at_reference():
    assert s_weak(1.0, 1.0) == pytest.approx(0.0)


def test_s_weak_full_shading_clips_at_one():
    assert s_weak(0.0, 1.0) == pytest.approx(1.0)


def test_s_weak_none_when_no_reference_yet():
    assert s_weak(0.5, None) is None
    assert s_weak(0.5, 0.0) is None


# -- ReferenceStore -----------------------------------------------------------

def test_reference_store_rolling_window_and_percentile(tmp_path):
    store = ReferenceStore(rolling_window=5, percentile=90.0)
    for v in [0.8, 0.85, 0.9, 0.95, 1.0]:
        store.update("2026-06", "M_r0_c0", "e6_a4", v)
    i_ref = store.get_i_ref("2026-06", "M_r0_c0", "e6_a4")
    assert i_ref == pytest.approx(np.percentile([0.8, 0.85, 0.9, 0.95, 1.0], 90.0))

    # Window caps at 5 - pushing a 6th sample must drop the oldest.
    store.update("2026-06", "M_r0_c0", "e6_a4", 0.5)
    hist = store._data[store._key("2026-06", "M_r0_c0", "e6_a4")]
    assert len(hist) == 5
    assert 0.8 not in hist


def test_reference_store_missing_key_returns_none():
    store = ReferenceStore()
    assert store.get_i_ref("2026-06", "M_r9_c9", "e0_a0") is None


def test_reference_store_persists_roundtrip(tmp_path):
    path = tmp_path / "ref.json"
    store = ReferenceStore()
    store.update("2025-11", "M_r0_c0", "e2_a1", 0.7)
    store.save(path)

    reloaded = ReferenceStore.load(path)
    assert reloaded.get_i_ref("2025-11", "M_r0_c0", "e2_a1") == pytest.approx(0.7)


def test_reference_store_different_campaigns_dont_collide():
    """panel_id collides across campaigns (section 1.2) - the store must not."""
    store = ReferenceStore()
    store.update("2025-11", "M_r0_c0", "e2_a1", 0.3)
    store.update("2026-06", "M_r0_c0", "e2_a1", 0.9)
    assert store.get_i_ref("2025-11", "M_r0_c0", "e2_a1") == pytest.approx(0.3)
    assert store.get_i_ref("2026-06", "M_r0_c0", "e2_a1") == pytest.approx(0.9)
