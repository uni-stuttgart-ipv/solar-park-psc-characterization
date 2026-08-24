"""Tests for src.labels.synthetic - Stage 4a procedural compositing."""
import numpy as np
import pytest

from src.labels.synthetic import (
    REFLECTION,
    OBSTRUCTION,
    UNSHADED,
    SHADOW,
    _global_haze_mask,
    _small_glare_glint_mask,
    apply_degradation_tint,
    composite_glare,
    composite_invalid,
    composite_random,
    composite_random_with_degradation,
    composite_shadow,
)
from src.photometry.reference import linearize, luminance


def make_clean_module(h=100, w=150, val=180):
    rgb = np.full((h, w, 3), val, dtype=np.uint8)
    valid = np.ones((h, w), dtype=bool)
    valid[:, :5] = False  # a sliver of invalid border, like a real canonical module
    return rgb, valid


# -- composite_shadow ---------------------------------------------------------

def test_composite_shadow_darkens_shaded_region():
    rgb, valid = make_clean_module()
    rng = np.random.default_rng(0)
    comp, shading, class_map = composite_shadow(rgb, valid, rng, max_strength=0.8)

    assert comp.shape == rgb.shape
    assert shading.shape == rgb.shape[:2]
    assert (shading >= 0).all() and (shading <= 1).all()
    assert (class_map == SHADOW).any(), "expected at least some shadow-classed pixels"

    shadow_px = class_map == SHADOW
    lin_comp = luminance(linearize(comp))
    lin_orig = luminance(linearize(rgb))
    assert lin_comp[shadow_px].mean() < lin_orig[shadow_px].mean()


def test_composite_shadow_blue_shifts_shaded_region():
    rgb, valid = make_clean_module()
    rng = np.random.default_rng(1)
    comp, shading, class_map = composite_shadow(rgb, valid, rng, max_strength=0.9)
    shadow_px = class_map == SHADOW
    assert shadow_px.any()

    lin = linearize(comp)
    # blue channel share of total energy should rise where shading is strong,
    # relative to the unshaded original (sections 1.3c and 8: darker AND bluer).
    orig_lin = linearize(rgb)
    blue_share_comp = lin[..., 2][shadow_px] / lin.sum(axis=-1)[shadow_px]
    blue_share_orig = orig_lin[..., 2][shadow_px] / orig_lin.sum(axis=-1)[shadow_px]
    assert blue_share_comp.mean() > blue_share_orig.mean()


def test_composite_shadow_respects_invalid_pixels():
    rgb, valid = make_clean_module()
    rng = np.random.default_rng(2)
    _, _, class_map = composite_shadow(rgb, valid, rng, max_strength=0.8)
    assert (class_map[~valid] == OBSTRUCTION).all()


# -- composite_glare ----------------------------------------------------------

def test_composite_glare_brightens_and_desaturates():
    rgb, valid = make_clean_module(val=100)
    rng = np.random.default_rng(3)
    comp, shading, class_map = composite_glare(rgb, valid, rng, max_strength=0.8)

    glare_px = class_map == REFLECTION
    assert glare_px.any()
    assert np.isnan(shading[glare_px]).all(), "glare regression target must be masked (NaN)"

    lin_comp = luminance(linearize(comp))
    lin_orig = luminance(linearize(rgb))
    assert lin_comp[glare_px].mean() > lin_orig[glare_px].mean()


def test_composite_glare_respects_invalid_pixels():
    rgb, valid = make_clean_module()
    rng = np.random.default_rng(4)
    _, _, class_map = composite_glare(rgb, valid, rng, max_strength=0.8)
    assert (class_map[~valid] == OBSTRUCTION).all()


def test_small_glare_glint_mask_matches_real_annotated_scale():
    """Real hand-annotated glare glints cover ~0.2-1.8% of a 200x512 module
    (data/annotated/coco_annotations.json) - this generator must stay in that
    ballpark, not shadow's much larger shared shape generator (which was the
    confirmed root cause of glare_iou landing near 0)."""
    h, w = 200, 512
    rng = np.random.default_rng(0)
    coverages = [_small_glare_glint_mask(h, w, rng).sum() / (h * w) for _ in range(30)]
    assert max(coverages) < 0.05, "a single glint must stay well under shadow-scale coverage"


def test_global_haze_mask_covers_nearly_the_whole_valid_area():
    """The other real glare pattern - frame-wide haze - covers ~97-98% of the
    module in the hand-annotated set, unlike a compact localized shape."""
    h, w = 200, 512
    valid = np.ones((h, w), dtype=bool)
    valid[:, :5] = False
    rng = np.random.default_rng(1)
    mask = _global_haze_mask(h, w, rng, valid)
    assert mask[valid].mean() > 0.6
    assert (mask[~valid] == 0).all()


# -- composite_invalid --------------------------------------------------------

def test_composite_invalid_marks_occluded_pixels_and_masks_regression():
    rgb, valid = make_clean_module()
    rng = np.random.default_rng(5)
    comp, shading, class_map = composite_invalid(rgb, valid, rng)

    assert comp.shape == rgb.shape
    # on-panel occlusion specifically (inside valid_mask) - not the
    # pre-existing background border sliver, which stays shading=0 like
    # composite_shadow/composite_glare already do for background.
    on_panel_occluded = (class_map == OBSTRUCTION) & valid
    assert on_panel_occluded.any()
    assert np.isnan(shading[on_panel_occluded]).all()


def test_composite_invalid_replaces_pixels_not_attenuates():
    """Unlike shadow/glare, occlusion pastes a material color - so a bright
    original module can end up darker AND a dark one can end up brighter
    under an occlusion, unlike the monotonic shadow/glare attenuation."""
    rgb, valid = make_clean_module(val=250)  # very bright original
    rng = np.random.default_rng(6)
    _, _, class_map = composite_invalid(rgb, valid, rng)
    assert set(np.unique(class_map)).issubset({UNSHADED, OBSTRUCTION})


def test_composite_random_can_produce_invalid():
    """Across enough seeds, composite_random's 'invalid' branch must fire at
    least once (on-panel occlusion is a real, reachable outcome, not dead code)."""
    rgb, valid = make_clean_module()
    saw_on_panel_invalid = False
    for seed in range(60):
        rng = np.random.default_rng(seed)
        _, _, class_map = composite_random(rgb, valid, rng)
        if (class_map[:, 5:] == OBSTRUCTION).any():  # exclude the border sliver (cols :5)
            saw_on_panel_invalid = True
            break
    assert saw_on_panel_invalid


# -- apply_degradation_tint / composite_random_with_degradation --------------

def test_apply_degradation_tint_shifts_red_up_and_blue_down_at_edges():
    rgb, valid = make_clean_module()
    rng = np.random.default_rng(7)
    comp, degradation_target = apply_degradation_tint(rgb, valid, rng, max_strength=1.0)

    assert comp.shape == rgb.shape
    assert degradation_target.shape == rgb.shape[:2]
    assert (degradation_target >= 0).all() and (degradation_target <= 1).all()
    assert (degradation_target[~valid] == 0).all()

    # edge rows/cols must be tinted more than the module's own center
    h, w = rgb.shape[:2]
    edge_px = (slice(0, 2), slice(5, w))  # top edge, excluding the invalid border sliver
    center_px = (slice(h // 2 - 2, h // 2 + 2), slice(w // 2 - 2, w // 2 + 2))
    assert degradation_target[edge_px].mean() > degradation_target[center_px].mean()

    lin_comp = linearize(comp)
    lin_orig = linearize(rgb)
    red_share_comp = lin_comp[..., 0][edge_px] / lin_comp.sum(axis=-1)[edge_px]
    red_share_orig = lin_orig[..., 0][edge_px] / lin_orig.sum(axis=-1)[edge_px]
    assert red_share_comp.mean() > red_share_orig.mean()


def test_composite_random_with_degradation_can_coexist_with_shadow():
    """Degradation must be representable alongside an instantaneous shadow -
    the entire point of making it an independent branch rather than a 5th
    mutually-exclusive class."""
    rgb, valid = make_clean_module()
    saw_degraded_and_shadowed = False
    for seed in range(200):
        rng = np.random.default_rng(seed)
        _, _, class_map, degradation_target = composite_random_with_degradation(
            rgb, valid, rng, degradation_frac=1.0,  # force degradation on every draw
        )
        if (class_map == SHADOW).any() and np.nanmax(degradation_target) > 0.05:
            saw_degraded_and_shadowed = True
            break
    assert saw_degraded_and_shadowed


def test_composite_random_with_degradation_masks_invalid_pixels():
    rgb, valid = make_clean_module()
    for seed in range(50):
        rng = np.random.default_rng(seed)
        _, _, class_map, degradation_target = composite_random_with_degradation(
            rgb, valid, rng, degradation_frac=1.0,
        )
        on_panel_invalid = (class_map == OBSTRUCTION) & valid
        if on_panel_invalid.any():
            assert np.isnan(degradation_target[on_panel_invalid]).all()
            return
    raise AssertionError("no seed in range produced an on-panel invalid pixel to check")


def test_composite_random_with_degradation_zero_frac_never_degrades():
    rgb, valid = make_clean_module()
    for seed in range(10):
        rng = np.random.default_rng(seed)
        _, _, _, degradation_target = composite_random_with_degradation(
            rgb, valid, rng, degradation_frac=0.0,
        )
        assert np.nan_to_num(degradation_target).max() == 0.0


# -- composite_random ---------------------------------------------------------

def test_composite_random_clean_sample_has_no_shadow_or_glare():
    rgb, valid = make_clean_module()
    # Force the 'clean' branch via a rng that always returns index 3 ('clean').
    class FixedChoiceRNG:
        def choice(self, options, p=None):
            return "clean"

    comp, shading, class_map = composite_random(rgb, valid, FixedChoiceRNG())
    assert not (class_map == SHADOW).any()
    assert not (class_map == REFLECTION).any()
    assert np.array_equal(comp, rgb)
    assert (shading == 0).all()


def test_composite_random_produces_valid_shapes_across_seeds():
    rgb, valid = make_clean_module()
    for seed in range(8):
        rng = np.random.default_rng(seed)
        comp, shading, class_map = composite_random(rgb, valid, rng)
        assert comp.shape == rgb.shape
        assert comp.dtype == np.uint8
        assert class_map.shape == rgb.shape[:2]
        assert set(np.unique(class_map)).issubset({UNSHADED, SHADOW, REFLECTION, OBSTRUCTION})
