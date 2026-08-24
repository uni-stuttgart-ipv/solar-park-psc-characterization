"""Tests for src.data.dataset - Stage 5 input construction, augmentation, mixing."""
import numpy as np
import pytest

from src.data.dataset import (
    ShadingDataset,
    augment_sample,
    build_input_array,
    contrast_normalize,
    load_canonical_module,
)
from src.io_utils import save_mask, save_png_rgb
from src.labels.synthetic import UNSHADED
from src.photometry.reference import linearize

AUG_CFG = {
    "flip_prob": 0.5, "rotate_max_deg": 5.0, "brightness_jitter": 0.1,
    "contrast_jitter": 0.1, "gamma_jitter": 0.05, "wb_jitter": 0.05,
    "noise_std": 0.01, "jpeg_quality_min": 60, "jpeg_quality_max": 95,
    "weak_label_frac": 0.3, "weak_sample_weight": 0.2,
}


def make_module(h=64, w=96, val=160):
    rgb = np.full((h, w, 3), val, dtype=np.uint8)
    valid = np.ones((h, w), dtype=bool)
    valid[:4, :] = False
    return rgb, valid


# -- contrast_normalize / build_input_array ----------------------------------

def test_contrast_normalize_zero_mean_unit_std_over_valid():
    rng = np.random.default_rng(0)
    h, w = 64, 96
    rgb = rng.integers(100, 220, size=(h, w, 3)).astype(np.uint8)
    valid = np.ones((h, w), dtype=bool)
    valid[:4, :] = False
    linear = linearize(rgb)
    normed = contrast_normalize(linear, valid)
    for c in range(3):
        assert normed[..., c][valid].mean() == pytest.approx(0.0, abs=1e-4)
        assert normed[..., c][valid].std() == pytest.approx(1.0, abs=1e-3)


def test_contrast_normalize_empty_valid_returns_zeros():
    rgb, _ = make_module()
    linear = linearize(rgb)
    valid = np.zeros(rgb.shape[:2], dtype=bool)
    normed = contrast_normalize(linear, valid)
    assert np.all(normed == 0)


def test_build_input_array_shape_and_channels():
    rgb, valid = make_module(h=50, w=70)
    arr = build_input_array(rgb, valid)
    assert arr.shape == (4, 50, 70)
    assert arr.dtype == np.float32
    assert np.array_equal(arr[3], valid.astype(np.float32))


# -- augment_sample -----------------------------------------------------------

def test_augment_sample_preserves_shapes():
    rgb, valid = make_module()
    shading = np.zeros(rgb.shape[:2], dtype=np.float64)
    class_map = np.full(rgb.shape[:2], UNSHADED, dtype=np.uint8)
    degradation = np.zeros(rgb.shape[:2], dtype=np.float64)
    rng = np.random.default_rng(0)
    rgb2, valid2, shading2, cls2, deg2 = augment_sample(rgb, valid, shading, class_map, degradation, rng, AUG_CFG)
    assert rgb2.shape == rgb.shape
    assert valid2.shape == valid.shape
    assert shading2.shape == shading.shape
    assert cls2.shape == class_map.shape
    assert deg2.shape == degradation.shape


def test_augment_sample_preserves_nan_glare_semantics():
    rgb, valid = make_module()
    shading = np.zeros(rgb.shape[:2], dtype=np.float64)
    shading[10:20, 10:20] = np.nan
    class_map = np.full(rgb.shape[:2], UNSHADED, dtype=np.uint8)
    degradation = np.zeros(rgb.shape[:2], dtype=np.float64)
    degradation[30:35, 30:35] = np.nan
    rng = np.random.default_rng(1)
    cfg_no_geo = dict(AUG_CFG)
    cfg_no_geo["flip_prob"] = 0.0
    cfg_no_geo["rotate_max_deg"] = 0.0
    _, _, shading2, _, deg2 = augment_sample(rgb, valid, shading, class_map, degradation, rng, cfg_no_geo)
    assert np.isnan(shading2[10:20, 10:20]).all()
    assert np.isnan(deg2[30:35, 30:35]).all()


def test_augment_sample_deterministic_given_rng():
    rgb, valid = make_module()
    shading = np.zeros(rgb.shape[:2], dtype=np.float64)
    class_map = np.full(rgb.shape[:2], UNSHADED, dtype=np.uint8)
    degradation = np.zeros(rgb.shape[:2], dtype=np.float64)
    out1 = augment_sample(rgb, valid, shading, class_map, degradation, np.random.default_rng(42), AUG_CFG)
    out2 = augment_sample(rgb, valid, shading, class_map, degradation, np.random.default_rng(42), AUG_CFG)
    for a, b in zip(out1, out2):
        assert np.array_equal(np.nan_to_num(a), np.nan_to_num(b))


# -- load_canonical_module ----------------------------------------------------

def test_load_canonical_module_finds_across_buckets(tmp_path):
    rgb, valid = make_module(h=30, w=40)
    key = "2026-06__stem__M_r0_c0"
    bucket_dir = tmp_path / "review" / key
    save_png_rgb(rgb, bucket_dir / "rgb.png")
    save_mask(valid, bucket_dir / "valid_mask.png")

    loaded_rgb, loaded_valid = load_canonical_module(key, tmp_path)
    assert loaded_rgb.shape == rgb.shape
    assert loaded_valid.shape == valid.shape


def test_load_canonical_module_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_canonical_module("nonexistent_key", tmp_path)


# -- ShadingDataset -----------------------------------------------------------

def test_shading_dataset_synthetic_only(tmp_path):
    rgb, valid = make_module(h=40, w=60)
    key = "2026-06__stem__M_r0_c0"
    bucket_dir = tmp_path / "accepted" / key
    save_png_rgb(rgb, bucket_dir / "rgb.png")
    save_mask(valid, bucket_dir / "valid_mask.png")

    ds = ShadingDataset(
        clean_keys=[key], weak_samples=[], canonical_root=tmp_path,
        n_samples=5, aug_cfg=AUG_CFG, augment=True, seed=0,
    )
    assert len(ds) == 5
    sample = ds[0]
    assert sample["input"].shape[0] == 4
    assert sample["shading_target"].shape == sample["class_target"].shape
    assert sample["sample_weight"].item() == 1.0


def test_shading_dataset_mixes_weak_samples(tmp_path):
    rgb, valid = make_module(h=40, w=60)
    key = "2026-06__stem__M_r0_c0"
    bucket_dir = tmp_path / "accepted" / key
    save_png_rgb(rgb, bucket_dir / "rgb.png")
    save_mask(valid, bucket_dir / "valid_mask.png")

    weak_sample = {
        "rgb": rgb, "valid_mask": valid,
        "weak_shading": np.zeros(rgb.shape[:2], dtype=np.float64),
        "weak_class": np.full(rgb.shape[:2], UNSHADED, dtype=np.uint8),
    }
    cfg = dict(AUG_CFG)
    cfg["weak_label_frac"] = 1.0  # force every sample to be weak
    ds = ShadingDataset(
        clean_keys=[key], weak_samples=[weak_sample], canonical_root=tmp_path,
        n_samples=3, aug_cfg=cfg, augment=False, seed=0,
    )
    sample = ds[0]
    assert sample["sample_weight"].item() == pytest.approx(0.2)
