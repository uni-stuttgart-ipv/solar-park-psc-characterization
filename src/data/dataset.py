"""Stage 5 - dataset (section 7): mixes synthetic composites (train/val) + weak
labels (train/val, low weight) + hand-annotated (test only) behind one
interface, with augmentation applied at train time only.

`s_weak` / the model input never sees anything but linearized, contrast-
normalized RGB + valid_mask (section 8) - raw pixels and absolute chroma never
reach the network directly.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..io_utils import load_rgb, load_mask
from ..labels.synthetic import composite_random_with_degradation
from ..photometry.reference import linearize


def load_canonical_module(key: str, canonical_root) -> tuple:
    """Load a Stage-1 canonical module's rgb + valid_mask by primary key.

    Looks under <canonical_root>/{accepted,review,rejected}/<key>/ since
    Stage 1 buckets by Stage 2's gate outcome.
    """
    root = Path(canonical_root)
    for bucket in ("accepted", "review", "rejected"):
        d = root / bucket / key
        if (d / "rgb.png").exists():
            return load_rgb(d / "rgb.png"), load_mask(d / "valid_mask.png")
    raise FileNotFoundError(f"canonical module {key!r} not found under {root}")


def contrast_normalize(linear_rgb: np.ndarray, valid_mask: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Per-module contrast normalization (section 8): subtract/scale by this
    module's own valid-pixel mean/std, per channel - what makes the model
    exposure-invariant by construction (the direct consequence of section 1.3a).
    """
    out = np.zeros_like(linear_rgb, dtype=np.float32)
    if valid_mask.sum() == 0:
        return out
    for c in range(linear_rgb.shape[-1]):
        chan = linear_rgb[..., c]
        mean = float(chan[valid_mask].mean())
        std = float(chan[valid_mask].std()) + eps
        out[..., c] = (chan - mean) / std
    return out


def build_input_array(rgb_u8: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """(4, H, W) float32: linearized+contrast-normalized RGB + valid_mask."""
    linear = linearize(rgb_u8)
    normed = contrast_normalize(linear, valid_mask)
    stacked = np.concatenate([normed, valid_mask.astype(np.float32)[..., None]], axis=-1)
    return np.transpose(stacked, (2, 0, 1)).astype(np.float32)


# -- augmentation (section 7 - distinct from label generation, train-time only) -

def augment_sample(rgb_u8, valid_mask, shading, class_map, degradation, rng: np.random.Generator, aug_cfg: dict):
    import cv2

    h, w = rgb_u8.shape[:2]
    rgb = rgb_u8.copy()
    valid = valid_mask.copy()
    shade = shading.copy()
    cls = class_map.copy()
    deg = degradation.copy()
    nan_mask = np.isnan(shade)
    shade_filled = np.where(nan_mask, 0.0, shade)
    deg_nan_mask = np.isnan(deg)
    deg_filled = np.where(deg_nan_mask, 0.0, deg)

    if rng.random() < aug_cfg.get("flip_prob", 0.5):
        rgb, valid, shade_filled, cls, nan_mask, deg_filled, deg_nan_mask = (
            np.fliplr(rgb), np.fliplr(valid), np.fliplr(shade_filled), np.fliplr(cls), np.fliplr(nan_mask),
            np.fliplr(deg_filled), np.fliplr(deg_nan_mask),
        )
    if rng.random() < aug_cfg.get("flip_prob", 0.5):
        rgb, valid, shade_filled, cls, nan_mask, deg_filled, deg_nan_mask = (
            np.flipud(rgb), np.flipud(valid), np.flipud(shade_filled), np.flipud(cls), np.flipud(nan_mask),
            np.flipud(deg_filled), np.flipud(deg_nan_mask),
        )

    max_deg_angle = aug_cfg.get("rotate_max_deg", 0.0)
    if max_deg_angle > 0:
        angle = rng.uniform(-max_deg_angle, max_deg_angle)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        rgb = cv2.warpAffine(rgb, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
        valid = cv2.warpAffine(valid.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0).astype(bool)
        shade_filled = cv2.warpAffine(shade_filled.astype(np.float32), M, (w, h), flags=cv2.INTER_NEAREST)
        cls = cv2.warpAffine(cls.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST, borderValue=3)  # OBSTRUCTION
        nan_mask = cv2.warpAffine(nan_mask.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0).astype(bool)
        deg_filled = cv2.warpAffine(deg_filled.astype(np.float32), M, (w, h), flags=cv2.INTER_NEAREST)
        deg_nan_mask = cv2.warpAffine(deg_nan_mask.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0).astype(bool)

    # Brightness / contrast / gamma / WB jitter - approximate, encoded-domain
    # (augmentation, not the physical Stage-4 compositing model).
    rgb_f = rgb.astype(np.float32) / 255.0
    b = 1.0 + rng.uniform(-aug_cfg.get("brightness_jitter", 0), aug_cfg.get("brightness_jitter", 0))
    c = 1.0 + rng.uniform(-aug_cfg.get("contrast_jitter", 0), aug_cfg.get("contrast_jitter", 0))
    g = 1.0 + rng.uniform(-aug_cfg.get("gamma_jitter", 0), aug_cfg.get("gamma_jitter", 0))
    rgb_f = np.clip((rgb_f - 0.5) * c + 0.5, 0, 1) * b
    rgb_f = np.clip(rgb_f, 0, 1) ** max(g, 1e-3)

    wb = aug_cfg.get("wb_jitter", 0.0)
    if wb > 0:
        gains = 1.0 + rng.uniform(-wb, wb, size=3)
        rgb_f = np.clip(rgb_f * gains[None, None, :], 0, 1)

    noise_std = aug_cfg.get("noise_std", 0.0)
    if noise_std > 0:
        rgb_f = np.clip(rgb_f + rng.normal(0, noise_std, size=rgb_f.shape), 0, 1)

    rgb = np.round(rgb_f * 255).astype(np.uint8)

    q_min = aug_cfg.get("jpeg_quality_min")
    q_max = aug_cfg.get("jpeg_quality_max")
    if q_min and q_max:
        quality = int(rng.integers(q_min, q_max + 1))
        ok, enc = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            rgb = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    shade_out = np.where(nan_mask, np.nan, shade_filled)
    deg_out = np.where(deg_nan_mask, np.nan, deg_filled)
    return rgb, valid, shade_out, cls, deg_out


try:
    import torch
    from torch.utils.data import Dataset

    class ShadingDataset(Dataset):
        """Mixes synthetic composites + weak-labeled real samples (section 7).

        clean_keys:   canonical-module primary keys usable as synthetic sources
                      (real, accepted, unshaded modules from THIS split's time
                      blocks - see src.data.splits.split_dataset).
        weak_samples: list of dicts {'rgb','valid_mask','weak_shading','weak_class'}
                      precomputed by src.labels.weak.build_weak_label for real
                      accepted/review modules in this split. Weak samples carry
                      no degradation ground truth yet (no real population-
                      relative weak label wired up) - their degradation_target
                      is fully masked (NaN everywhere), so they don't train or
                      penalize the degradation branch, only the synthetic path does.
        """

        def __init__(
            self,
            clean_keys: list,
            weak_samples: list,
            canonical_root,
            n_samples: int,
            aug_cfg: dict = None,
            augment: bool = False,
            seed: int = 0,
        ):
            self.clean_keys = clean_keys
            self.weak_samples = weak_samples or []
            self.canonical_root = canonical_root
            self.n_samples = n_samples
            self.aug_cfg = aug_cfg or {}
            self.augment = augment
            self.seed = seed
            self.weak_frac = self.aug_cfg.get("weak_label_frac", 0.0) if self.weak_samples else 0.0

        def __len__(self):
            return self.n_samples

        def __getitem__(self, idx):
            rng = np.random.default_rng(self.seed + idx)
            use_weak = self.weak_samples and rng.random() < self.weak_frac

            if use_weak:
                sample = self.weak_samples[int(rng.integers(len(self.weak_samples)))]
                rgb, valid = sample["rgb"], sample["valid_mask"]
                shading, class_map = sample["weak_shading"], sample["weak_class"]
                degradation = np.full(rgb.shape[:2], np.nan, dtype=np.float64)
                weight = self.aug_cfg.get("weak_sample_weight", 0.2)
            else:
                key = self.clean_keys[int(rng.integers(len(self.clean_keys)))]
                rgb, valid = load_canonical_module(key, self.canonical_root)
                rgb, shading, class_map, degradation = composite_random_with_degradation(rgb, valid, rng)
                weight = 1.0

            if self.augment:
                rgb, valid, shading, class_map, degradation = augment_sample(
                    rgb, valid, shading, class_map, degradation, rng, self.aug_cfg,
                )

            x = build_input_array(rgb, valid)
            nan_mask = np.isnan(shading)
            shading_filled = np.where(nan_mask, 0.0, shading)
            degradation_nan_mask = np.isnan(degradation)
            degradation_filled = np.where(degradation_nan_mask, 0.0, degradation)

            return {
                "input": torch.from_numpy(x),
                "shading_target": torch.from_numpy(shading_filled.astype(np.float32)),
                "regression_ignore": torch.from_numpy(nan_mask),
                "class_target": torch.from_numpy(class_map.astype(np.int64)),
                "valid_mask": torch.from_numpy(valid.astype(bool)),
                "sample_weight": torch.tensor(weight, dtype=torch.float32),
                "degradation_target": torch.from_numpy(degradation_filled.astype(np.float32)),
                "degradation_ignore": torch.from_numpy(degradation_nan_mask),
            }

except ImportError:  # torch not installed - non-model stages still usable
    ShadingDataset = None
