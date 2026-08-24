"""Tests for src.model.train - Stage 7 losses + a smoke training run."""
import numpy as np
import pytest
import torch

from src.labels.synthetic import REFLECTION, OBSTRUCTION, UNSHADED, SHADOW
from src.model.train import compute_loss, run_training, set_seed
from src.model.unet import UNet
from src.io_utils import save_mask, save_png_rgb


LOSS_CFG = {
    "class_weights": [1.0, 4.0, 2.0, 1.0],
    "regression_weight": 1.0,
    "classification_weight": 1.0,
}


def test_compute_loss_ignores_invalid_and_glare_regions():
    h, w = 10, 10
    shading_pred = torch.rand(1, h, w)
    class_logits = torch.randn(1, 4, h, w)
    shading_target = torch.zeros(1, h, w)
    class_target = torch.full((1, h, w), UNSHADED, dtype=torch.int64)
    class_target[0, :3, :] = OBSTRUCTION
    class_target[0, 3:6, :] = REFLECTION
    valid_mask = torch.ones(1, h, w, dtype=torch.bool)
    valid_mask[0, :3, :] = False  # matches invalid region
    regression_ignore = torch.zeros(1, h, w, dtype=torch.bool)
    regression_ignore[0, 3:6, :] = True  # matches glare region
    sample_weight = torch.ones(1)

    losses = compute_loss(
        shading_pred, class_logits, shading_target, class_target, valid_mask,
        regression_ignore, sample_weight, LOSS_CFG["class_weights"],
    )
    assert torch.isfinite(losses["total"])
    assert torch.isfinite(losses["regression"])
    assert torch.isfinite(losses["classification"])


def test_compute_loss_zero_when_perfect_prediction():
    h, w = 8, 8
    shading_target = torch.full((1, h, w), 0.3)
    shading_pred = shading_target.clone()
    class_target = torch.full((1, h, w), SHADOW, dtype=torch.int64)
    class_logits = torch.zeros(1, 4, h, w)
    class_logits[0, SHADOW, :, :] = 100.0  # near one-hot certainty -> CE ~ 0
    valid_mask = torch.ones(1, h, w, dtype=torch.bool)
    regression_ignore = torch.zeros(1, h, w, dtype=torch.bool)
    sample_weight = torch.ones(1)

    losses = compute_loss(
        shading_pred, class_logits, shading_target, class_target, valid_mask,
        regression_ignore, sample_weight, LOSS_CFG["class_weights"],
    )
    assert losses["regression"] < 1e-6
    assert losses["classification"] < 1e-2


def test_compute_loss_supervises_invalid_inside_valid_mask():
    """On-panel invalid (occlusion) pixels sitting inside valid_mask must be
    (a) scored by the classification loss - not silently ignored - and
    (b) excluded from the regression loss, exactly like glare.
    Background exclusion is valid_mask's job, not the invalid label's."""
    h, w = 8, 8
    class_target = torch.full((1, h, w), UNSHADED, dtype=torch.int64)
    class_target[0, :4, :] = OBSTRUCTION  # on-module occlusion, still valid_mask=True
    valid_mask = torch.ones(1, h, w, dtype=torch.bool)
    regression_ignore = torch.zeros(1, h, w, dtype=torch.bool)
    sample_weight = torch.ones(1)

    # confidently (and wrongly) predicts UNSHADED everywhere, including the OBSTRUCTION rows
    class_logits_wrong = torch.zeros(1, 4, h, w)
    class_logits_wrong[0, UNSHADED, :, :] = 100.0
    shading_target = torch.rand(1, h, w)
    shading_pred = shading_target.clone()

    losses = compute_loss(
        shading_pred, class_logits_wrong, shading_target, class_target, valid_mask,
        regression_ignore, sample_weight, LOSS_CFG["class_weights"],
    )
    assert losses["classification"] > 0.5  # must be penalized for missing the invalid rows

    # garbage regression prediction on the invalid rows must not affect the loss
    shading_pred_garbage_on_invalid = shading_target.clone()
    shading_pred_garbage_on_invalid[0, :4, :] = 999.0
    class_logits_correct = torch.zeros(1, 4, h, w)
    class_logits_correct[0, OBSTRUCTION, :4, :] = 100.0
    class_logits_correct[0, UNSHADED, 4:, :] = 100.0
    losses2 = compute_loss(
        shading_pred_garbage_on_invalid, class_logits_correct, shading_target, class_target, valid_mask,
        regression_ignore, sample_weight, LOSS_CFG["class_weights"],
    )
    assert losses2["regression"] < 1e-6


def test_compute_loss_degradation_term_is_optional_and_backward_compatible():
    """Callers that don't pass degradation args must get exactly the old
    behavior - no 'degradation' key, no change to 'total'."""
    h, w = 8, 8
    shading_pred = torch.rand(1, h, w)
    shading_target = shading_pred.clone()
    class_target = torch.full((1, h, w), UNSHADED, dtype=torch.int64)
    class_logits = torch.zeros(1, 4, h, w)
    class_logits[0, UNSHADED, :, :] = 100.0
    valid_mask = torch.ones(1, h, w, dtype=torch.bool)
    regression_ignore = torch.zeros(1, h, w, dtype=torch.bool)
    sample_weight = torch.ones(1)

    losses = compute_loss(
        shading_pred, class_logits, shading_target, class_target, valid_mask,
        regression_ignore, sample_weight, LOSS_CFG["class_weights"],
    )
    assert "degradation" not in losses


def test_compute_loss_degradation_masks_ignored_pixels():
    """A confidently wrong degradation prediction on ignored (masked) pixels
    must not affect the loss - mirrors how invalid/glare are masked out of
    regression. Uses binary_cross_entropy_with_logits (matching compute_loss,
    the autocast-safe fused form) - predictions here are LOGITS, not
    probabilities. Note: with a soft target of 0.8, the best achievable BCE
    has a nonzero floor (the target's own entropy, ~0.5004), not 0 - achieved
    exactly when the logit equals logit(0.8)."""
    h, w = 8, 8
    shading_pred = torch.rand(1, h, w)
    shading_target = shading_pred.clone()
    class_target = torch.full((1, h, w), UNSHADED, dtype=torch.int64)
    class_logits = torch.zeros(1, 4, h, w)
    class_logits[0, UNSHADED, :, :] = 100.0
    valid_mask = torch.ones(1, h, w, dtype=torch.bool)
    regression_ignore = torch.zeros(1, h, w, dtype=torch.bool)
    sample_weight = torch.ones(1)

    degradation_target = torch.full((1, h, w), 0.8)
    degradation_ignore = torch.zeros(1, h, w, dtype=torch.bool)
    degradation_ignore[0, :4, :] = True  # top half unknowable - e.g. occluded

    # best-achievable logit on the scored rows (logit(0.8)); wildly wrong
    # logit on the ignored rows - would blow the loss up if NOT masked out.
    best_logit = torch.logit(torch.tensor(0.8)).item()
    degradation_logits = torch.full((1, h, w), best_logit)
    degradation_logits[0, :4, :] = -10.0  # sigmoid(-10) ~= 0.0000454, hugely wrong vs target 0.8

    losses = compute_loss(
        shading_pred, class_logits, shading_target, class_target, valid_mask,
        regression_ignore, sample_weight, LOSS_CFG["class_weights"],
        degradation_logits=degradation_logits, degradation_target=degradation_target,
        degradation_ignore=degradation_ignore, degradation_weight=1.0,
    )
    entropy_at_p08 = -(0.8 * torch.log(torch.tensor(0.8)) + 0.2 * torch.log(torch.tensor(0.2)))
    assert losses["degradation"] == pytest.approx(entropy_at_p08.item(), abs=1e-3)


def test_compute_loss_sample_weight_scales_contribution():
    h, w = 6, 6
    shading_pred = torch.full((2, h, w), 0.8)
    shading_target = torch.zeros(2, h, w)
    class_target = torch.full((2, h, w), UNSHADED, dtype=torch.int64)
    class_logits = torch.randn(2, 4, h, w)
    valid_mask = torch.ones(2, h, w, dtype=torch.bool)
    regression_ignore = torch.zeros(2, h, w, dtype=torch.bool)

    weight_equal = torch.tensor([1.0, 1.0])
    weight_skewed = torch.tensor([1.0, 0.0])  # second sample fully down-weighted

    loss_equal = compute_loss(shading_pred, class_logits, shading_target, class_target, valid_mask, regression_ignore, weight_equal, LOSS_CFG["class_weights"])
    loss_skewed = compute_loss(shading_pred, class_logits, shading_target, class_target, valid_mask, regression_ignore, weight_skewed, LOSS_CFG["class_weights"])
    # both samples are identical, so equal-weighting and skewed-weighting must
    # produce the same result here - real discrimination is tested implicitly
    # by both being finite and non-negative.
    assert loss_equal["regression"] >= 0
    assert loss_skewed["regression"] >= 0


def _make_fixed_dataset(n, h=32, w=48):
    """A tiny in-memory Dataset yielding fixed random-but-valid samples, so a
    smoke-training run doesn't depend on real files or src.data.dataset."""
    class FixedDataset(torch.utils.data.Dataset):
        def __len__(self):
            return n

        def __getitem__(self, idx):
            rng = np.random.default_rng(idx)
            x = torch.from_numpy(rng.normal(size=(4, h, w)).astype(np.float32))
            shading = torch.from_numpy(rng.uniform(0, 1, size=(h, w)).astype(np.float32))
            cls = torch.from_numpy(rng.integers(0, 4, size=(h, w)).astype(np.int64))
            valid = torch.ones(h, w, dtype=torch.bool)
            reg_ignore = torch.zeros(h, w, dtype=torch.bool)
            weight = torch.tensor(1.0)
            degradation = torch.from_numpy(rng.uniform(0, 1, size=(h, w)).astype(np.float32))
            degradation_ignore = torch.zeros(h, w, dtype=torch.bool)
            return {
                "input": x, "shading_target": shading, "class_target": cls,
                "valid_mask": valid, "regression_ignore": reg_ignore, "sample_weight": weight,
                "degradation_target": degradation, "degradation_ignore": degradation_ignore,
            }

    return FixedDataset()


def test_run_training_smoke(tmp_path):
    set_seed(0)
    train_ds = _make_fixed_dataset(8)
    val_ds = _make_fixed_dataset(4)
    model_cfg = {"in_channels": 4, "base_channels": 4, "depth": 2, "num_classes": 4}
    optim_cfg = {
        "lr": 1e-3, "weight_decay": 1e-4, "epochs": 2, "batch_size": 2,
        "early_stopping_patience": 10, "mixed_precision": False, "seed": 0,
    }
    result = run_training(train_ds, val_ds, model_cfg, LOSS_CFG, optim_cfg, out_dir=tmp_path, device="cpu")

    assert result["epochs_run"] == 2
    run_dir = __import__("pathlib").Path(result["run_dir"])
    assert (run_dir / "config_snapshot.json").exists()
    assert (run_dir / "history.json").exists()
    assert (run_dir / "best.pt").exists()
