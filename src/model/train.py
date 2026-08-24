"""Stage 7 - training (section 8).

Loss: masked L1 on the regression head + class-weighted cross-entropy on the
classification head + masked BCE on the (independent) degradation head.
Background (outside the module) is excluded from ALL THREE losses via
`valid_mask` - never via the `obstruction` class label, since `obstruction`
is a real, supervised class (on-module occlusions: thick soiling, droppings,
foreign objects) that the classifier must learn to recognize.
The regression loss is additionally zeroed wherever the class is `reflection`
OR `obstruction` - neither has a meaningful "true" shading value (a
reflection's brightness is decoupled from irradiance; an occluded pixel's
brightness isn't the module's irradiance at all) - only the classifier needs
to learn to spot them, per section 8's "reflection pixels are predicted and excluded
from the matrix, rather than being read as bright => unshaded", extended
here to obstruction.
The degradation loss is separately zeroed via `degradation_ignore` wherever
ground truth is unknowable (e.g. an on-panel occlusion covering what would
have been visible degradation) - it is NOT tied to class_target at all,
since degradation is independent of instantaneous unshaded/shadow/reflection/
obstruction state (see src.model.unet's module docstring).

AdamW + cosine LR schedule, early stopping on val loss, mixed precision when
CUDA is available (no-op on CPU), fixed seeds, config+code-hash snapshot to
results/train/<run_id>/ (section 8).
"""
from __future__ import annotations

import hashlib
import json
import logging
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..labels.synthetic import REFLECTION, OBSTRUCTION
from .unet import UNet

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_loss(
    shading_pred: torch.Tensor,
    class_logits: torch.Tensor,
    shading_target: torch.Tensor,
    class_target: torch.Tensor,
    valid_mask: torch.Tensor,
    regression_ignore: torch.Tensor,
    sample_weight: torch.Tensor,
    class_weights,
    regression_weight: float = 1.0,
    classification_weight: float = 1.0,
    degradation_logits: torch.Tensor = None,
    degradation_target: torch.Tensor = None,
    degradation_ignore: torch.Tensor = None,
    degradation_weight: float = 1.0,
) -> dict:
    device = shading_pred.device

    weight_t = torch.as_tensor(class_weights, dtype=class_logits.dtype, device=device)

    reg_mask = valid_mask & (~regression_ignore) & (class_target != REFLECTION) & (class_target != OBSTRUCTION)
    reg_mask_f = reg_mask.float()
    # Per-pixel class weight, mirroring the CE head's class_weights (shadow=4.0,
    # lit=1.0). Without this, the mean-L1 average is dominated by the majority-lit
    # pixel population and is minimized by predicting near the global marginal
    # (~0), not by conditioning on image content - the same "shadow pixels are
    # rare" imbalance the CE head already accounts for (section 8), just unapplied
    # here until now.
    pixel_class = class_target.clamp(0, len(class_weights) - 1)
    pixel_w = weight_t[pixel_class] * reg_mask_f
    l1 = torch.abs(shading_pred - shading_target) * pixel_w
    per_sample_reg = l1.sum(dim=(1, 2)) / pixel_w.sum(dim=(1, 2)).clamp_min(1e-6)

    # No ignore_index here: background exclusion is valid_mask's job (below),
    # not the class label's - `invalid` pixels inside valid_mask are real
    # training signal and must be scored like any other class.
    ce = F.cross_entropy(class_logits, class_target, weight=weight_t, reduction="none")
    valid_ce_mask = valid_mask.float()
    per_sample_ce = ce.sum(dim=(1, 2)) / valid_ce_mask.sum(dim=(1, 2)).clamp_min(1.0)

    weight_sum = sample_weight.sum().clamp_min(1e-6)
    regression_loss = (per_sample_reg * sample_weight).sum() / weight_sum
    classification_loss = (per_sample_ce * sample_weight).sum() / weight_sum

    total = regression_weight * regression_loss + classification_weight * classification_loss
    losses = {"total": total, "regression": regression_loss, "classification": classification_loss}

    if degradation_logits is not None:
        # binary_cross_entropy_with_logits (not plain binary_cross_entropy) -
        # the fused, autocast-safe form. Plain BCE on a pre-sigmoided
        # probability is explicitly disallowed under torch.cuda.amp.autocast
        # (unbounded log() near 0/1 in fp16); this takes raw logits directly
        # from the model (src.model.unet) and is safe under mixed precision.
        deg_mask = valid_mask & (~degradation_ignore)
        deg_mask_f = deg_mask.float()
        bce = F.binary_cross_entropy_with_logits(degradation_logits, degradation_target, reduction="none") * deg_mask_f
        per_sample_deg = bce.sum(dim=(1, 2)) / deg_mask_f.sum(dim=(1, 2)).clamp_min(1e-6)
        degradation_loss = (per_sample_deg * sample_weight).sum() / weight_sum
        losses["total"] = losses["total"] + degradation_weight * degradation_loss
        losses["degradation"] = degradation_loss

    return losses


def build_model(model_cfg: dict) -> UNet:
    return UNet(
        in_channels=model_cfg["in_channels"],
        base_channels=model_cfg["base_channels"],
        depth=model_cfg["depth"],
        num_classes=model_cfg["num_classes"],
    )


def build_optimizer(model: torch.nn.Module, optim_cfg: dict) -> torch.optim.Optimizer:
    return torch.optim.AdamW(model.parameters(), lr=optim_cfg["lr"], weight_decay=optim_cfg["weight_decay"])


def build_scheduler(optimizer, optim_cfg: dict, total_steps: int):
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_steps, 1))


def run_batch(model, batch, device, loss_cfg, optimizer=None, scaler=None):
    """One forward(+backward) pass. optimizer=None -> eval mode, no grad update."""
    x = batch["input"].to(device)
    shading_target = batch["shading_target"].to(device)
    class_target = batch["class_target"].to(device)
    valid_mask = batch["valid_mask"].to(device)
    regression_ignore = batch["regression_ignore"].to(device)
    sample_weight = batch["sample_weight"].to(device)
    degradation_target = batch["degradation_target"].to(device)
    degradation_ignore = batch["degradation_ignore"].to(device)

    use_amp = scaler is not None and device.type == "cuda"
    with torch.cuda.amp.autocast(enabled=use_amp):
        shading_pred, class_logits, degradation_logits = model(x)
        losses = compute_loss(
            shading_pred, class_logits, shading_target, class_target, valid_mask, regression_ignore,
            sample_weight, loss_cfg["class_weights"], loss_cfg["regression_weight"], loss_cfg["classification_weight"],
            degradation_logits=degradation_logits, degradation_target=degradation_target,
            degradation_ignore=degradation_ignore, degradation_weight=loss_cfg.get("degradation_weight", 1.0),
        )

    if optimizer is not None:
        optimizer.zero_grad()
        if use_amp:
            scaler.scale(losses["total"]).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            losses["total"].backward()
            optimizer.step()

    return {k: float(v.detach().cpu()) for k, v in losses.items()}


def train_one_epoch(model, loader, optimizer, device, loss_cfg, scaler=None, scheduler=None) -> dict:
    model.train()
    totals = {"total": 0.0, "regression": 0.0, "classification": 0.0, "degradation": 0.0}
    n = 0
    for batch in loader:
        losses = run_batch(model, batch, device, loss_cfg, optimizer=optimizer, scaler=scaler)
        for k in totals:
            totals[k] += losses[k]
        n += 1
        if scheduler is not None:
            scheduler.step()
    return {k: v / max(n, 1) for k, v in totals.items()}


@torch.no_grad()
def evaluate(model, loader, device, loss_cfg) -> dict:
    model.eval()
    totals = {"total": 0.0, "regression": 0.0, "classification": 0.0, "degradation": 0.0}
    n = 0
    for batch in loader:
        losses = run_batch(model, batch, device, loss_cfg, optimizer=None)
        for k in totals:
            totals[k] += losses[k]
        n += 1
    return {k: v / max(n, 1) for k, v in totals.items()}


def _code_hash(src_root=None) -> str:
    """Short hash of all .py files under src/ (a git-free stand-in for a
    commit SHA)."""
    src_root = Path(src_root) if src_root else Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for f in sorted(src_root.rglob("*.py")):
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def run_training(
    train_dataset,
    val_dataset,
    model_cfg: dict,
    loss_cfg: dict,
    optim_cfg: dict,
    out_dir,
    device: str = "cpu",
    num_workers: int = 0,
) -> dict:
    """Full training loop with early stopping + checkpoint/config snapshot.

    Returns dict(best_val_loss, epochs_run, run_dir).
    """
    set_seed(optim_cfg.get("seed", 0))
    out_dir = Path(out_dir)
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    run_dir = out_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device(device)
    model = build_model(model_cfg).to(dev)
    optimizer = build_optimizer(model, optim_cfg)
    # Samples are painted on the fly (composite + blur + warp + a JPEG round-trip),
    # so the CPU, not the GPU, is the bottleneck: with num_workers=0 the GPU idles
    # between batches (measured: ~4m50s/epoch on a T4). Parallel workers overlap that
    # work with compute, but the ceiling is the machine's core count - on a 2-vCPU
    # Colab VM expect roughly 2x, not 8x.
    loader_kw = dict(num_workers=num_workers)
    if num_workers > 0:
        loader_kw.update(persistent_workers=True, prefetch_factor=2,
                         pin_memory=(dev.type == "cuda"))
    train_loader = DataLoader(train_dataset, batch_size=optim_cfg["batch_size"], shuffle=True, **loader_kw)
    val_loader = DataLoader(val_dataset, batch_size=optim_cfg["batch_size"], shuffle=False, **loader_kw)
    scheduler = build_scheduler(optimizer, optim_cfg, total_steps=optim_cfg["epochs"] * max(len(train_loader), 1))
    scaler = torch.cuda.amp.GradScaler(enabled=(optim_cfg.get("mixed_precision", False) and dev.type == "cuda"))

    snapshot = {"model_cfg": model_cfg, "loss_cfg": loss_cfg, "optim_cfg": optim_cfg, "code_hash": _code_hash()}
    (run_dir / "config_snapshot.json").write_text(json.dumps(snapshot, indent=2))

    best_val = float("inf")
    epochs_without_improve = 0
    patience = optim_cfg.get("early_stopping_patience", 10)
    # Checkpoint selection and early stopping compare a moving average of
    # val total loss, not the raw per-epoch value: a heavily-upweighted loss
    # term (e.g. regression_weight=23) turns small absolute noise in that
    # term into large swings in `total`, so the single lowest-total epoch can
    # be a noisy dip rather than a stable optimum. Averaging over the last
    # `val_smoothing_window` epochs (default 3) smooths that out.
    smoothing_window = optim_cfg.get("val_smoothing_window", 3)
    val_total_history = []
    history = []

    for epoch in range(optim_cfg["epochs"]):
        train_losses = train_one_epoch(model, train_loader, optimizer, dev, loss_cfg, scaler=scaler, scheduler=scheduler)
        val_losses = evaluate(model, val_loader, dev, loss_cfg)
        history.append({"epoch": epoch, "train": train_losses, "val": val_losses})
        val_total_history.append(val_losses["total"])
        smoothed_val = sum(val_total_history[-smoothing_window:]) / min(smoothing_window, len(val_total_history))
        logger.info(
            "epoch %d train_loss=%.4f val_loss=%.4f smoothed_val_loss=%.4f",
            epoch, train_losses["total"], val_losses["total"], smoothed_val,
        )

        if smoothed_val < best_val - 1e-6:
            best_val = smoothed_val
            epochs_without_improve = 0
            torch.save(model.state_dict(), run_dir / "best.pt")
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= patience:
                logger.info("early stopping at epoch %d", epoch)
                break

    (run_dir / "history.json").write_text(json.dumps(history, indent=2))

    from ..eval.plots import plot_training_history

    plot_training_history(history, run_dir / "loss_curves.png", run_label=f"run: {run_dir} | epochs: {len(history)}")

    return {"best_val_loss": best_val, "epochs_run": len(history), "run_dir": str(run_dir)}
