"""Dev-only diagnostic: model predictions vs. KNOWN ground truth on synthetic
val samples (section 6a composites carry exact per-pixel shading_target).

This is the one check missing from every round of training-loss debugging so
far: every prior read (history.json's loss curves, real-data matrix
histograms) is indirect, because real modules have no ground truth. Synthetic
val samples do. This runs a trained checkpoint's forward pass (Stage 8's
infer path, reused as-is) against a handful of val samples and reports, per
sample, the masked MAE between prediction and the exact synthetic target -
plus saves side-by-side (input | true shading | predicted shading) panels.

Does not train, does not touch configs, does not require a GPU or Colab.

Usage:
    python tools/check_synthetic_val_predictions.py \\
        --checkpoint results/train/<run_id>/best.pt --n-samples 8 \\
        --out-dir results/diagnostics/synthetic_val_check
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import ShadingDataset  # noqa: E402
from src.io_utils import load_yaml, read_json, write_json  # noqa: E402
from src.model.infer import load_checkpoint  # noqa: E402


def _masked_mae(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    if mask.sum() == 0:
        return float("nan")
    return float(np.abs(pred[mask] - target[mask]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config-snapshot", default=None, help="defaults to <checkpoint's dir>/config_snapshot.json")
    ap.add_argument("--train-config", default="configs/train.yaml")
    ap.add_argument("--canonical-root", default="data/canonical")
    ap.add_argument("--synthetic-dir", default="data/synthetic")
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out-dir", default="results/diagnostics/synthetic_val_check")
    args = ap.parse_args()

    ckpt_path = Path(args.checkpoint)
    snap_path = Path(args.config_snapshot) if args.config_snapshot else ckpt_path.parent / "config_snapshot.json"
    snapshot = read_json(snap_path)
    model_cfg = snapshot["model_cfg"]

    train_cfg = load_yaml(args.train_config)
    aug_cfg = dict(train_cfg["augment"])

    clean_keys = read_json(Path(args.synthetic_dir) / "clean_keys.json")
    splits = read_json(Path(args.synthetic_dir) / "splits.json")
    val_keys_set = {r["key"] for r in splits["val"]}
    val_clean = [k for k in clean_keys if k in val_keys_set]
    if not val_clean:
        raise RuntimeError("no val clean keys found - re-run make-splits/stage3-4 first")

    # No augmentation: this checks the model's raw prediction quality against
    # the exact synthetic composite, not augmentation robustness.
    ds = ShadingDataset(
        val_clean, [], args.canonical_root,
        n_samples=args.n_samples, aug_cfg=aug_cfg, augment=False, seed=args.seed,
    )

    model = load_checkpoint(ckpt_path, model_cfg, device="cpu")

    import cv2
    import torch

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for i in range(len(ds)):
        sample = ds[i]
        x = sample["input"].unsqueeze(0)
        with torch.no_grad():
            shading_pred, class_logits, _degradation_pred = model(x)
        pred = shading_pred.squeeze(0).numpy()
        target = sample["shading_target"].numpy()
        valid = sample["valid_mask"].numpy()
        ignore = sample["regression_ignore"].numpy()
        class_target = sample["class_target"].numpy()

        mask = valid & (~ignore) & (class_target != 2)  # 2 = REFLECTION, excluded from regression per section 6a
        mae = _masked_mae(pred, target, mask)
        pred_max_in_mask = float(pred[mask].max()) if mask.sum() else float("nan")
        target_max_in_mask = float(target[mask].max()) if mask.sum() else float("nan")
        results.append({
            "sample_idx": i, "masked_mae": mae,
            "pred_max": pred_max_in_mask, "target_max": target_max_in_mask,
        })

        rgb = (x[0, :3].permute(1, 2, 0).numpy())
        rgb_vis = np.clip((rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-6) * 255, 0, 255).astype(np.uint8)
        target_vis = cv2.applyColorMap((np.clip(target, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        pred_vis = cv2.applyColorMap((np.clip(pred, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        target_vis = cv2.cvtColor(target_vis, cv2.COLOR_BGR2RGB)
        pred_vis = cv2.cvtColor(pred_vis, cv2.COLOR_BGR2RGB)
        panel = np.concatenate([rgb_vis, target_vis, pred_vis], axis=1)
        cv2.imwrite(str(out_dir / f"sample_{i:02d}.png"), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))

    summary = {
        "checkpoint": str(ckpt_path),
        "n_samples": len(results),
        "mean_masked_mae": float(np.mean([r["masked_mae"] for r in results])),
        "mean_pred_max": float(np.mean([r["pred_max"] for r in results])),
        "mean_target_max": float(np.mean([r["target_max"] for r in results])),
        "per_sample": results,
    }
    write_json(summary, out_dir / "summary.json")
    print(f"wrote {out_dir}/summary.json and {len(results)} panel PNGs (input | true shading | predicted shading)")
    print(f"mean masked MAE: {summary['mean_masked_mae']:.4f}")
    print(f"mean pred max (within measured region): {summary['mean_pred_max']:.4f} | mean target max: {summary['mean_target_max']:.4f}")


if __name__ == "__main__":
    main()
