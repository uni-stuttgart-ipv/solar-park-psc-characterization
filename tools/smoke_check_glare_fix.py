"""Dev-only diagnostic: does the glare fix (src.labels.synthetic's
_small_glare_glint_mask/_global_haze_mask + configs/train.yaml's
class_weights[REFLECTION]=8.0) actually give the model a learnable signal, BEFORE
spending Colab GPU budget on the real 100-epoch run?

Runs a short CPU-only training run (small n_samples/epochs - NOT a
substitute for the real run) and reports per-class precision/recall/IoU for
REFLECTION specifically against synthetic validation samples, which carry EXACT
known ground truth (unlike real data - this is the same reasoning as
check_synthetic_val_predictions.py, extended to the classification head).

This is a smoke check: it only needs to show glare recall/precision moving
off ~0 over a handful of epochs to prove the fix is learnable at all. It is
not expected to reach the real run's eventual performance.

Usage:
    python tools/smoke_check_glare_fix.py --n-train 400 --n-val 150 --epochs 8
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import ShadingDataset  # noqa: E402
from src.io_utils import load_yaml, read_json, write_json  # noqa: E402
from src.labels.synthetic import REFLECTION  # noqa: E402
from src.model.infer import load_checkpoint  # noqa: E402
from src.model.train import run_training  # noqa: E402


def _per_class_prf(class_target: np.ndarray, class_pred: np.ndarray, valid: np.ndarray, cls: int) -> dict:
    gt = (class_target == cls) & valid
    pred = (class_pred == cls) & valid
    tp = int((gt & pred).sum())
    fp = int((~gt & pred).sum())
    fn = int((gt & ~pred).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = tp / (tp + fn) if (tp + fn) > 0 else None
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else None
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "iou": iou}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-config", default="configs/train.yaml")
    ap.add_argument("--canonical-root", default="data/canonical")
    ap.add_argument("--synthetic-dir", default="data/synthetic")
    ap.add_argument("--n-train", type=int, default=400)
    ap.add_argument("--n-val", type=int, default=150)
    ap.add_argument("--n-eval", type=int, default=200, help="fresh synthetic val samples for the final per-class report")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out-dir", default="results/diagnostics/smoke_check_glare_fix")
    args = ap.parse_args()

    train_cfg = load_yaml(args.train_config)
    model_cfg = train_cfg["model"]
    loss_cfg = train_cfg["loss"]
    aug_cfg = dict(train_cfg["augment"])
    optim_cfg = dict(train_cfg["optim"])
    optim_cfg.update(epochs=args.epochs, batch_size=args.batch_size, early_stopping_patience=args.epochs, seed=args.seed)

    print(f"class_weights (from {args.train_config}): {loss_cfg['class_weights']}")

    clean_keys = read_json(Path(args.synthetic_dir) / "clean_keys.json")
    splits = read_json(Path(args.synthetic_dir) / "splits.json")
    train_keys = {r["key"] for r in splits["train"]}
    val_keys = {r["key"] for r in splits["val"]}
    train_clean = [k for k in clean_keys if k in train_keys]
    val_clean = [k for k in clean_keys if k in val_keys]
    if not train_clean or not val_clean:
        raise RuntimeError("no train/val clean keys found - re-run make-splits/stage3-4 first")
    print(f"train_clean={len(train_clean)} val_clean={len(val_clean)}")

    train_ds = ShadingDataset(
        train_clean, [], args.canonical_root, n_samples=args.n_train, aug_cfg=aug_cfg, augment=True, seed=args.seed,
    )
    val_ds = ShadingDataset(
        val_clean, [], args.canonical_root, n_samples=args.n_val, aug_cfg=aug_cfg, augment=False, seed=args.seed + 1,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    result = run_training(train_ds, val_ds, model_cfg, loss_cfg, optim_cfg, out_dir, device="cpu", num_workers=args.num_workers)
    elapsed = time.time() - t0
    print(f"training done in {elapsed:.1f}s ({elapsed / max(result['epochs_run'], 1):.1f}s/epoch avg) -> {result}")

    model = load_checkpoint(Path(result["run_dir"]) / "best.pt", model_cfg, device="cpu")

    eval_ds = ShadingDataset(
        val_clean, [], args.canonical_root, n_samples=args.n_eval, aug_cfg=aug_cfg, augment=False, seed=args.seed + 2,
    )

    import torch

    agg = {"tp": 0, "fp": 0, "fn": 0}
    n_glare_samples = 0
    for i in range(len(eval_ds)):
        sample = eval_ds[i]
        x = sample["input"].unsqueeze(0)
        with torch.no_grad():
            _shading_pred, class_logits, _deg = model(x)
        class_pred = torch.argmax(class_logits, dim=1).squeeze(0).numpy()
        class_target = sample["class_target"].numpy()
        valid = sample["valid_mask"].numpy()
        if (class_target == REFLECTION).any():
            n_glare_samples += 1
        stats = _per_class_prf(class_target, class_pred, valid, REFLECTION)
        agg["tp"] += stats["tp"]
        agg["fp"] += stats["fp"]
        agg["fn"] += stats["fn"]

    precision = agg["tp"] / (agg["tp"] + agg["fp"]) if (agg["tp"] + agg["fp"]) > 0 else None
    recall = agg["tp"] / (agg["tp"] + agg["fn"]) if (agg["tp"] + agg["fn"]) > 0 else None
    iou = agg["tp"] / (agg["tp"] + agg["fp"] + agg["fn"]) if (agg["tp"] + agg["fp"] + agg["fn"]) > 0 else None

    summary = {
        "n_eval_samples": len(eval_ds), "n_glare_samples": n_glare_samples,
        "glare_pixel_tp": agg["tp"], "glare_pixel_fp": agg["fp"], "glare_pixel_fn": agg["fn"],
        "glare_precision": precision, "glare_recall": recall, "glare_iou": iou,
        "training_result": result, "elapsed_seconds": elapsed,
    }
    write_json(summary, out_dir / "smoke_check_summary.json")
    print(f"\nwrote {out_dir}/smoke_check_summary.json")
    print(f"glare: tp={agg['tp']} fp={agg['fp']} fn={agg['fn']}")
    print(f"glare precision={precision} recall={recall} iou={iou}")
    print(f"({n_glare_samples}/{len(eval_ds)} eval samples actually contained a glare pixel)")


if __name__ == "__main__":
    main()
