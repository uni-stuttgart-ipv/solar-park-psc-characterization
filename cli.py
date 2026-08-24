"""Local CLI: run PSC Characterization's stages against a solar-park-module-level-segmentation output tree.

Usage:
    python cli.py stage1-2 --solar-park-module-level-segmentation-root <path-to-solar-park-module-level-segmentation>
    python cli.py stage3-4 --solar-park-module-level-segmentation-root <path-to-solar-park-module-level-segmentation>
    python cli.py make-splits
    python cli.py smoke-train
    python cli.py infer --checkpoint results/train/<run_id>/best.pt
    python cli.py evaluate --checkpoint results/train/<run_id>/best.pt
"""
from __future__ import annotations

import argparse
import json
import os
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent


def _load_configs():
    from src.io_utils import load_yaml

    return {
        "module_type": load_yaml(ROOT / "configs" / "module_type.yaml"),
        "site": load_yaml(ROOT / "configs" / "site.yaml"),
        "gate": load_yaml(ROOT / "configs" / "gate.yaml"),
        "train": load_yaml(ROOT / "configs" / "train.yaml"),
    }


def cmd_stage1_2(args):
    from src.pipeline import run_stage1_2

    cfg = _load_configs()
    result = run_stage1_2(args.segmentation_root, ROOT, cfg["module_type"], cfg["site"], cfg["gate"], limit=args.limit)
    print(json.dumps(result["overall"], indent=2))
    (ROOT / "results" / "stage1_2_report.json").parent.mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "stage1_2_report.json").write_text(json.dumps(result, indent=2))
    logger.info("wrote results/stage1_2_report.json")


def cmd_stage3_4(args):
    from src.pipeline import build_stage3_4_artifacts

    cfg = _load_configs()
    out_dir = ROOT / "data" / "synthetic"
    result = build_stage3_4_artifacts(ROOT / "data" / "canonical", args.segmentation_root, cfg["site"], out_dir, cfg["module_type"])
    print(json.dumps(result, indent=2))


def cmd_make_splits(args):
    from src.data.splits import split_dataset
    from src.io_utils import read_json, write_json
    from src.pipeline import _iter_canonical_records

    cfg = _load_configs()
    records = [record for _, record in _iter_canonical_records(ROOT / "data" / "canonical", buckets=("accepted", "review"))]
    result = split_dataset(records, cfg["train"]["splits"])
    summary = {k: (len(v) if isinstance(v, list) else v) for k, v in result.items()}
    print(json.dumps(summary, indent=2))
    write_json(result, ROOT / "data" / "synthetic" / "splits.json")


def _build_datasets(train_cfg, n_train_samples, n_val_samples, n_weak_samples):
    """Shared by `train` and `smoke-train` so the two cannot drift apart.

    Clean source modules are restricted to each split's OWN time-blocks: a
    synthetic composite painted on a module from a train block must never be
    validated against. Falling back to the full clean_keys list (as the smoke
    path did when a split came out empty) would leak across the split boundary,
    so an empty split is a hard error here, not a silent fallback.
    """
    from src.data.dataset import ShadingDataset
    from src.io_utils import read_json
    from src.pipeline import materialize_weak_samples

    clean_keys = read_json(ROOT / "data" / "synthetic" / "clean_keys.json")
    weak_manifest = read_json(ROOT / "data" / "synthetic" / "weak_manifest.json")
    splits = read_json(ROOT / "data" / "synthetic" / "splits.json")

    train_keys_set = {r["key"] for r in splits["train"]}
    val_keys_set = {r["key"] for r in splits["val"]}
    train_clean = [k for k in clean_keys if k in train_keys_set]
    val_clean = [k for k in clean_keys if k in val_keys_set]
    if not train_clean or not val_clean:
        raise RuntimeError(
            f"empty clean-module split (train={len(train_clean)}, val={len(val_clean)}). "
            "Re-run `make-splits`; do NOT fall back to the full key list - that leaks "
            "train modules into validation."
        )

    weak_train = materialize_weak_samples(
        [w for w in weak_manifest if w.get("key") in train_keys_set],
        ROOT / "data" / "canonical", max_samples=n_weak_samples,
    )
    weak_val = materialize_weak_samples(
        [w for w in weak_manifest if w.get("key") in val_keys_set],
        ROOT / "data" / "canonical", max_samples=max(1, n_weak_samples // 4),
    )

    aug_cfg = dict(train_cfg["augment"])
    # ShadingDataset reads its weak-sample loss weight from aug_cfg (it's never
    # given loss_cfg) - wire the actual documented knob in, rather than letting
    # it silently fall back to a hardcoded default (section 6b: "low loss weight").
    aug_cfg["weak_sample_weight"] = train_cfg["loss"]["weak_label_weight"]
    train_ds = ShadingDataset(
        train_clean, weak_train, ROOT / "data" / "canonical",
        n_samples=n_train_samples, aug_cfg=aug_cfg, augment=True, seed=0,
    )
    # No augmentation on val: validation must measure the model, not the noise.
    val_ds = ShadingDataset(
        val_clean, weak_val, ROOT / "data" / "canonical",
        n_samples=n_val_samples, aug_cfg=aug_cfg, augment=False, seed=1,
    )
    logger.info(
        "datasets: train=%d samples from %d clean + %d weak | val=%d from %d clean + %d weak",
        n_train_samples, len(train_clean), len(weak_train),
        n_val_samples, len(val_clean), len(weak_val),
    )
    return train_ds, val_ds


def _resolve_device(requested: str) -> str:
    import torch

    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "--device cuda requested but CUDA is not available. Run on a GPU runtime "
            "(Colab) or pass --device cpu (slow; not recommended for a real run)."
        )
    return requested


def cmd_train(args):
    """Stages 6-7: the real training run (section 8)."""
    from src.model.train import run_training

    cfg = _load_configs()
    train_cfg = cfg["train"]
    full = train_cfg["full_run"]
    device = _resolve_device(args.device)

    train_ds, val_ds = _build_datasets(
        train_cfg, full["n_train_samples"], full["n_val_samples"], full["n_weak_samples"]
    )

    optim_cfg = dict(train_cfg["optim"])
    if args.epochs is not None:
        optim_cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        optim_cfg["batch_size"] = args.batch_size

    # The dataloader feeds the GPU; with 0 workers the GPU starves (see configs/train.yaml).
    n_cpu = os.cpu_count() or 1
    workers = args.num_workers if args.num_workers is not None else min(optim_cfg.get("num_workers", 4), n_cpu)

    logger.info("training on %s: %d epochs (early-stopping patience %d), batch %d, %d dataloader workers (%d vCPU)",
                device, optim_cfg["epochs"], optim_cfg["early_stopping_patience"],
                optim_cfg["batch_size"], workers, n_cpu)
    result = run_training(
        train_ds, val_ds, train_cfg["model"], train_cfg["loss"], optim_cfg,
        ROOT / "results" / "train", device=device, num_workers=workers,
    )
    print(json.dumps(result, indent=2))
    logger.info("next: python cli.py infer --checkpoint %s/best.pt", result["run_dir"])


def cmd_smoke_train(args):
    from src.model.train import run_training

    cfg = _load_configs()
    train_cfg = cfg["train"]
    smoke_cfg = train_cfg["smoke_test"]

    logger.warning(
        "smoke-train is a plumbing check, NOT a training run - it produces a degenerate "
        "model (constant output, false-shading rate 1.0). Use `train` for real results."
    )
    train_ds, val_ds = _build_datasets(
        train_cfg, smoke_cfg["n_samples"], max(4, smoke_cfg["n_samples"] // 4),
        smoke_cfg.get("n_weak_samples", 8),
    )

    optim_cfg = dict(train_cfg["optim"])
    optim_cfg["epochs"] = smoke_cfg["epochs"]
    optim_cfg["batch_size"] = smoke_cfg["batch_size"]

    result = run_training(train_ds, val_ds, train_cfg["model"], train_cfg["loss"], optim_cfg, ROOT / "results" / "train", device="cpu")
    print(json.dumps(result, indent=2))


def _auto_device(requested: str | None) -> str:
    """'auto' (default) -> cuda when available, else cpu. Results are identical
    either way; the GPU is purely a speed choice (4886 modules on CPU is slow)."""
    if requested and requested != "auto":
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def cmd_infer(args):
    from src.pipeline import run_infer_aggregate_qa

    cfg = _load_configs()
    result = run_infer_aggregate_qa(
        ROOT / "data" / "canonical", args.checkpoint, cfg["train"]["model"], cfg["module_type"], ROOT,
        device=_auto_device(args.device), limit=args.limit,
    )
    print(json.dumps(result, indent=2))


def cmd_evaluate(args):
    from src.io_utils import read_json, write_json
    from src.pipeline import run_evaluation

    cfg = _load_configs()
    clean_keys = read_json(ROOT / "data" / "synthetic" / "clean_keys.json")
    weak_manifest = read_json(ROOT / "data" / "synthetic" / "weak_manifest.json")
    splits = read_json(ROOT / "data" / "synthetic" / "splits.json")

    result = run_evaluation(ROOT / "data" / "canonical", args.checkpoint, cfg["train"]["model"], clean_keys, weak_manifest, splits, device=_auto_device(args.device))
    print(json.dumps(result, indent=2))
    write_json(result, ROOT / "results" / "evaluation_report.json")


def main():
    parser = argparse.ArgumentParser(description="PSC Characterization pipeline runner")
    sub = parser.add_subparsers(dest="command", required=True)

    p1 = sub.add_parser("stage1-2", help="Stage 1 (canonicalize) + Stage 2 (quality gate)")
    p1.add_argument("--solar-park-module-level-segmentation-root", dest="segmentation_root", required=True)
    p1.add_argument("--limit", type=int, default=None, help="process only the first N frames (dev/testing)")
    p1.set_defaults(func=cmd_stage1_2)

    p2 = sub.add_parser("stage3-4", help="Stage 3 (photometric reference) + Stage 4b prep")
    p2.add_argument("--solar-park-module-level-segmentation-root", dest="segmentation_root", required=True)
    p2.set_defaults(func=cmd_stage3_4)

    p3 = sub.add_parser("make-splits", help="Stage 5 (contiguous time-block splits)")
    p3.set_defaults(func=cmd_make_splits)

    p4 = sub.add_parser("train", help="Stages 6-7 FULL training run (use this; GPU recommended)")
    p4.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p4.add_argument("--epochs", type=int, default=None, help="override configs/train.yaml optim.epochs")
    p4.add_argument("--batch-size", type=int, default=None, help="override configs/train.yaml optim.batch_size")
    p4.add_argument("--num-workers", type=int, default=None, help="dataloader workers (default: min(config, vCPU count))")
    p4.set_defaults(func=cmd_train)

    p4b = sub.add_parser("smoke-train", help="plumbing check only - produces a degenerate model")
    p4b.set_defaults(func=cmd_smoke_train)

    p5 = sub.add_parser("infer", help="Stage 8-9 (inference + matrix aggregation + QA)")
    p5.add_argument("--checkpoint", required=True)
    p5.add_argument("--limit", type=int, default=None)
    p5.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                    help="auto = cuda when available (same results, just faster)")
    p5.set_defaults(func=cmd_infer)

    p6 = sub.add_parser("evaluate", help="Stage 10-11 (false-shading rate, OOD, baseline)")
    p6.add_argument("--checkpoint", required=True)
    p6.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p6.set_defaults(func=cmd_evaluate)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
