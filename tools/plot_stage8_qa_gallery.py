"""Stage 8-9 figure: several real modules' QA overlays side by side.
Runs the ACTUAL Stage 8 (inference) + Stage 9 (matrix/overlay) code -
src.model.infer.infer_module + src.qa.overlay.render_qa_overlay.

CAUTION: output quality is entirely a function of the checkpoint you point
this at. Before the real training run completes, any checkpoint on disk is
either a smoke-test (documented as producing a degenerate, constant output)
or an earlier run trained under settings since found to be wrong - fine for
proving this tool works end to end, not a result to report. Re-run this
after the real training run for anything meant to be shared.

Usage:
    python tools/plot_stage8_qa_gallery.py --checkpoint results/train/<run_id>/best.pt \
        --keys KEY1 KEY2 KEY3 KEY4
    python tools/plot_stage8_qa_gallery.py --checkpoint ... --n-auto 4   # auto-picks n accepted modules
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import load_canonical_module  # noqa: E402
from src.eval.plots import plot_stage8_qa_gallery  # noqa: E402
from src.io_utils import load_yaml  # noqa: E402
from src.matrix.aggregate import aggregate_degradation_matrix, aggregate_matrix  # noqa: E402
from src.model.infer import infer_module, load_checkpoint  # noqa: E402
from src.qa.overlay import render_qa_overlay  # noqa: E402


def _auto_pick_keys(canonical_root: Path, n: int) -> list:
    """Picks n module keys spread across every campaign present, not just
    the first n alphabetically. A plain sorted(...)[:n] is a real bug here:
    keys are "<campaign_id>__<stem>__<panel_id>", and "2025-11" sorts before
    "2026-06" - taking the first n would silently only ever return Nov-2025
    modules, never June-2026, regardless of n."""
    accepted = sorted(p.name for p in (canonical_root / "accepted").iterdir())
    by_campaign = {}
    for key in accepted:
        campaign_id = key.split("__", 1)[0]
        by_campaign.setdefault(campaign_id, []).append(key)

    campaigns = sorted(by_campaign)
    picked = []
    i = 0
    while len(picked) < n and any(by_campaign.values()):
        campaign_id = campaigns[i % len(campaigns)]
        if by_campaign[campaign_id]:
            picked.append(by_campaign[campaign_id].pop(0))
        i += 1
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--canonical-root", default="data/canonical")
    ap.add_argument("--train-config", default="configs/train.yaml")
    ap.add_argument("--keys", nargs="*", default=None)
    ap.add_argument("--n-auto", type=int, default=4, help="used if --keys is omitted")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="results/diagnostics/stage8_qa_gallery.png")
    args = ap.parse_args()

    print("CAUTION: this figure's quality is entirely a function of the checkpoint given - "
          "see this script's module docstring before sharing the output.")

    canonical_root = Path(args.canonical_root)
    keys = args.keys if args.keys else _auto_pick_keys(canonical_root, args.n_auto)
    if not keys:
        raise RuntimeError(f"no modules found under {canonical_root}/accepted - run stage1-2 first")

    model_cfg = load_yaml(args.train_config)["model"]
    model = load_checkpoint(args.checkpoint, model_cfg, device=args.device)

    items = []
    for key in keys:
        rgb, valid = load_canonical_module(key, canonical_root)
        result = infer_module(model, rgb, valid, device=args.device)
        preview = aggregate_matrix(result["shading_map"], result["class_map"], valid, 8, 20)
        deg_preview = aggregate_degradation_matrix(result["degradation_map"], result["class_map"], valid, 8, 20)
        overlay = render_qa_overlay(rgb, result["shading_map"], preview["matrix"], degradation_matrix=deg_preview["matrix"])
        items.append({"label": key, "overlay": overlay})

    plot_stage8_qa_gallery(items, args.out, title=f"Stage 8-9 - checkpoint: {args.checkpoint}")
    print(f"wrote {args.out} ({len(items)} modules)")


if __name__ == "__main__":
    main()
