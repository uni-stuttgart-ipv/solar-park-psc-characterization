"""Regenerate a training-run's loss_curves.png from its existing
history.json - no retraining needed. Useful for re-plotting past runs (e.g.
before this tool existed) or for a quick one-off with a custom title.

Usage:
    python tools/plot_training_history.py results/train/20260714T123236Z
    python tools/plot_training_history.py results/train/20260714T123236Z --out my_figure.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.plots import plot_training_history  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="e.g. results/train/20260714T123236Z")
    ap.add_argument("--out", default=None, help="defaults to <run_dir>/loss_curves.png")
    ap.add_argument("--label", default=None, help="defaults to 'run: <run_dir> | epochs: N'")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    history = json.loads((run_dir / "history.json").read_text())
    out_path = Path(args.out) if args.out else run_dir / "loss_curves.png"
    label = args.label if args.label else f"run: {run_dir} | epochs: {len(history)}"

    plot_training_history(history, out_path, run_label=label)
    print(f"wrote {out_path} ({len(history)} epochs, heads: {list(history[0]['train'].keys()) if history else []})")


if __name__ == "__main__":
    main()
