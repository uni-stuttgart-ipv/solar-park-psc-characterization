"""Stage 4 figure: one clean canonical module -> every synthetic
label type (shadow, reflection, obstruction, degradation), with the exact
ground truth shown alongside. Runs the ACTUAL Stage 4 compositing code.

Usage:
    python tools/plot_stage4_label_gallery.py --key <clean_key> --seed 0
    python tools/plot_stage4_label_gallery.py  # picks the first clean_keys.json entry
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import load_canonical_module  # noqa: E402
from src.eval.plots import plot_stage4_label_gallery  # noqa: E402
from src.io_utils import read_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--canonical-root", default="data/canonical")
    ap.add_argument("--clean-keys", default="data/synthetic/clean_keys.json")
    ap.add_argument("--key", default=None, help="a specific clean module key; default: first in clean_keys.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/diagnostics/stage4_label_gallery.png")
    args = ap.parse_args()

    key = args.key
    if key is None:
        clean_keys = read_json(args.clean_keys)
        if not clean_keys:
            raise RuntimeError(f"{args.clean_keys} is empty - run stage3-4 first, or pass --key explicitly")
        key = clean_keys[0]

    rgb, valid = load_canonical_module(key, args.canonical_root)
    plot_stage4_label_gallery(rgb, valid, args.out, seed=args.seed, title=f"Stage 4 synthetic labels - source: {key}")
    print(f"wrote {args.out} (source module: {key})")


if __name__ == "__main__":
    main()
