"""Stage 10 figure: every metric in an evaluation_report.json, laid
out as one figure. Renders whatever is actually present - an older report
(predating synthetic_holdout_eval) shows placeholders for the newer panels
rather than crashing or fabricating numbers.

Usage:
    python tools/plot_stage10_evaluation.py results/evaluation_report.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.plots import plot_stage10_evaluation  # noqa: E402
from src.io_utils import read_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("report", nargs="?", default="results/evaluation_report.json")
    ap.add_argument("--out", default=None)
    ap.add_argument("--title", default="", help="optional suptitle (default: none - LaTeX \\caption carries this)")
    args = ap.parse_args()

    report_path = Path(args.report)
    report = read_json(report_path)
    out = Path(args.out) if args.out else report_path.parent / "evaluation_charts.png"

    missing = [
        k for k in ("synthetic_holdout_eval",) if k not in report
    ]
    if missing:
        print(f"NOTE: {report_path} predates {missing} - those panels will show placeholders. "
              "Re-run `cli.py evaluate` with the current code for the full figure.")

    plot_stage10_evaluation(report, out, title=args.title)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
