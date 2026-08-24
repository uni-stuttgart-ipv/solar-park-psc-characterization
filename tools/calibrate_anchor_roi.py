"""Dev-only calibration tool for Stage 3's in-scene exposure anchor (section 5.1).

configs/site.yaml ships a first-pass, visually-eyeballed anchor_roi per
campaign. This script measures it instead: stacks a sample of a campaign's
raw rectified frames, computes per-pixel temporal variance of linearized
luminance, and reports which border strip (left/right/top/bottom) is most
static (lowest variance) - that is the real in-scene anchor candidate
(concrete wall / mounting rails, per configs/site.yaml's own description), since a
constant-reflectance surface's apparent brightness should barely move
frame-to-frame except for the camera's own AE gain shifts, which are exactly
what Stage 3 wants to measure via this ROI.

Usage:
    python tools/calibrate_anchor_roi.py --campaign 2025-11 \\
        --raw-dir ../solar-park-module-level-segmentation/raw/input_rect_rgba \\
        --site-config configs/site.yaml --n-samples 15
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.campaigns import get_campaign_cfg  # noqa: E402
from src.io_utils import load_yaml  # noqa: E402
from src.photometry.reference import linearize, luminance  # noqa: E402


def _stem_date(path: Path):
    # Module Level Segmentation stems look like 20251103T110305Z_000000_rect_rgba.png
    stem = path.name.split("T")[0]
    return datetime.strptime(stem, "%Y%m%d").date()


def _strip_bounds(h: int, w: int, strip_frac: float) -> dict:
    lw = max(1, int(round(w * strip_frac)))
    lh = max(1, int(round(h * strip_frac)))
    return {
        "left": (0, h, 0, lw),
        "right": (0, h, w - lw, w),
        "top": (0, lh, 0, w),
        "bottom": (h - lh, h, 0, w),
    }


def calibrate(campaign_id: str, raw_dir: Path, site_cfg: dict, n_samples: int, strip_frac: float) -> dict:
    camp = get_campaign_cfg(campaign_id, site_cfg)
    lo = datetime.strptime(camp["date_range"][0], "%Y-%m-%d").date()
    hi = datetime.strptime(camp["date_range"][1], "%Y-%m-%d").date()

    candidates = sorted(
        p for p in Path(raw_dir).glob("*_rect_rgba.png") if lo <= _stem_date(p) <= hi
    )
    if not candidates:
        raise ValueError(f"No frames found for campaign {campaign_id} under {raw_dir}")

    step = max(1, len(candidates) // n_samples)
    sample_paths = candidates[::step][:n_samples]

    from src.io_utils import load_rgb

    stack = None
    for i, p in enumerate(sample_paths):
        rgb = load_rgb(p)
        lin_lum = luminance(linearize(rgb))
        if stack is None:
            stack = np.zeros((len(sample_paths),) + lin_lum.shape, dtype=np.float64)
        stack[i] = lin_lum

    variance_map = stack.var(axis=0)
    h, w = variance_map.shape
    strips = _strip_bounds(h, w, strip_frac)

    scores = {}
    for name, (y0, y1, x0, x1) in strips.items():
        scores[name] = float(variance_map[y0:y1, x0:x1].mean())

    best = min(scores, key=scores.get)
    y0, y1, x0, x1 = strips[best]
    roi_frac = [x0 / w, y0 / h, x1 / w, y1 / h]

    return {
        "campaign_id": campaign_id,
        "n_samples": len(sample_paths),
        "frame_shape": [h, w],
        "strip_variance_scores": scores,
        "recommended_strip": best,
        "recommended_anchor_roi": roi_frac,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--site-config", default="configs/site.yaml")
    parser.add_argument("--n-samples", type=int, default=15)
    parser.add_argument("--strip-frac", type=float, default=0.15)
    parser.add_argument("--write", action="store_true", help="write the recommended ROI back into site.yaml")
    args = parser.parse_args()

    site_cfg = load_yaml(args.site_config)
    result = calibrate(args.campaign, Path(args.raw_dir), site_cfg, args.n_samples, args.strip_frac)

    print(f"campaign={result['campaign_id']} n_samples={result['n_samples']} frame_shape={result['frame_shape']}")
    for name, score in sorted(result["strip_variance_scores"].items(), key=lambda kv: kv[1]):
        print(f"  {name:8s} variance={score:.6f}")
    print(f"recommended: {result['recommended_strip']} -> anchor_roi={result['recommended_anchor_roi']}")

    if args.write:
        import yaml

        for camp in site_cfg["campaigns"]:
            if camp["id"] == args.campaign:
                camp["anchor_roi"] = [round(v, 4) for v in result["recommended_anchor_roi"]]
        with open(args.site_config, "w") as f:
            yaml.safe_dump(site_cfg, f, sort_keys=False)
        print(f"wrote calibrated anchor_roi into {args.site_config}")


if __name__ == "__main__":
    main()
