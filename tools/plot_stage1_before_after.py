"""Stage 1 figure: raw Module Level Segmentation cutout + fitted quad, next to its canonical
warp. Runs the ACTUAL Stage 1 code (src.ingest.canonicalize) on one real
module - not a redrawn illustration.

Usage:
    python tools/plot_stage1_before_after.py --solar-park-module-level-segmentation-root ../solar-park-module-level-segmentation \
        --stem 20251103T110952Z_000000_rect_rgba --panel-id M_r1_c0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.plots import plot_stage1_before_after  # noqa: E402
from src.ingest.canonicalize import canonicalize_module, compute_row_col_vectors  # noqa: E402
from src.io_utils import load_mask, load_rgba, load_yaml, read_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solar-park-module-level-segmentation-root", dest="segmentation_root", required=True, help="path to solar-park-module-level-segmentation")
    ap.add_argument("--stem", required=True, help="frame stem, e.g. 20251103T110952Z_000000_rect_rgba")
    ap.add_argument("--panel-id", required=True, help="e.g. M_r1_c0")
    ap.add_argument("--module-type-config", default="configs/module_type.yaml")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    segmentation_root = Path(args.segmentation_root)
    frame_dir = segmentation_root / "results" / "sam" / "module_cutouts" / args.stem
    instances_doc = read_json(frame_dir / "instances.json")
    meta = read_json(frame_dir / "meta.json")
    modules = instances_doc["modules"]
    m = next(mm for mm in modules if mm["panel_id"] == args.panel_id)

    raw_frame_path = segmentation_root / "raw" / "input_rect_rgba" / f"{args.stem}.png"
    frame_h, frame_w = load_rgba(raw_frame_path).shape[:2]

    cutout_rgba = load_rgba(frame_dir / "cutouts" / f"{args.panel_id}_rgba.png")
    neg_mask_full = load_mask(frame_dir / "masks_negative" / f"{args.panel_id}.png")
    cutout_pad_px = int(meta.get("config", {}).get("postprocess", {}).get("cutout_pad_px", 4))
    row_vec, col_vec = compute_row_col_vectors(modules)

    module_cfg = load_yaml(args.module_type_config)
    canon = canonicalize_module(
        cutout_rgba, neg_mask_full, m, row_vec, col_vec,
        cutout_pad_px=cutout_pad_px, frame_h=frame_h, frame_w=frame_w,
        canonical_w=module_cfg["canonical_width"], canonical_h=module_cfg["canonical_height"],
    )

    out = Path(args.out) if args.out else Path("results/diagnostics/stage1_before_after") / f"{args.stem}__{args.panel_id}.png"
    plot_stage1_before_after(
        cutout_rgba[:, :, :3], canon["corners"], canon["warped_rgb"], out,
        title=f"{args.stem} / {args.panel_id}  (method={canon['method']}, warp_iou={canon['warp_iou']:.3f})",
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
