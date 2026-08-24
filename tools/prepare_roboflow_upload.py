"""Dev-only staging tool for section 6c's hand-annotated Roboflow set.

Roboflow's uploader rejects a folder containing rgb.png + valid_mask.png +
record.json together (it mistakes valid_mask.png for a segmentation-mask
import and refuses the batch) and every module's RGB file is named the same
thing (rgb.png), so dragging canonical folders in directly both breaks the
upload and would try to pull in every accepted module rather than the
~50-100 curated ones section 6c calls for.

This copies just the RGB image for a curated, diverse selection into one
flat folder with unique filenames, ready to drag into Roboflow.

Selection logic: draws from data/synthetic/splits.json's 'test' (June,
held-out time-blocks - the split section 7 labels hand-annotated) and
'test_ood' (the entire Nov-2025 campaign - section 6c: "sampled across ...
both campaigns"). Modules a few grid-cells apart in the same frame are
near-duplicates (section 1.2), so this samples across DISTINCT FRAMES first,
then spreads across row/col within a frame, rather than picking randomly
from the flat module list (which could pick 50 modules from 3 frames).

Usage:
    python tools/prepare_roboflow_upload.py --out-dir roboflow_upload_staging \\
        --per-frame 4 --target-total 80
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.io_utils import read_json  # noqa: E402


def _find_rgb_path(key: str, canonical_root: Path):
    for bucket in ("accepted", "review", "rejected"):
        p = canonical_root / bucket / key / "rgb.png"
        if p.exists():
            return p
    return None


def _select_diverse(records: list, per_frame: int) -> list:
    """Group by (campaign_id, stem) = one frame; take up to per_frame modules
    per frame, evenly spread across the frame's own row/col range."""
    by_frame = {}
    for r in records:
        by_frame.setdefault((r["campaign_id"], r["stem"]), []).append(r)

    selected = []
    for frame_records in by_frame.values():
        frame_records = sorted(frame_records, key=lambda r: (r["row"], r["col"]))
        n = len(frame_records)
        if n <= per_frame:
            selected.extend(frame_records)
        else:
            idxs = [round(i * (n - 1) / (per_frame - 1)) for i in range(per_frame)]
            selected.extend(frame_records[i] for i in sorted(set(idxs)))
    return selected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic-dir", default="data/synthetic")
    ap.add_argument("--canonical-root", default="data/canonical")
    ap.add_argument("--out-dir", default="roboflow_upload_staging")
    ap.add_argument("--per-frame", type=int, default=4, help="max modules picked per distinct frame")
    ap.add_argument("--target-total", type=int, default=80, help="soft cap on total images staged")
    args = ap.parse_args()

    splits = read_json(Path(args.synthetic_dir) / "splits.json")
    test_records = splits.get("test", [])
    ood_records = splits.get("test_ood", [])

    test_sel = _select_diverse(test_records, args.per_frame)
    ood_sel = _select_diverse(ood_records, args.per_frame)

    combined = test_sel + ood_sel
    if len(combined) > args.target_total:
        # Trim evenly across the combined, frame-diverse list rather than
        # just truncating (which would drop the OOD half entirely since
        # test_sel is listed first).
        step = len(combined) / args.target_total
        idxs = sorted(set(round(i * step) for i in range(args.target_total)))
        combined = [combined[i] for i in idxs if i < len(combined)]

    canonical_root = Path(args.canonical_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    copied, missing = 0, []
    copied_june, copied_nov = [], []
    for r in combined:
        src = _find_rgb_path(r["key"], canonical_root)
        if src is None:
            missing.append(r["key"])
            continue
        shutil.copy2(src, out_dir / f"{r['key']}.png")
        copied += 1
        (copied_june if r["campaign_id"] != "2025-11" else copied_nov).append(r)

    print(f"staged {copied} images -> {out_dir}/")
    print(f"  from test (June, held-out blocks): {len(copied_june)} modules across "
          f"{len(set((r['campaign_id'], r['stem']) for r in copied_june))} distinct frames")
    print(f"  from test_ood (Nov-2025 campaign): {len(copied_nov)} modules across "
          f"{len(set((r['campaign_id'], r['stem']) for r in copied_nov))} distinct frames")
    if missing:
        print(f"  WARNING: {len(missing)} keys had no rgb.png found (skipped): {missing[:5]}...")
    print("\nDrag this folder's contents (images only, uniquely named) into Roboflow's upload panel.")


if __name__ == "__main__":
    main()
