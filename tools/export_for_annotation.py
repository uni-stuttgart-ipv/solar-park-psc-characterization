"""Export canonical module cutouts for hand-annotation in Roboflow (section 6c).

The hand-annotated set is the ONLY ground truth in PSC Characterization - the model is trained
purely on synthetic composites + weak labels, so this set is what makes the
evaluation honest. Two rules follow, and both are enforced here rather than left
to the annotator:

1. **Test blocks only.** Images are drawn exclusively from `splits.json`'s `test`
   and `test_ood` partitions. Annotating a module that the model trained on would
   silently inflate every reported score.

2. **Shading diversity.** ~80 clear-sky modules would teach the evaluation nothing.
   Candidates are ranked by their weak-label shading spread (from Stage 3), so the
   export is biased toward modules that actually contain shadows / cloud reflections,
   with a deliberate slice of clear ones retained to measure the false-shading rate
   (section 11 - the metric that must come out ~0).

Usage:
    python tools/export_for_annotation.py --n 80 --n-ood 20

Output:
    data/annotated/to_label/<key>.png   - upload this folder to Roboflow
    data/annotated/to_label_manifest.json

Then, in Roboflow:
    - project type: Instance Segmentation (polygons, not boxes)
    - classes, spelled EXACTLY: shadow, glare, invalid   (see src/eval/metrics.py)
    - anything not drawn on is implicitly `lit` - do not annotate lit regions
    - export as COCO Segmentation (JSON) -> save into data/annotated/
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.io_utils import read_json, write_json  # noqa: E402

CANONICAL = ROOT / "data" / "canonical"
OUT_DIR = ROOT / "data" / "annotated" / "to_label"


def _module_dir(key: str) -> Path | None:
    for bucket in ("accepted", "review"):
        d = CANONICAL / bucket / key
        if d.is_dir():
            return d
    return None


def _shading_spread(key: str, weak_index: dict) -> float:
    """Proxy for 'is anything interesting happening on this module'.

    Uses the Stage-3 weak shading map: its p95-p5 spread is high when part of the
    module is dark and part is lit (a shadow edge), and near zero when the module
    is uniformly lit OR uniformly dark. Weak labels are noisy - that is fine, this
    only ranks candidates for a human to look at, it never becomes a label.

    Returns -1.0 when the module has no weak label (its sun-position bin has not
    accumulated enough history for an `i_ref` yet) - such modules are simply not
    rankable and are dropped from the candidate pool.
    """
    from src.data.dataset import load_canonical_module
    from src.labels.weak import build_weak_label

    entry = weak_index.get(key)
    if entry is None:
        return -1.0
    rgb, valid = load_canonical_module(key, CANONICAL)
    shading, _class_map = build_weak_label(
        rgb, valid, entry["frame_anchor_luminance"], entry["i_ref"]
    )
    if shading is None:
        return -1.0
    s = shading[valid & ~np.isnan(shading)]
    if s.size < 100:
        return -1.0
    return float(np.percentile(s, 95) - np.percentile(s, 5))


def select(split_records: list, n: int, weak_index: dict, clear_frac: float = 0.25) -> list:
    """Rank by shading spread; keep a `clear_frac` slice of low-spread modules.

    The clear ones are not filler - they are what the false-shading-rate metric
    (section 11) is computed on. Without them we could not prove the model does not
    hallucinate shadows on a sunny module.
    """
    scored = [(k, _shading_spread(k, weak_index)) for k in (r["key"] for r in split_records)]
    scored = [(k, s) for k, s in scored if s >= 0]
    if not scored:
        return []
    scored.sort(key=lambda kv: kv[1], reverse=True)

    n_clear = int(round(n * clear_frac))
    n_shaded = n - n_clear
    picked = scored[:n_shaded] + scored[-n_clear:] if n_clear else scored[:n_shaded]
    # de-dup in case the two slices overlap on a small split
    seen, out = set(), []
    for k, s in picked:
        if k not in seen:
            seen.add(k)
            out.append({"key": k, "shading_spread": round(s, 4)})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=80, help="images from the held-out TEST blocks")
    ap.add_argument("--n-ood", type=int, default=20, help="images from the Nov-2025 OOD campaign")
    ap.add_argument("--clear-frac", type=float, default=0.25,
                    help="fraction of clear/low-spread modules to retain (for the false-shading metric)")
    args = ap.parse_args()

    splits = read_json(ROOT / "data" / "synthetic" / "splits.json")
    test, ood = splits.get("test", []), splits.get("test_ood", [])
    if not test:
        raise SystemExit("splits.json has no `test` partition - run `python cli.py make-splits` first.")

    weak_index = {w["key"]: w for w in read_json(ROOT / "data" / "synthetic" / "weak_manifest.json")}

    n = min(args.n, len(test))
    n_ood = min(args.n_ood, len(ood))
    if n < args.n:
        print(f"NOTE: test split only holds {len(test)} modules; exporting all {n}.")

    print(f"scoring {len(test)} test + {len(ood)} OOD modules by shading spread...")
    picked = [dict(r, split="test") for r in select(test, n, weak_index, args.clear_frac)]
    picked += [dict(r, split="test_ood") for r in select(ood, n_ood, weak_index, args.clear_frac)]
    if not picked:
        raise SystemExit("no rankable modules in the test splits - check data/synthetic/weak_manifest.json")

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)

    for rec in picked:
        src = _module_dir(rec["key"])
        if src is None:
            continue
        shutil.copyfile(src / "rgb.png", OUT_DIR / f"{rec['key']}.png")

    write_json(
        {
            "n_exported": len(picked),
            "source": "splits.json test + test_ood ONLY (never train/val - section 6c)",
            "classes": ["shadow", "glare", "invalid"],
            "roboflow_project_type": "Instance Segmentation",
            "export_format": "COCO Segmentation (JSON) -> data/annotated/",
            "images": picked,
        },
        ROOT / "data" / "annotated" / "to_label_manifest.json",
    )

    n_shaded = sum(1 for p in picked if p["shading_spread"] > 0.15)
    print(f"\nexported {len(picked)} images -> {OUT_DIR}")
    print(f"  ~{n_shaded} look like they contain shading; the rest are clear "
          f"(needed for the false-shading-rate metric)")
    print("\nNext:")
    print("  1. Upload that folder to a Roboflow *Instance Segmentation* project")
    print("  2. Classes, spelled exactly: shadow / glare / invalid  (don't annotate 'lit')")
    print("  3. Export 'COCO Segmentation' JSON into data/annotated/")
    print("  4. python cli.py evaluate --checkpoint results/train/<run>/best.pt")


if __name__ == "__main__":
    main()
