"""Stage 9 - grid partition (sections 2 and 9).

The grid enters the pipeline only here, at aggregation - a post-process over
the per-pixel shading map, not a model input and not baked into any weights.
Documented as a UNIFORM GEOMETRIC PARTITION (module_type.yaml's own note),
not a strip-aligned claim, until subcell_orientation is confirmed.
"""
from __future__ import annotations

import numpy as np


def cell_bounds(canonical_h: int, canonical_w: int, grid_rows: int, grid_cols: int) -> list:
    """Return a list of dicts {row, col, y0, y1, x0, x1} tiling the canvas."""
    ys = np.linspace(0, canonical_h, grid_rows + 1).round().astype(int)
    xs = np.linspace(0, canonical_w, grid_cols + 1).round().astype(int)
    cells = []
    for r in range(grid_rows):
        for c in range(grid_cols):
            cells.append({"row": r, "col": c, "y0": int(ys[r]), "y1": int(ys[r + 1]), "x0": int(xs[c]), "x1": int(xs[c + 1])})
    return cells
