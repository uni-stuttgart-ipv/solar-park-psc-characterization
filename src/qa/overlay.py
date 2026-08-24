"""Stage 9 - QA overlay (section 10): cutout + relative-irradiance heatmap + grid
+ printed cell values. Mirrors Module Level Segmentation's `qa_overlay.png` philosophy - every
result is visually checkable.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..matrix.aggregate import MASKED, per_pixel_matrix, relative_irradiance
from ..matrix.grid import cell_bounds

# Below this cell height/width (px), a printed 2-3 digit number or a drawn
# grid line stops being legible and just adds noise - true at grid_rows=91
# (~2.20px/strip). Skip that rendering per-cell rather than drawing illegible
# clutter; the color heatmap alone still carries the information there.
_MIN_CELL_PX_FOR_TEXT = 14
_MIN_CELL_PX_FOR_GRIDLINE = 6

# A cell whose aggregated degradation severity (0-100, from
# aggregate_degradation_matrix) meets or exceeds this gets a distinct border
# color instead of the default white grid line - a separate visual channel
# from the shading heatmap, since degradation is an independent signal (a
# cell can be both shaded AND degraded at once).
_DEGRADATION_THRESHOLD = 30
_DEGRADATION_COLOR = (255, 140, 0)  # orange - distinct from white gridlines and the VIRIDIS heatmap


_LEGEND_STRIP_H = 26       # base footer strip height (colorbar row + resolution-note row)
_LEGEND_ROW_DEGRADATION_H = 15  # extra row height when the degradation-border key is also shown


def render_qa_overlay(
    rgb_u8: np.ndarray,
    shading_map: np.ndarray,
    matrix: list = None,
    heatmap_alpha: float = 0.45,
    degradation_matrix: list = None,
) -> np.ndarray:
    """Returns an (H + legend_strip_h, W, 3) uint8 RGB composite image: the
    (H, W) heatmap/grid on top - at the FULL native resolution of shading_map,
    never averaged - plus a dedicated legend footer strip below it (never
    overlapping grid cells/numbers, unlike blending the legend into the image
    itself). legend_strip_h is _LEGEND_STRIP_H, plus _LEGEND_ROW_DEGRADATION_H
    when degradation_matrix is given.

    matrix: optional grid_rows x grid_cols list of int|None, in RELATIVE
    IRRADIANCE (100 = full reference irradiance/unshaded, 0 = fully blocked).
    The STORED per-pixel matrix (src.matrix.aggregate.per_pixel_matrix) is too
    fine to print numbers on (cells below _MIN_CELL_PX_FOR_TEXT get silently
    skipped) - pass a coarser DISPLAY-ONLY preview instead (e.g. the caller's
    aggregate_matrix() call at a small fixed grid size such as 8x20; see
    src.pipeline.run_infer_aggregate_qa's _PREVIEW_GRID_ROWS/_COLS). Omit (or
    pass None) to render the heatmap alone with no grid/cell annotations.

    degradation_matrix: optional, same shape as matrix, 0-100 severity from
    src.matrix.aggregate.aggregate_degradation_matrix. When given, cells at or
    above _DEGRADATION_THRESHOLD get an orange border instead of white, and a
    legend entry explains it.
    """
    h, w = shading_map.shape
    grid_rows = len(matrix) if matrix else 0
    grid_cols = len(matrix[0]) if grid_rows else 0

    # Same function as src.matrix.aggregate's matrix/map outputs (never a
    # second, independently-written "1 - shading" here) - the heatmap color
    # and the printed grid numbers are guaranteed to agree, and this heatmap
    # is rendered at the image's NATIVE per-pixel resolution (shading_map is
    # H x W, never pre-averaged) - only the printed numbers/gridlines below
    # are drawn at the coarser preview grid, for legibility.
    heat_u8 = np.clip(relative_irradiance(shading_map) * 255.0, 0, 255).astype(np.uint8)
    # VIRIDIS: perceptually uniform and colorblind-safe, unlike JET's false banding.
    heat_color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_VIRIDIS)  # BGR
    heat_color_rgb = cv2.cvtColor(heat_color, cv2.COLOR_BGR2RGB)

    base = rgb_u8.astype(np.float32)
    overlay = (base * (1 - heatmap_alpha) + heat_color_rgb.astype(np.float32) * heatmap_alpha)
    overlay = np.clip(overlay, 0, 255).astype(np.uint8).copy()

    cells = cell_bounds(h, w, grid_rows, grid_cols) if grid_rows and grid_cols else []
    for cell in cells:
        y0, y1, x0, x1 = cell["y0"], cell["y1"], cell["x0"], cell["x1"]
        cell_h, cell_w = y1 - y0, x1 - x0

        degraded = False
        if degradation_matrix is not None:
            deg_value = degradation_matrix[cell["row"]][cell["col"]]
            degraded = deg_value is not None and deg_value >= _DEGRADATION_THRESHOLD

        if min(cell_h, cell_w) >= _MIN_CELL_PX_FOR_GRIDLINE:
            border_color = _DEGRADATION_COLOR if degraded else (255, 255, 255)
            border_thickness = 2 if degraded else 1
            cv2.rectangle(overlay, (x0, y0), (x1 - 1, y1 - 1), border_color, border_thickness)

        if min(cell_h, cell_w) < _MIN_CELL_PX_FOR_TEXT:
            continue

        value = matrix[cell["row"]][cell["col"]]
        # Printed as a 0.00-1.00 fraction for the human reading the overlay -
        # `value` itself stays the 0-100 int aggregate_matrix already returns,
        # so _DEGRADATION_THRESHOLD's comparison above is untouched.
        text = "x" if value is None else f"{value / 100:.2f}"
        cx = x0 + (x1 - x0) // 2
        cy = y0 + (y1 - y0) // 2
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.32
        (tw, th), _ = cv2.getTextSize(text, font, scale, 1)
        cv2.putText(
            overlay, text, (max(0, cx - tw // 2), min(h - 1, cy + th // 2)),
            font, scale, (0, 0, 0), 2, cv2.LINE_AA,
        )
        cv2.putText(
            overlay, text, (max(0, cx - tw // 2), min(h - 1, cy + th // 2)),
            font, scale, (255, 255, 255), 1, cv2.LINE_AA,
        )

    legend = _build_legend_strip(
        w, h, grid_rows, grid_cols, show_degradation=degradation_matrix is not None,
    )
    return np.concatenate([overlay, legend], axis=0)


def render_qa_overlay_full_numeric(
    rgb_u8: np.ndarray,
    shading_map: np.ndarray,
    class_map: np.ndarray,
    valid_mask: np.ndarray,
    cell_px: int = 14,
    heatmap_alpha: float = 0.45,
) -> np.ndarray:
    """Upscales EVERY pixel of shading_map into its own cell_px x cell_px
    block and prints that exact pixel's relative-irradiance number inside
    it - literally one printed number per stored per-pixel value, not a
    coarser preview average like render_qa_overlay's grid.

    This exists on explicit request (supervisor wants every one of the
    H x W stored values visible on the overlay itself, not just encoded as
    color) - it is NOT the default Stage 9 output and is expensive on both
    axes: output size is (H*cell_px, W*cell_px, 3) - e.g. 200x512 at
    cell_px=14 is 2800x7168px (~20 megapixels, several MB per PNG even
    compressed), and render time scales with H*W (~2 cv2.putText calls per
    pixel - a few seconds for one module on CPU; at ~4,900 modules that is
    hours of rendering and tens of GB of storage, not something to run as
    part of the routine per-frame Stage 9 pass). cell_px=14 is
    _MIN_CELL_PX_FOR_TEXT - the smallest block a 2-3 digit number is still
    legible in; going smaller defeats the purpose.
    """
    h, w = shading_map.shape
    matrix_u8 = per_pixel_matrix(shading_map, class_map, valid_mask)  # 0-100, MASKED(255)=unmeasurable

    heat_u8 = np.clip(relative_irradiance(shading_map) * 255.0, 0, 255).astype(np.uint8)
    heat_color_rgb = cv2.cvtColor(cv2.applyColorMap(heat_u8, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)
    base = rgb_u8.astype(np.float32)
    blended = np.clip(base * (1 - heatmap_alpha) + heat_color_rgb.astype(np.float32) * heatmap_alpha, 0, 255)
    blended = blended.astype(np.uint8)

    # Upscale the whole blended heatmap in one call (nearest-neighbor - each
    # source pixel becomes a solid cell_px block, no interpolation blur),
    # THEN draw one number per block - the expensive per-pixel loop below is
    # unavoidable (cv2.putText has no batched form), everything else is not.
    big = cv2.resize(blended, (w * cell_px, h * cell_px), interpolation=cv2.INTER_NEAREST).copy()

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = cell_px / 34.0  # tuned so a 2-3 char string ("97"/"x") fits inside one cell_px block

    for y in range(h):
        for x in range(w):
            v = matrix_u8[y, x]
            text = "x" if v == MASKED else str(int(v))
            cx = x * cell_px + cell_px // 2
            cy = y * cell_px + cell_px // 2
            (tw, th), _ = cv2.getTextSize(text, font, scale, 1)
            org = (cx - tw // 2, cy + th // 2)
            cv2.putText(big, text, org, font, scale, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(big, text, org, font, scale, (255, 255, 255), 1, cv2.LINE_AA)

    return big


def _build_legend_strip(
    w: int, full_h: int, grid_rows: int, grid_cols: int, show_degradation: bool = False,
) -> np.ndarray:
    """Builds a standalone footer strip - colorbar + label, a resolution
    note, and optionally a degradation-border key - kept OFF the
    heatmap/grid canvas entirely so it never overlaps a real cell's border or
    printed value (the previous in-image blended legend could sit on top of
    the grid's own bottom rows once the grid spans edge-to-edge).

    The resolution note exists because the heatmap color and the printed
    grid numbers are NOT the same resolution: the heatmap is the true
    per-pixel prediction (full_h x w), while the printed numbers/gridlines
    are a coarser grid_rows x grid_cols DISPLAY-ONLY average, purely for
    legibility (see src.pipeline's _PREVIEW_GRID_ROWS/_COLS) - stated
    explicitly here so this image is never mistaken for a claim that the
    stored data itself is only grid_rows x grid_cols.
    """
    strip_h = _LEGEND_STRIP_H + (_LEGEND_ROW_DEGRADATION_H if show_degradation else 0)
    strip = np.full((strip_h, w, 3), 24, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.32

    bar_w, bar_h = min(140, w // 3), 8
    x0, y0 = 6, 4
    ramp = np.linspace(0, 255, bar_w, dtype=np.uint8).reshape(1, -1)
    ramp_color = cv2.cvtColor(cv2.applyColorMap(ramp, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)
    strip[y0:y0 + bar_h, x0:x0 + bar_w] = np.repeat(ramp_color, bar_h, axis=0)

    label_x = x0 + bar_w + 8
    label = "0.0 <- rel. irradiance -> 1.0"
    cv2.putText(strip, label, (label_x, y0 + bar_h), font, scale, (255, 255, 255), 1, cv2.LINE_AA)

    res_y = y0 + bar_h + 10
    res_note = (
        f"heatmap: {full_h}x{w}px full-resolution  |  "
        f"grid numbers: {grid_rows}x{grid_cols} preview average (display only)"
        if grid_rows and grid_cols else f"heatmap: {full_h}x{w}px full-resolution"
    )
    cv2.putText(strip, res_note, (x0, res_y), font, scale, (200, 200, 200), 1, cv2.LINE_AA)

    if show_degradation:
        swatch = 9
        sx0, sy0 = x0, res_y + 8
        cv2.rectangle(strip, (sx0, sy0), (sx0 + swatch, sy0 + swatch), _DEGRADATION_COLOR, -1)
        label2 = f"border >= {_DEGRADATION_THRESHOLD}% = degraded"
        cv2.putText(strip, label2, (sx0 + swatch + 6, sy0 + swatch), font, scale, (255, 255, 255), 1, cv2.LINE_AA)

    return strip

