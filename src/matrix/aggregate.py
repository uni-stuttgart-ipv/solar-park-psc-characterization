"""Stage 9 - matrix aggregation (section 9).

Per grid cell: mean predicted RELATIVE IRRADIANCE over pixels that are valid
AND NOT reflection AND NOT obstruction, rounded to an integer 0-100 (100 =
full reference irradiance / unshaded, 0 = fully blocked) - the PV-literature
convention (G/G_ref), not a shading-loss percentage. Below a valid-coverage
threshold -> null + reason - NEVER 0 for a cell we could not measure (that
would be indistinguishable from "confidently fully shaded" and would poison O03).

Every function below that touches the shading or degradation quantity goes
through relative_irradiance()/shading_measurable_mask()/
degradation_measurable_mask() - one definition per quantity, shared by the
grid-cell aggregators, the per-pixel matrix/map/exact-array outputs, and (via
src.qa.overlay) the QA heatmap, so none of them can silently disagree about
what a given pixel's value or maskedness is.

The grid-cell functions below (aggregate_matrix, aggregate_degradation_matrix)
require a confirmed physical sub-cell count to be meaningful. For this
module type, that count is NOT confirmed: the "92" in configs/module_type.yaml
is a count of P1/P2/P3 laser-scribe LINES (boundaries), not sub-cells, and the
true sub-cell count between them is unknown. Guessing a grid (92, 91, or
anything else) and averaging into it would silently discard real per-pixel
detail based on an unverified number. per_pixel_matrix / per_pixel_degradation_
matrix below sidestep that entirely: they apply the exact same relative-
irradiance conversion and masking rule as aggregate_matrix, but at native
per-pixel resolution, with no grid or coverage-threshold step.
"""
from __future__ import annotations

import numpy as np

from ..labels.synthetic import REFLECTION, OBSTRUCTION
from .grid import cell_bounds

MASKED = 255  # sentinel for "no measurement here" - outside the valid 0-100 range


def aggregate_matrix(
    shading_pred: np.ndarray,
    class_pred: np.ndarray,
    valid_mask: np.ndarray,
    grid_rows: int,
    grid_cols: int,
    min_valid_coverage: float = 0.3,
) -> dict:
    """Returns dict(matrix: grid_rows x grid_cols list of int|None,
    reasons: {"r_c": reason}, coverage: grid_rows x grid_cols list of float).
    """
    h, w = shading_pred.shape
    cells = cell_bounds(h, w, grid_rows, grid_cols)

    matrix = [[None] * grid_cols for _ in range(grid_rows)]
    coverage_grid = [[0.0] * grid_cols for _ in range(grid_rows)]
    reasons = {}

    measurable_full = shading_measurable_mask(class_pred, valid_mask)

    for cell in cells:
        r, c = cell["row"], cell["col"]
        y0, y1, x0, x1 = cell["y0"], cell["y1"], cell["x0"], cell["x1"]
        cell_size = max((y1 - y0) * (x1 - x0), 1)
        measurable = measurable_full[y0:y1, x0:x1]
        coverage = float(measurable.sum()) / cell_size
        coverage_grid[r][c] = coverage

        # Zero measurable pixels is ALWAYS unmeasurable, independent of
        # min_valid_coverage - averaging an empty selection is NaN, not a
        # real 0, and int(NaN) crashes. A caller passing min_valid_coverage
        # <= 0.0 (e.g. "don't skip anything") must not treat "nothing to
        # average" as an exception to that.
        if coverage < min_valid_coverage or measurable.sum() == 0:
            matrix[r][c] = None
            reasons[f"{r}_{c}"] = f"insufficient_valid_coverage:{coverage:.3f}"
            continue

        mean_shading = float(shading_pred[y0:y1, x0:x1][measurable].mean())
        matrix[r][c] = int(round(float(relative_irradiance(mean_shading)) * 100))

    return {
        "matrix": matrix,
        "reasons": reasons,
        "coverage": coverage_grid,
        "grid_rows": grid_rows,
        "grid_cols": grid_cols,
    }


def aggregate_degradation_matrix(
    degradation_pred: np.ndarray,
    class_pred: np.ndarray,
    valid_mask: np.ndarray,
    grid_rows: int,
    grid_cols: int,
    min_valid_coverage: float = 0.3,
) -> dict:
    """Per grid cell: mean predicted degradation severity over pixels that are
    valid AND NOT obstruction, rounded to an integer 0-100 (100 = fully
    degraded by the model's own estimate). Not reflection-excluded like
    aggregate_matrix - degradation is independent of instantaneous
    unshaded/shadow/reflection state (see src.model.unet's module
    docstring), so a reflection pixel's degradation estimate is just as
    meaningful as an unshaded one's. OBSTRUCTION is still excluded: an
    occluded pixel's true material state is unknowable, mirroring the
    same masking applied at training time (src.labels.synthetic
    composite_random_with_degradation). Below a valid-coverage threshold ->
    null + reason, same convention as aggregate_matrix.
    """
    h, w = degradation_pred.shape
    cells = cell_bounds(h, w, grid_rows, grid_cols)

    matrix = [[None] * grid_cols for _ in range(grid_rows)]
    coverage_grid = [[0.0] * grid_cols for _ in range(grid_rows)]
    reasons = {}

    measurable_full = degradation_measurable_mask(class_pred, valid_mask)

    for cell in cells:
        r, c = cell["row"], cell["col"]
        y0, y1, x0, x1 = cell["y0"], cell["y1"], cell["x0"], cell["x1"]
        cell_size = max((y1 - y0) * (x1 - x0), 1)
        measurable = measurable_full[y0:y1, x0:x1]
        coverage = float(measurable.sum()) / cell_size
        coverage_grid[r][c] = coverage

        if coverage < min_valid_coverage or measurable.sum() == 0:
            matrix[r][c] = None
            reasons[f"{r}_{c}"] = f"insufficient_valid_coverage:{coverage:.3f}"
            continue

        mean_degradation = float(degradation_pred[y0:y1, x0:x1][measurable].mean())
        matrix[r][c] = int(round(float(np.clip(mean_degradation, 0.0, 1.0)) * 100))

    return {
        "matrix": matrix,
        "reasons": reasons,
        "coverage": coverage_grid,
        "grid_rows": grid_rows,
        "grid_cols": grid_cols,
    }


def shading_measurable_mask(class_pred: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Pixels a shading value can be reported for: valid AND NOT
    reflection/obstruction. Single source of truth shared by every
    shading-side output (matrix, map, .npy) so they cannot silently drift
    apart from one another."""
    return valid_mask & (class_pred != REFLECTION) & (class_pred != OBSTRUCTION)


def degradation_measurable_mask(class_pred: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Pixels a degradation value can be reported for: valid AND NOT
    obstruction (reflection NOT excluded - degradation is independent of
    instantaneous lit state). Single source of truth shared by every
    degradation-side output."""
    return valid_mask & (class_pred != OBSTRUCTION)


def relative_irradiance(shading_pred: np.ndarray) -> np.ndarray:
    """Converts the model's raw shading prediction (0=unshaded, 1=fully
    shaded) to the PV-literature relative-irradiance convention G/G_ref
    (1=unshaded/full reference irradiance, 0=fully blocked) used by every
    shading-side output - matrix, map, and QA heatmap all read this same
    function so they cannot disagree with each other."""
    return 1.0 - np.clip(shading_pred, 0.0, 1.0)


def per_pixel_matrix(shading_pred: np.ndarray, class_pred: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Per-pixel RELATIVE IRRADIANCE, uint8 (H, W): 0-100 (100 = unshaded),
    MASKED (255) wherever the pixel is outside valid_mask or classified
    reflection/obstruction - same masking rule as aggregate_matrix, no
    grid/coverage threshold since every pixel is its own "cell"."""
    measurable = shading_measurable_mask(class_pred, valid_mask)
    out = np.round(relative_irradiance(shading_pred) * 100).astype(np.uint8)
    return np.where(measurable, out, MASKED).astype(np.uint8)


def per_pixel_matrix_exact(shading_pred: np.ndarray, class_pred: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Same quantity and masking as per_pixel_matrix, at full float32
    precision (0.0-1.0, NOT rounded to an 0-100 integer) with NaN wherever
    per_pixel_matrix would report MASKED - the exact-value companion to the
    uint8 PNG, meant for numeric consumers (O03 correlation) that need more
    precision than 101 integer buckets and an unambiguous "no value" marker
    (NaN, unlike a raw 0-255 raster, can never collide with a legitimate
    measured value)."""
    measurable = shading_measurable_mask(class_pred, valid_mask)
    out = relative_irradiance(shading_pred).astype(np.float32)
    return np.where(measurable, out, np.float32(np.nan)).astype(np.float32)


def shading_map_raw(shading_pred: np.ndarray, class_pred: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Raw, UNMASKED uint8 (H, W) relative-irradiance raster (0-255, no
    rounding to the matrix's 101-value scale) - the same underlying
    relative_irradiance() quantity and polarity as per_pixel_matrix, so the
    two visually agree, but shown everywhere (including reflection/
    obstruction pixels) rather than curated/masked. NOT reliable at masked
    locations - use per_pixel_matrix or per_pixel_matrix_exact for anything
    that must respect masking."""
    return np.clip(relative_irradiance(shading_pred) * 255.0, 0, 255).astype(np.uint8)


def per_pixel_degradation_matrix(degradation_pred: np.ndarray, class_pred: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Per-pixel degradation severity, uint8 (H, W): 0-100 (100 = fully
    degraded), MASKED (255) wherever obstruction - same masking rule as
    aggregate_degradation_matrix (reflection NOT excluded), no grid/coverage
    threshold since every pixel is its own "cell"."""
    measurable = degradation_measurable_mask(class_pred, valid_mask)
    out = np.round(np.clip(degradation_pred, 0.0, 1.0) * 100).astype(np.uint8)
    return np.where(measurable, out, MASKED).astype(np.uint8)


def per_pixel_degradation_matrix_exact(degradation_pred: np.ndarray, class_pred: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Same quantity and masking as per_pixel_degradation_matrix, at full
    float32 precision (0.0-1.0) with NaN wherever masked - see
    per_pixel_matrix_exact for the rationale."""
    measurable = degradation_measurable_mask(class_pred, valid_mask)
    out = np.clip(degradation_pred, 0.0, 1.0).astype(np.float32)
    return np.where(measurable, out, np.float32(np.nan)).astype(np.float32)


def degradation_map_raw(degradation_pred: np.ndarray) -> np.ndarray:
    """Raw, UNMASKED uint8 (H, W) degradation-severity raster (0-255) - same
    polarity as per_pixel_degradation_matrix (higher = more degraded), shown
    everywhere including obstruction pixels. NOT reliable at masked
    locations - use per_pixel_degradation_matrix(_exact) for anything that
    must respect masking."""
    return np.clip(np.clip(degradation_pred, 0.0, 1.0) * 255.0, 0, 255).astype(np.uint8)
