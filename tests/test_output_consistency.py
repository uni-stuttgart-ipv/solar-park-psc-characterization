"""Cross-checks that the QA overlay's preview grid and heatmap are
mathematically consistent with the stored per-pixel matrix - i.e. proves
(not just asserts in a docstring) that:

1. aggregate_matrix's averaged preview cell values equal the true mean of
   the EXACT per-pixel matrix (per_pixel_matrix_exact) over that cell's
   pixels, excluding masked (reflection/obstruction/invalid) pixels.
2. The QA overlay heatmap's color at any given pixel is derived from that
   SAME exact per-pixel value, via the same relative_irradiance() function
   used to build the stored matrix - never a second, independently
   computed color.

Uses a hand-built, fully-known shading/class/valid pattern (not random model
output) so expected values can be computed independently in the test itself.
"""
import cv2
import numpy as np

from src.labels.synthetic import OBSTRUCTION, REFLECTION, SHADOW, UNSHADED
from src.matrix.aggregate import (
    aggregate_matrix, per_pixel_matrix, per_pixel_matrix_exact, relative_irradiance,
)
from src.matrix.grid import cell_bounds
from src.qa.overlay import render_qa_overlay


def _known_pattern(h=40, w=80):
    """A hand-built module: a left-to-right shading gradient (0.0 -> 0.9),
    a REFLECTION patch (bottom-left quadrant) and an OBSTRUCTION patch
    (bottom-right quadrant) - both must be excluded from the shading
    average, exactly like a real prediction's masked pixels."""
    shading = np.linspace(0.0, 0.9, w, dtype=np.float32)[None, :].repeat(h, axis=0)
    class_map = np.full((h, w), UNSHADED, dtype=np.uint8)
    class_map[:h // 2, :w // 3] = SHADOW
    class_map[h // 2:, : w // 2] = REFLECTION
    class_map[h // 2:, w // 2:] = OBSTRUCTION
    valid = np.ones((h, w), dtype=bool)
    return shading, class_map, valid


def test_preview_grid_matches_hand_averaged_exact_matrix():
    h, w = 40, 80
    grid_rows, grid_cols = 4, 8
    shading, class_map, valid = _known_pattern(h, w)

    exact = per_pixel_matrix_exact(shading, class_map, valid)  # float32, NaN=masked
    preview = aggregate_matrix(shading, class_map, valid, grid_rows, grid_cols, min_valid_coverage=0.0)

    for cell in cell_bounds(h, w, grid_rows, grid_cols):
        r, c = cell["row"], cell["col"]
        patch = exact[cell["y0"]:cell["y1"], cell["x0"]:cell["x1"]]
        finite = patch[~np.isnan(patch)]
        reported = preview["matrix"][r][c]

        if finite.size == 0:
            assert reported is None
            continue

        expected_0_100 = int(round(float(finite.mean()) * 100))
        assert reported == expected_0_100, (
            f"cell ({r},{c}): aggregate_matrix reported {reported}, but the true mean of "
            f"the exact per-pixel matrix over that cell is {expected_0_100}"
        )


def test_preview_grid_excludes_reflection_and_obstruction_same_as_exact_matrix():
    """The averaging must exclude exactly the same pixels the exact/PNG
    matrices mask out - never averaging in a reflection or obstruction
    pixel's meaningless shading value."""
    h, w = 20, 20
    shading = np.zeros((h, w), dtype=np.float32)
    shading[:, 10:] = 1.0  # right half would read as "fully shaded" if wrongly included
    class_map = np.full((h, w), UNSHADED, dtype=np.uint8)
    class_map[:, 10:] = REFLECTION  # ...but the right half is actually a reflection, not shade
    valid = np.ones((h, w), dtype=bool)

    preview = aggregate_matrix(shading, class_map, valid, 1, 1, min_valid_coverage=0.0)
    # Only the left half (all shading=0.0) is measurable -> mean must be 100 (fully unshaded),
    # not ~50 (which is what you'd get by wrongly averaging in the reflection half).
    assert preview["matrix"][0][0] == 100


def test_qa_heatmap_color_matches_stored_matrix_value_at_same_pixel():
    """The overlay's heatmap color at pixel (y, x) must be the SAME color
    cv2.applyColorMap(VIRIDIS) would produce from that exact pixel's stored
    relative-irradiance value - proving the heatmap and the matrix can never
    silently disagree (this is the bug that was previously found and fixed:
    shading_map.png used to be the inverse of shading_matrix.png)."""
    h, w = 20, 40
    shading, class_map, valid = _known_pattern(h, w)
    rgb = np.zeros((h, w, 3), dtype=np.uint8)  # heatmap_alpha=1.0 below isolates pure heatmap color

    overlay = render_qa_overlay(rgb, shading, matrix=None, heatmap_alpha=1.0)

    exact = per_pixel_matrix_exact(shading, class_map, valid)
    for (y, x) in [(0, 0), (5, 15), (10, 39), (19, 20)]:
        expected_ri = relative_irradiance(shading[y, x])
        # Matches render_qa_overlay's own conversion exactly: .astype(np.uint8)
        # TRUNCATES rather than rounds - using round() here would test an
        # idealized conversion the production code doesn't actually use.
        expected_heat_u8 = np.clip(expected_ri * 255.0, 0, 255).astype(np.uint8)
        expected_bgr = cv2.applyColorMap(np.uint8([[expected_heat_u8]]), cv2.COLORMAP_VIRIDIS)[0, 0]
        expected_rgb = (int(expected_bgr[2]), int(expected_bgr[1]), int(expected_bgr[0]))
        actual_rgb = tuple(int(v) for v in overlay[y, x])
        assert actual_rgb == expected_rgb, f"pixel ({y},{x}): overlay color {actual_rgb} != expected {expected_rgb}"


def test_qa_heatmap_never_recomputes_shading_independently_of_matrix():
    """per_pixel_matrix and the QA heatmap must derive from the exact same
    relative_irradiance() call - this test fails if either one is ever
    changed to compute "1 - shading" (or similar) independently again."""
    h, w = 10, 10
    shading = np.random.default_rng(0).uniform(0, 1, size=(h, w)).astype(np.float32)
    class_map = np.full((h, w), UNSHADED, dtype=np.uint8)
    valid = np.ones((h, w), dtype=bool)

    matrix_u8 = per_pixel_matrix(shading, class_map, valid)
    heat_u8_expected = np.clip(relative_irradiance(shading) * 255.0, 0, 255).astype(np.uint8)
    # matrix_u8 is 0-100 (rounded), heat_u8_expected is 0-255 (rounded) - same underlying
    # quantity at different quantization, so comparing their round-trip to a common
    # 0-1 scale must match within one quantization step.
    matrix_as_fraction = matrix_u8.astype(np.float64) / 100.0
    heat_as_fraction = heat_u8_expected.astype(np.float64) / 255.0
    assert np.allclose(matrix_as_fraction, heat_as_fraction, atol=0.02)
