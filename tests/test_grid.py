"""Tests for src.matrix.grid - Stage 9 uniform geometric partition."""
from src.matrix.grid import cell_bounds


def test_cell_bounds_count_and_coverage():
    cells = cell_bounds(200, 512, grid_rows=8, grid_cols=6)
    assert len(cells) == 48

    # Every pixel is covered by exactly one cell (partition, no gaps/overlaps).
    covered = [[False] * 512 for _ in range(200)]
    for cell in cells:
        for y in range(cell["y0"], cell["y1"]):
            for x in range(cell["x0"], cell["x1"]):
                assert not covered[y][x], "cells overlap"
                covered[y][x] = True
    assert all(all(row) for row in covered)


def test_cell_bounds_rows_cols_indices():
    cells = cell_bounds(100, 100, grid_rows=2, grid_cols=2)
    rc_pairs = {(c["row"], c["col"]) for c in cells}
    assert rc_pairs == {(0, 0), (0, 1), (1, 0), (1, 1)}
