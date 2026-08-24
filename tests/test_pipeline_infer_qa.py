"""Tests for src.pipeline.run_infer_aggregate_qa - Stage 8-9 wiring,
specifically that the degradation branch's output actually gets saved and
visualized (it previously wasn't - infer_module predicted it but nothing
consumed it)."""
import json

import numpy as np
import torch

from src.io_utils import save_mask, save_png_rgb, write_json
from src.model.unet import UNet
from src.pipeline import _as_fraction_grid, run_infer_aggregate_qa

MODEL_CFG = {"in_channels": 4, "base_channels": 4, "depth": 2, "num_classes": 4}
MODULE_TYPE_CFG = {"grid_rows": 4, "grid_cols": 2}  # unused by run_infer_aggregate_qa; kept for signature compat


def _make_canonical_module(root, key, h=32, w=48):
    mod_dir = root / "accepted" / key
    mod_dir.mkdir(parents=True)
    rgb = np.full((h, w, 3), 140, dtype=np.uint8)
    valid = np.ones((h, w), dtype=bool)
    save_png_rgb(rgb, mod_dir / "rgb.png")
    save_mask(valid, mod_dir / "valid_mask.png")
    write_json(
        {
            "key": key, "qc_status": "accepted", "source_timestamp": "2026-06-01T00:00:00Z",
            "campaign_id": "2026-06", "panel_id": "M_r0_c0", "stem": "test_frame",
        },
        mod_dir / "record.json",
    )


def test_run_infer_aggregate_qa_saves_degradation_outputs(tmp_path):
    canonical_root = tmp_path / "canonical"
    key = "2026-06__test_frame__M_r0_c0"
    h, w = 32, 48
    _make_canonical_module(canonical_root, key, h=h, w=w)

    ckpt_path = tmp_path / "model.pt"
    torch.save(UNet(**MODEL_CFG).state_dict(), ckpt_path)

    out_root = tmp_path / "out"
    manifest = run_infer_aggregate_qa(canonical_root, ckpt_path, MODEL_CFG, MODULE_TYPE_CFG, out_root, device="cpu")

    assert manifest["n_processed"] == 1

    module_dir_out = out_root / "results" / "test_frame" / "M_r0_c0"
    record = json.loads((module_dir_out / "record.json").read_text())
    assert record["shading_matrix_encoding"]
    assert record["degradation_matrix_encoding"]
    assert record["map_encoding"]

    # display-only preview grid (for QA legibility) - separate from the stored per-pixel matrix.
    # Expressed as 0.0-1.0 fractions (not the internal 0-100 aggregate_matrix scale).
    assert len(record["preview_matrix"]) == 8
    assert all(len(row) == 20 for row in record["preview_matrix"])
    assert len(record["preview_degradation_matrix"]) == 8
    assert "preview_note" in record

    # Model here is randomly-initialized (untrained), so it can legitimately
    # classify the whole tiny test canvas as reflection/obstruction, leaving zero
    # measurable cells - only assert the range holds for whichever values exist.
    all_preview_values = [v for row in record["preview_matrix"] for v in row if v is not None]
    assert all(0.0 <= v <= 1.0 for v in all_preview_values)

    import numpy as np
    from PIL import Image

    matrix_png = module_dir_out / "shading_matrix.png"
    deg_matrix_png = module_dir_out / "degradation_matrix.png"
    assert matrix_png.exists()
    assert deg_matrix_png.exists()

    matrix_arr = np.array(Image.open(matrix_png))
    assert matrix_arr.shape == (h, w)  # per-pixel, not aggregated into a grid
    assert matrix_arr.dtype == np.uint8

    assert (module_dir_out / "shading_map.png").exists()
    assert (module_dir_out / "degradation_map.png").exists()

    # exact float32/NaN companions for O03 numeric consumption
    matrix_npy = np.load(module_dir_out / "shading_matrix.npy")
    assert matrix_npy.shape == (h, w)
    assert matrix_npy.dtype == np.float32
    deg_matrix_npy = np.load(module_dir_out / "degradation_matrix.npy")
    assert deg_matrix_npy.shape == (h, w)

    qa_png = module_dir_out / "qa_overlay.png"
    assert qa_png.exists()
    qa_arr = np.array(Image.open(qa_png))
    from src.qa.overlay import _LEGEND_ROW_DEGRADATION_H, _LEGEND_STRIP_H
    # heatmap+grid, numbers printed directly on it, + legend footer (degradation
    # row included since this pipeline always passes a degradation preview grid)
    assert qa_arr.shape == (h + _LEGEND_STRIP_H + _LEGEND_ROW_DEGRADATION_H, w, 3)


def test_as_fraction_grid_converts_0_100_scale_to_0_1():
    grid = [[100, 50, None], [0, 97, None]]
    assert _as_fraction_grid(grid) == [[1.0, 0.5, None], [0.0, 0.97, None]]
