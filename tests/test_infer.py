"""Tests for src.model.infer - Stage 8 checkpoint load + single-module inference."""
import numpy as np
import torch

from src.model.infer import infer_module, load_checkpoint
from src.model.unet import UNet

MODEL_CFG = {"in_channels": 4, "base_channels": 4, "depth": 2, "num_classes": 4}


def test_infer_module_output_shapes():
    model = UNet(**MODEL_CFG)
    model.eval()
    rgb = np.full((48, 64, 3), 150, dtype=np.uint8)
    valid = np.ones((48, 64), dtype=bool)
    result = infer_module(model, rgb, valid, device="cpu")
    assert result["shading_map"].shape == (48, 64)
    assert result["class_map"].shape == (48, 64)
    assert result["shading_map"].min() >= 0.0
    assert result["shading_map"].max() <= 1.0
    assert set(np.unique(result["class_map"])).issubset({0, 1, 2, 3})
    assert result["degradation_map"].shape == (48, 64)
    assert result["degradation_map"].min() >= 0.0
    assert result["degradation_map"].max() <= 1.0


def test_load_checkpoint_roundtrip(tmp_path):
    model = UNet(**MODEL_CFG)
    ckpt_path = tmp_path / "model.pt"
    torch.save(model.state_dict(), ckpt_path)

    loaded = load_checkpoint(ckpt_path, MODEL_CFG, device="cpu")
    rgb = np.full((32, 32, 3), 100, dtype=np.uint8)
    valid = np.ones((32, 32), dtype=bool)
    result = infer_module(loaded, rgb, valid, device="cpu")
    assert result["shading_map"].shape == (32, 32)
