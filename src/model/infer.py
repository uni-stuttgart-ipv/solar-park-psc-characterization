"""Stage 8 - inference (section 9). Runs the trained checkpoint over all
`accepted` and `review` canonical modules.
"""
from __future__ import annotations

import numpy as np
import torch

from ..data.dataset import build_input_array
from .unet import UNet


def load_checkpoint(checkpoint_path, model_cfg: dict, device: str = "cpu") -> UNet:
    model = UNet(
        in_channels=model_cfg["in_channels"],
        base_channels=model_cfg["base_channels"],
        depth=model_cfg["depth"],
        num_classes=model_cfg["num_classes"],
    )
    state = torch.load(str(checkpoint_path), map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def infer_module(model: UNet, rgb_u8: np.ndarray, valid_mask: np.ndarray, device: str = "cpu") -> dict:
    """Run one canonical module through the model.

    Returns dict(shading_map [H,W] float32 in [0,1], class_map [H,W] uint8
    argmax over {unshaded,shadow,reflection,obstruction}, degradation_map
    [H,W] float32 in [0,1] - an independent per-pixel severity, not a 5th class).
    """
    x = build_input_array(rgb_u8, valid_mask)
    x_t = torch.from_numpy(x).unsqueeze(0).to(device)
    shading, class_logits, degradation_logits = model(x_t)
    shading_map = shading.squeeze(0).cpu().numpy().astype(np.float32)
    class_map = torch.argmax(class_logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
    # The model outputs raw logits here (autocast-safety, see src.model.unet) -
    # sigmoid explicitly to get the actual [0,1] severity callers expect.
    degradation_map = torch.sigmoid(degradation_logits).squeeze(0).cpu().numpy().astype(np.float32)
    return {"shading_map": shading_map, "class_map": class_map, "degradation_map": degradation_map}
