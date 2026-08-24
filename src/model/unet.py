"""Stage 6 - model architecture (section 8).

Standard U-Net, 4-level encoder-decoder, three heads off a shared decoder trunk:
- regression head  -> per-pixel shading in [0, 1] (sigmoid).
- classification head -> per-pixel {unshaded, shadow, reflection, obstruction} logits.
- degradation head -> per-pixel degradation RAW LOGITS (no sigmoid here - same
  reason as the classification head: F.binary_cross_entropy is unsafe under
  torch.cuda.amp.autocast (unbounded log() near 0/1 in fp16); the fused
  binary_cross_entropy_with_logits used in src.model.train.compute_loss is
  autocast-safe and expects raw logits, not a pre-squashed probability.
  Callers that need an actual [0,1] severity (src.model.infer.infer_module)
  apply torch.sigmoid() explicitly on the way out.

The degradation head is intentionally NOT a 5th mutually-exclusive class: it
answers an orthogonal question (is this material persistently degraded,
independent of the instant's lighting) from the classification head (is this
pixel unshaded/shadow/reflection/obstruction right now) - a degraded strip is
shaded some of the time and unshaded some of the time, exactly like a healthy strip, so a
single mutually-exclusive label per pixel would have made it impossible to
represent "degraded AND shaded" at once, which is exactly what the research
question (how shading behaves differently on degraded vs healthy material)
needs to see.

Input is 4 channels: linearized, contrast-normalized RGB + valid_mask (built
by src.data.dataset.build_input_array) - never raw pixels, never absolute
chroma (sections 1.3a and 8).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pool_conv = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_ch, out_ch))

    def forward(self, x):
        return self.pool_conv(x)


class Up(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_ch // 2 + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        diff_y = skip.size(2) - x.size(2)
        diff_x = skip.size(3) - x.size(3)
        x = F.pad(x, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_channels: int = 4, base_channels: int = 32, depth: int = 4, num_classes: int = 4):
        super().__init__()
        self.depth = depth
        chs = [base_channels * (2 ** i) for i in range(depth + 1)]  # e.g. [32,64,128,256,512]

        self.inc = DoubleConv(in_channels, chs[0])
        self.downs = nn.ModuleList([Down(chs[i], chs[i + 1]) for i in range(depth)])
        self.ups = nn.ModuleList(
            [Up(chs[i + 1], chs[i], chs[i]) for i in reversed(range(depth))]
        )

        self.regression_head = nn.Conv2d(chs[0], 1, kernel_size=1)
        self.classification_head = nn.Conv2d(chs[0], num_classes, kernel_size=1)
        self.degradation_head = nn.Conv2d(chs[0], 1, kernel_size=1)

    def forward(self, x):
        skips = [self.inc(x)]
        for down in self.downs:
            skips.append(down(skips[-1]))

        y = skips[-1]
        for i, up in enumerate(self.ups):
            skip = skips[self.depth - 1 - i]
            y = up(y, skip)

        shading = torch.sigmoid(self.regression_head(y)).squeeze(1)  # (N, H, W) in [0,1]
        class_logits = self.classification_head(y)                   # (N, num_classes, H, W)
        degradation_logits = self.degradation_head(y).squeeze(1)     # (N, H, W) raw logits, NOT sigmoided
        return shading, class_logits, degradation_logits
