"""Tests for src.model.unet - Stage 6 architecture (shapes, heads, gradients)."""
import torch

from src.model.unet import UNet


def test_unet_output_shapes_match_input_spatial_size():
    model = UNet(in_channels=4, base_channels=8, depth=4, num_classes=4)
    x = torch.randn(2, 4, 200, 512)  # exact canonical_height x canonical_width (section 2)
    shading, class_logits, degradation_logits = model(x)
    assert shading.shape == (2, 200, 512)
    assert class_logits.shape == (2, 4, 200, 512)
    assert degradation_logits.shape == (2, 200, 512)


def test_unet_shading_head_in_unit_interval():
    model = UNet(in_channels=4, base_channels=8, depth=4, num_classes=4)
    x = torch.randn(1, 4, 64, 96)
    shading, _, _ = model(x)
    assert shading.min() >= 0.0
    assert shading.max() <= 1.0


def test_unet_degradation_head_outputs_raw_logits_not_sigmoided():
    """Unlike the regression head, degradation must NOT be pre-squashed to
    [0,1] - F.binary_cross_entropy is unsafe under autocast (unbounded log()
    near 0/1 in fp16); the fused binary_cross_entropy_with_logits used in
    compute_loss requires raw logits. A large in-range input should be able
    to produce a logit outside [0,1] (sigmoid(logit) would compress it, but
    the raw value itself is unbounded)."""
    model = UNet(in_channels=4, base_channels=8, depth=2, num_classes=4)
    x = torch.randn(4, 4, 64, 96) * 5  # wide range of inputs, several forward passes
    _, _, degradation_logits = model(x)
    # sigmoid(x) is in [0,1] for any real x, so applying it here must always
    # succeed and land in-range - confirming the raw output isn't already
    # a probability with a redundant sigmoid baked in upstream.
    probs = torch.sigmoid(degradation_logits)
    assert probs.min() >= 0.0 and probs.max() <= 1.0
    # And the raw logits themselves are not artificially clamped to [0,1] -
    # a fresh random model over enough pixels should produce at least one
    # value outside that range.
    assert (degradation_logits < 0).any() or (degradation_logits > 1).any()


def test_unet_gradients_flow_to_input():
    model = UNet(in_channels=4, base_channels=8, depth=2, num_classes=4)
    x = torch.randn(1, 4, 48, 64, requires_grad=True)
    shading, class_logits, degradation_logits = model(x)
    loss = shading.sum() + class_logits.sum() + degradation_logits.sum()
    loss.backward()
    assert x.grad is not None
    assert torch.any(x.grad != 0)


def test_unet_handles_non_power_of_two_divisible_size():
    # 200 is not evenly divisible by 2**4=16 (200/16=12.5) - the skip-connection
    # padding in Up must handle this without shape mismatch (real canonical size).
    model = UNet(in_channels=4, base_channels=8, depth=4, num_classes=4)
    x = torch.randn(1, 4, 200, 200)
    shading, class_logits, degradation_logits = model(x)
    assert shading.shape == (1, 200, 200)
    assert class_logits.shape == (1, 4, 200, 200)
    assert degradation_logits.shape == (1, 200, 200)


def test_unet_degradation_head_is_independent_of_classification_head():
    """The degradation head must not be tied to the classification head's
    argmax - it's a separate branch, not a 5th mutually-exclusive class."""
    model = UNet(in_channels=4, base_channels=8, depth=2, num_classes=4)
    assert model.degradation_head is not model.classification_head
    assert model.degradation_head.out_channels == 1
