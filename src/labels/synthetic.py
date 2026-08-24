"""Stage 4a - synthetic compositing, the primary supervision source (section 6a).

Takes clean, accepted, unshaded canonical modules and pastes procedural
shadow/glare shapes onto them. Attenuation is applied in LINEAR light space
(never on gamma-encoded pixels - same section 5.2 rule Stage 3 enforces) and the
result is re-encoded, so the composited training image has the same pixel
statistics as a real capture.

Physically:
- Shadows darken AND blue-shift (still lit by diffuse blue-rich skylight).
- Glare brightens AND desaturates toward the sky color (specular reflection).
This chromatic difference is what the classification head learns to tell
shadow from glare (sections 1.3c and 8) - it is deliberately encoded here, not
left for the network to discover from darkening alone.
"""
from __future__ import annotations

import numpy as np

from ..photometry.reference import encode, linearize

# Renamed from the original LIT/GLARE/INVALID (values unchanged - this is a
# vocabulary change only, no retraining implication): "Unshaded" avoids
# implying brightness (PSC modules are intrinsically dark even when fully
# unshaded); "Reflection" is the physically accurate term for specular
# sky/cloud glint (not viewer-facing "glare"); "Obstruction" names exactly
# what the class covers - real occluder material inside the valid module
# area, never the outside-module background (that is excluded via
# valid_mask, not this label).
UNSHADED, SHADOW, REFLECTION, OBSTRUCTION = 0, 1, 2, 3

_SKY_COLOR_CLEAR = np.array([0.55, 0.70, 1.00])     # blue clear-sky reflection
_SKY_COLOR_OVERCAST = np.array([0.85, 0.85, 0.88])  # neutral/white overcast-sky reflection (cloud glare)

# On-panel occlusion materials ("invalid" = sensor reading is not a
# meaningful irradiance measurement). Unlike shadow/glare, these REPLACE the
# module's own reflectance with a representative material color rather than
# attenuating/brightening it - an occluded pixel's brightness has nothing to
# do with the cell underneath.
_BIRD_DROPPING_COLOR = np.array([0.55, 0.52, 0.42])  # pale brownish-white, matte
_SNOW_COLOR = np.array([0.92, 0.94, 0.97])           # near-white, faint blue tint


def _random_polygon_mask(h: int, w: int, rng: np.random.Generator, blur_frac: float = 0.06) -> np.ndarray:
    import cv2

    n = rng.integers(4, 8)
    cx, cy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h
    r = rng.uniform(0.15, 0.45) * min(h, w)
    angles = np.sort(rng.uniform(0, 2 * np.pi, n))
    radii = r * rng.uniform(0.6, 1.1, n)
    pts = np.stack([cx + radii * np.cos(angles), cy + radii * np.sin(angles)], axis=1).astype(np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    sigma = max(1.0, blur_frac * min(h, w))
    mask = cv2.GaussianBlur(mask, (0, 0), sigma)
    return mask.astype(np.float64) / 255.0


def _random_bar_mask(h: int, w: int, rng: np.random.Generator, blur_frac: float = 0.05) -> np.ndarray:
    """Rail-like bar: a thin rotated rectangle with a soft penumbra gradient."""
    import cv2

    cx, cy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h
    length = rng.uniform(0.8, 1.4) * max(h, w)
    thickness = rng.uniform(0.06, 0.18) * min(h, w)
    angle = rng.uniform(0, 180)
    rect = ((cx, cy), (length, thickness), angle)
    box = np.array(cv2.boxPoints(rect), dtype=np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, box, 255)
    sigma = max(1.0, blur_frac * min(h, w))
    mask = cv2.GaussianBlur(mask, (0, 0), sigma)
    return mask.astype(np.float64) / 255.0


def _random_cloud_blob_mask(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Cloud-shaped blob via thresholded, blurred random noise (organic edges)."""
    import cv2

    noise = rng.random((h, w)).astype(np.float32)
    sigma = min(h, w) * rng.uniform(0.08, 0.16)
    blurred = cv2.GaussianBlur(noise, (0, 0), sigma)
    blurred = (blurred - blurred.min()) / (blurred.max() - blurred.min() + 1e-8)
    thresh = rng.uniform(0.55, 0.75)
    mask = np.clip((blurred - thresh) / (1 - thresh), 0, 1)
    # extra soft blur on the resulting alpha so edges stay smooth after threshold
    mask = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma * 0.5)
    return np.clip(mask, 0.0, 1.0).astype(np.float64)


def _random_dust_mask(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Broad, soft, low-directionality film - unlike a cast shadow (a
    directional light-blocking geometry), dust settles diffusely and is
    often gravity-biased toward the lower portion of the module."""
    import cv2

    noise = rng.random((h, w)).astype(np.float32)
    sigma = min(h, w) * rng.uniform(0.25, 0.45)  # broader/softer than a cloud shadow
    blurred = cv2.GaussianBlur(noise, (0, 0), sigma)
    blurred = (blurred - blurred.min()) / (blurred.max() - blurred.min() + 1e-8)
    row_bias = np.linspace(0.3, 1.0, h, dtype=np.float32).reshape(-1, 1)
    blurred = np.clip(blurred * row_bias, 0.0, 1.0)
    thresh = rng.uniform(0.35, 0.55)  # broader coverage than a typical cast shadow
    mask = np.clip((blurred - thresh) / (1 - thresh), 0, 1)
    return mask.astype(np.float64)


def _small_glare_glint_mask(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """A small, soft specular highlight - real hand-annotated glare (see
    sections 6c and 11, data/annotated/coco_annotations.json) is a tiny glint covering
    0.2-1.8% of the module (~15-45px across at 200x512), not a broad polygon
    patch. Reusing shadow's shape generator (r up to 0.45*min(h,w), i.e.
    ~90-198px across) trained the model on features 10-50x bigger than any
    real glare it needs to find, which is the confirmed root cause of
    glare_iou landing near 0 against the hand-annotated set."""
    import cv2

    cx, cy = rng.uniform(0.1, 0.9) * w, rng.uniform(0.1, 0.9) * h
    r = rng.uniform(0.035, 0.11) * min(h, w)  # ~7-22px radius at 200x512 - matches real glint sizes
    mask = np.zeros((h, w), dtype=np.float32)
    yy, xx = np.ogrid[:h, :w]
    mask[((xx - cx) ** 2 + (yy - cy) ** 2) <= r ** 2] = 1.0
    mask = cv2.GaussianBlur(mask, (0, 0), max(1.0, r * 0.35))
    return np.clip(mask, 0.0, 1.0).astype(np.float64)


def _global_haze_mask(h: int, w: int, rng: np.random.Generator, valid_mask: np.ndarray) -> np.ndarray:
    """Frame-wide diffuse overexposure/haze - a real, physically distinct
    phenomenon from a localized specular glint, confirmed in the
    hand-annotated set: 2 of 18 real glare annotations cover ~97-98% of the
    frame with no local brightness contrast at all (a uniformly hazy/overcast
    capture), which the previous localized-only shape generator could never
    represent. Covers nearly the whole valid area at high, only gently
    varying alpha - not a compact footprint like the other shape generators."""
    import cv2

    noise = rng.random((h, w)).astype(np.float32)
    sigma = min(h, w) * rng.uniform(0.6, 1.0)  # very low-frequency: a gentle large-scale gradient, not texture
    blurred = cv2.GaussianBlur(noise, (0, 0), sigma)
    blurred = (blurred - blurred.min()) / (blurred.max() - blurred.min() + 1e-8)
    mask = rng.uniform(0.7, 0.95) + blurred * rng.uniform(0.05, 0.2)
    return np.where(valid_mask, np.clip(mask, 0.0, 1.0), 0.0).astype(np.float64)


# Real hand-annotated glare (sections 6c and 11) is 16/18 a small localized glint,
# 2/18 frame-wide haze - this ratio drives composite_glare's shape choice.
_GLOBAL_HAZE_PROB = 2 / 18


def _random_shape_mask(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    kind = rng.choice(["polygon", "bar", "cloud", "dust"])
    if kind == "polygon":
        return _random_polygon_mask(h, w, rng)
    if kind == "bar":
        return _random_bar_mask(h, w, rng)
    if kind == "cloud":
        return _random_cloud_blob_mask(h, w, rng)
    return _random_dust_mask(h, w, rng)


def _random_bird_dropping_mask(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Small, sharp-edged opaque blob(s) - a discrete occlusion, not a diffuse
    lighting effect."""
    import cv2

    mask = np.zeros((h, w), dtype=np.float32)
    yy, xx = np.ogrid[:h, :w]
    for _ in range(int(rng.integers(1, 4))):
        cx, cy = rng.uniform(0.1, 0.9) * w, rng.uniform(0.1, 0.9) * h
        r = rng.uniform(0.015, 0.045) * min(h, w)
        mask[((xx - cx) ** 2 + (yy - cy) ** 2) <= r ** 2] = 1.0
    mask = cv2.GaussianBlur(mask, (0, 0), 0.6)  # slight softening, stays near-opaque
    return np.clip(mask, 0.0, 1.0).astype(np.float64)


def _random_snow_patch_mask(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Broad, bright, patchy covering - reuses the organic cloud-blob shape
    but biased toward larger, more solid coverage than a passing cloud shadow."""
    base = _random_cloud_blob_mask(h, w, rng)
    opacity = rng.uniform(0.6, 1.0)
    return np.clip(base * opacity, 0.0, 1.0)


def composite_shadow(rgb_u8: np.ndarray, valid_mask: np.ndarray, rng: np.random.Generator, max_strength=None):
    """Paste a procedural shadow onto a clean module. Returns
    (composited_rgb_u8, shading_target [0,1] float HxW, class_map uint8 HxW).
    """
    h, w = rgb_u8.shape[:2]
    linear = linearize(rgb_u8)

    alpha = _random_shape_mask(h, w, rng)  # 0..1, shape footprint
    strength = rng.uniform(0.3, 0.9) if max_strength is None else max_strength
    shading_target = alpha * strength  # regression ground truth: fraction shaded

    atten = 1.0 - shading_target  # fraction of direct light remaining
    blue_shift = shading_target   # stronger shadow -> stronger blue-shift

    shifted = linear.copy()
    shifted[..., 0] *= (1.0 - 0.30 * blue_shift)   # red drops
    shifted[..., 1] *= (1.0 - 0.05 * blue_shift)   # green ~unchanged
    shifted[..., 2] *= (1.0 + 0.50 * blue_shift)   # blue rises
    shifted *= atten[..., None]
    shifted = np.clip(shifted, 0.0, 1.0)

    composited = encode(shifted)

    class_map = np.where(~valid_mask, OBSTRUCTION, UNSHADED).astype(np.uint8)
    class_map[(shading_target > 0.03) & valid_mask] = SHADOW
    return composited, shading_target, class_map


def composite_glare(rgb_u8: np.ndarray, valid_mask: np.ndarray, rng: np.random.Generator, max_strength=None):
    """Paste a procedural specular glare pattern - either a small localized
    glint or frame-wide haze, at the real ratio seen in the hand-annotated
    set (see _GLOBAL_HAZE_PROB) - NOT shadow's shared bar/cloud/dust shape
    generator, which models geometries (rail shadows, settled dust) that
    don't correspond to any real specular-reflection phenomenon. Its
    regression target is masked out of the loss (section 6a) - callers should
    combine class_map==REFLECTION with the loss-masking logic in src.model.train,
    not trust shading_target there.

    Reflection color is randomly clear-sky (blue) or overcast-sky (neutral
    white) - a real cloud-reflection glare picks up the cloud's own neutral
    color, not the clear-sky blue, and the two are visually distinct.

    Returns (composited_rgb_u8, shading_target [NaN inside glare], class_map).
    """
    h, w = rgb_u8.shape[:2]
    linear = linearize(rgb_u8)

    alpha = _global_haze_mask(h, w, rng, valid_mask) if rng.random() < _GLOBAL_HAZE_PROB \
        else _small_glare_glint_mask(h, w, rng)
    strength = rng.uniform(0.3, 0.85) if max_strength is None else max_strength
    boost = alpha * strength
    sky_color = _SKY_COLOR_CLEAR if rng.random() < 0.6 else _SKY_COLOR_OVERCAST

    brightened = linear * (1.0 + 1.5 * boost[..., None])
    mix = np.clip(boost, 0.0, 1.0)[..., None]
    desaturated = brightened * (1.0 - 0.6 * mix) + sky_color * brightened.mean(axis=-1, keepdims=True) * 0.6 * mix
    desaturated = np.clip(desaturated, 0.0, 1.0)

    composited = encode(desaturated)

    class_map = np.where(~valid_mask, OBSTRUCTION, UNSHADED).astype(np.uint8)
    is_glare = (boost > 0.03) & valid_mask
    class_map[is_glare] = REFLECTION

    shading_target = np.zeros((h, w), dtype=np.float64)
    shading_target[is_glare] = np.nan  # masked out of the regression loss
    return composited, shading_target, class_map


def composite_invalid(rgb_u8: np.ndarray, valid_mask: np.ndarray, rng: np.random.Generator):
    """Paste an on-panel occlusion (bird dropping or snow patch) onto a clean
    module. Unlike shadow/glare, this REPLACES the underlying pixels with a
    representative material color rather than attenuating/brightening the
    module's own signal - an occluded pixel's brightness is not a shading
    measurement at all, so its regression target is masked (NaN), same
    treatment as glare.

    Returns (composited_rgb_u8, shading_target [NaN inside occlusion], class_map).
    """
    h, w = rgb_u8.shape[:2]
    linear = linearize(rgb_u8)

    if rng.random() < 0.5:
        alpha = _random_bird_dropping_mask(h, w, rng)
        material_color = _BIRD_DROPPING_COLOR
    else:
        alpha = _random_snow_patch_mask(h, w, rng)
        material_color = _SNOW_COLOR

    mix = alpha[..., None]
    composited_linear = np.clip(linear * (1.0 - mix) + material_color * mix, 0.0, 1.0)
    composited = encode(composited_linear)

    # higher threshold than shadow/glare's 0.03 - only score solid coverage as
    # invalid, not the shape generator's faint blurred edge.
    is_occluded = (alpha > 0.15) & valid_mask
    class_map = np.where(~valid_mask, OBSTRUCTION, UNSHADED).astype(np.uint8)
    class_map[is_occluded] = OBSTRUCTION

    shading_target = np.zeros((h, w), dtype=np.float64)
    shading_target[is_occluded] = np.nan
    return composited, shading_target, class_map


def composite_random(rgb_u8: np.ndarray, valid_mask: np.ndarray, rng: np.random.Generator):
    """Randomly apply a shadow, a glare, both (non-overlapping-ish), an
    on-panel occlusion, or neither (a clean pass-through sample, needed for
    the false-shading-rate metric)."""
    choice = rng.choice(
        ["shadow", "glare", "both", "invalid", "clean"], p=[0.35, 0.20, 0.20, 0.15, 0.10],
    )

    if choice == "clean":
        class_map = np.where(valid_mask, UNSHADED, OBSTRUCTION).astype(np.uint8)
        shading_target = np.zeros(rgb_u8.shape[:2], dtype=np.float64)
        return rgb_u8.copy(), shading_target, class_map

    if choice == "shadow":
        return composite_shadow(rgb_u8, valid_mask, rng)

    if choice == "glare":
        return composite_glare(rgb_u8, valid_mask, rng)

    if choice == "invalid":
        return composite_invalid(rgb_u8, valid_mask, rng)

    # both: shadow first, then glare on top (glare's class label wins where both fire)
    comp1, shade1, cls1 = composite_shadow(rgb_u8, valid_mask, rng, max_strength=rng.uniform(0.3, 0.7))
    comp2, shade2, cls2 = composite_glare(comp1, valid_mask, rng, max_strength=rng.uniform(0.3, 0.7))
    shade_combined = np.where(cls2 == REFLECTION, shade2, shade1)
    cls_combined = np.where(cls2 == REFLECTION, cls2, cls1).astype(np.uint8)
    return comp2, shade_combined, cls_combined


def apply_degradation_tint(rgb_u8: np.ndarray, valid_mask: np.ndarray, rng: np.random.Generator, max_strength=None):
    """Paste a persistent, edge-concentrated red/brown tint - the visual
    signature of real module degradation, validated against a genuine
    degraded module in the real dataset (M_r3_c1): a red-share increase /
    blue-share decrease concentrated at the module's edges, roughly 2x
    stronger there than the same edge-vs-center pattern any module shows at
    baseline (a mild vignette-like effect present even in healthy modules).

    Unlike shadow/glare, this does NOT touch brightness/irradiance at all -
    it is a persistent MATERIAL property, independent of and applied BEFORE
    whatever instantaneous lit/shadow/glare/invalid state gets composited on
    top (see composite_random_with_degradation) - a degraded strip is shaded
    sometimes and lit sometimes, exactly like a healthy strip.

    Returns (tinted_rgb_u8, degradation_target [0,1] float HxW, masked to 0
    outside valid_mask).
    """
    h, w = rgb_u8.shape[:2]
    linear = linearize(rgb_u8)
    strength = rng.uniform(0.3, 1.0) if max_strength is None else max_strength

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    edge_dist = np.minimum.reduce([xx, (w - 1) - xx, yy, (h - 1) - yy]) / max(min(h, w) / 2.0, 1e-6)
    edge_weight = np.clip(1.0 - edge_dist, 0.0, 1.0) ** 1.5  # soft falloff from the border inward

    degradation_target = np.clip(edge_weight * strength, 0.0, 1.0)
    tint = degradation_target[..., None]

    tinted = linear.copy()
    tinted[..., 0] *= (1.0 + 0.25 * tint[..., 0])  # red rises
    tinted[..., 2] *= (1.0 - 0.20 * tint[..., 0])  # blue drops
    tinted = np.clip(tinted, 0.0, 1.0)

    composited = encode(tinted)
    degradation_target = np.where(valid_mask, degradation_target, 0.0)
    return composited, degradation_target


def composite_random_with_degradation(
    rgb_u8: np.ndarray, valid_mask: np.ndarray, rng: np.random.Generator, degradation_frac: float = 0.3,
):
    """composite_random, with an independent chance of also carrying a
    persistent degradation tint underneath - degradation is orthogonal to
    instantaneous lit/shadow/glare/invalid state, not an alternative to it,
    so it's drawn as its own coin flip rather than folded into
    composite_random's mutually-exclusive choice.

    An on-panel occlusion (invalid) REPLACES pixels entirely (composite_invalid),
    so any degradation tint underneath becomes physically unobservable there -
    the ground truth reflects that: degradation_target is masked (NaN) wherever
    the final class is OBSTRUCTION, same convention as shading_target elsewhere.

    Returns (composited_rgb_u8, shading_target, class_map, degradation_target).
    """
    if rng.random() < degradation_frac:
        rgb_u8, degradation_target = apply_degradation_tint(rgb_u8, valid_mask, rng)
    else:
        degradation_target = np.zeros(rgb_u8.shape[:2], dtype=np.float64)

    composited, shading_target, class_map = composite_random(rgb_u8, valid_mask, rng)
    degradation_target = np.where(class_map == OBSTRUCTION, np.nan, degradation_target)
    return composited, shading_target, class_map, degradation_target
