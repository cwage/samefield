"""Find point sources on the sharp linear masters and estimate local diffuse color."""

import cv2
import numpy as np
from numpy.typing import NDArray

from samefield._arrays import Array

Stars = NDArray[np.int64]
# Empirical radius curve from stretched narrowband renders. Scores
# sum two responses divided by sqrt(2). Recheck this curve for new data.
SCORES = (4.5, 10, 30, 100, 300, 1000, 3000, 10000, 20000, 30000)
RADII = (5, 6, 8, 11, 15, 20, 27, 36, 48, 58)
SIGMAS = (0.9, 3.0)
MIN_EACH = 2.0
FULL = 0.55
LEVELS = 6
SETTINGS = {
    "dog_sigma": list(SIGMAS),
    "min_each": MIN_EACH,
    "scores": list(SCORES),
    "outer_radii": list(RADII),
    "full_weight_fraction": FULL,
    "field_levels": LEVELS,
}


def response(image: Array) -> Array:
    """Normalize a difference of Gaussians by the robust scatter in the field."""
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError("Need a finite monochrome image")
    narrow, broad = (
        np.asarray(cv2.GaussianBlur(image, (0, 0), s), dtype=np.float32) for s in SIGMAS
    )
    signal = narrow - broad
    sample = signal[::4, ::4]
    sigma = 1.4826 * float(np.median(abs(sample - np.median(sample))))
    if sigma <= 0:
        raise ValueError("No measurable noise in the field")
    return np.asarray(signal / sigma, dtype=np.float32)


def catalog(ha: Array, sii: Array) -> Stars:
    """Return x, y, outer radius. Require a common, compact peak in both filters."""
    if ha.shape != sii.shape:
        raise ValueError("Filters must share a grid")
    a, b = response(ha), response(sii)
    score = (a + b) * (2.0**-0.5)
    peaks = score == cv2.dilate(score, np.ones((5, 5), dtype=np.uint8))
    y, x = np.nonzero(peaks & (score >= SCORES[0]) & (np.minimum(a, b) >= MIN_EACH))
    # A narrow ridge stays bright along its axis on both sides. Allow
    # flat-topped, saturated stars to bypass this compactness test.
    pad = np.pad(score, 2, mode="edge")
    pairs = [
        np.minimum(pad[y + 2 + dy, x + 2 + dx], pad[y + 2 - dy, x + 2 - dx])
        for dy, dx in ((0, 2), (2, 0), (2, 2), (2, -2))
    ]
    amplitude = score[y, x]
    keep = (np.maximum.reduce(pairs) < 0.55 * amplitude) | (amplitude > 1000)
    radius = np.interp(np.log(amplitude), np.log(SCORES), RADII)
    return np.asarray(np.column_stack((x, y, np.rint(radius)))[keep], dtype=np.int64)


def selection(shape: tuple[int, int], stars: Stars) -> Array:
    """Soft-edged circles, union by maximum so pairs never get double weight."""
    h, w = shape
    out = np.zeros(shape, dtype=np.float32)
    stamps: dict[int, Array] = {}
    for x, y, r in stars.tolist():
        if not (0 <= x < w and 0 <= y < h and 0 < r <= RADII[-1]):
            raise ValueError("Invalid star or radius")
        if r not in stamps:
            yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
            u = np.clip((1 - np.hypot(yy, xx) / r) / (1 - FULL), 0, 1)
            stamps[r] = (u * u * (3 - 2 * u)).astype(np.float32)
        a, b = max(0, y - r), max(0, x - r)
        patch = out[a : y + r + 1, b : x + r + 1]
        i, j = a - y + r, b - x + r
        np.maximum(patch, stamps[r][i : i + patch.shape[0], j : j + patch.shape[1]], out=patch)
    return out


def linearize(image: Array) -> Array:
    """Decode normalized sRGB for display luminance and local field statistics."""
    return np.asarray(
        np.where(image <= 0.04045, image / 12.92, ((image + 0.055) / 1.055) ** 2.4),
        dtype=np.float32,
    )


def local_field(channel: Array, mask: Array) -> Array:
    """Estimate one channel from *only* unmasked samples at the nearest useful scale.

    Blur the weighted sum and weight separately. Inside larger holes use
    coarser neighborhoods and blend scales as support reappears. The result
    supplies an estimate of the diffuse color under each star.
    """
    if mask.shape != channel.shape or not np.any(mask == 0):
        raise ValueError("Missing unmasked field")
    good = (mask == 0).astype(np.float32)
    layers = []
    num, den = linearize(channel) * good, good
    for _ in range(LEVELS):
        num, den = cv2.pyrDown(num), cv2.pyrDown(den)
        layers.append((num, den))
    if np.min(den) <= 0:
        raise ValueError("No diffuse samples near a star")
    estimate = num / den
    for num, den in reversed(layers[:-1]):
        h, w = den.shape
        coarse = cv2.pyrUp(estimate, dstsize=(w, h))
        weight = np.minimum(1, den / 0.35)
        estimate = coarse + weight * (num / np.maximum(den, 1e-6) - coarse)
    h, w = mask.shape
    return np.asarray(cv2.pyrUp(estimate, dstsize=(w, h)), dtype=np.float32)
