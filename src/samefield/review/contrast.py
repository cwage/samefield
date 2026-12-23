"""Measure local contrast on fixed features, star annuli and star-free patches."""

import numpy as np
from numpy.typing import NDArray

from samefield._arrays import Array, Mask
from samefield.measurements.skyfit import mad

Point = tuple[int, int]
# The feature and two flank origins, followed by the common width and height.
Feature = tuple[Point, Point, Point, int, int]

LIMIT = 0.12
SHADOW = [0.07, 0.26]
HIGHLIGHT = [0.80, 0.97]


def transfer(
    before: Array, after: Array, stars: Array, mask: Array, response: Array
) -> dict[str, object]:
    """Check one common gain on all RGB planes and the three protected ranges."""
    gain = 1 + LIMIT * mask * (2 * response - 1)
    changed = np.any(before != after, axis=0)
    low, _ = SHADOW
    _, high = HIGHLIGHT
    protected = (before.mean(axis=0) <= low) | (before.max(axis=0) >= high) | (stars == 1)
    # A Float32 mean at the shadow boundary can round to 0.07 even
    # when the true mean is just above it. Require exact RGB equality.
    if np.any(changed & (protected | (mask == 0))):
        raise ValueError("Changed protected pixels")
    if not np.any(changed) or np.any(mask > 1 - stars + 1e-6):
        raise ValueError("Check local contrast mask")
    error = max(float(np.max(np.abs(a * gain - b))) for a, b in zip(before, after, strict=True))
    if error > 3e-7:
        raise ValueError("RGB samples disagree with the saved gain")
    return {
        "max_rgb_error": error,
        "changed_pixels": int(changed.sum()),
        "protected_pixels": int((mask == 0).sum()),
        "gain_range": [float(gain.min()), float(gain.max())],
    }


def feature(pair: tuple[Array, Array], available: Mask, boxes_xy: Feature) -> dict[str, object]:
    """Signed center minus the mean of the flanks in 0–255 display levels."""
    center, left, right, w, h = boxes_xy
    if min(w, h) < 1:
        raise ValueError("Expected a positive feature size")
    boxes = []
    for x, y in (center, left, right):
        keep = available[y : y + h, x : x + w]
        if x < 0 or y < 0 or keep.shape != (h, w) or keep.sum() < w * h / 2:
            raise ValueError("Insufficient samples for feature")
        boxes.append([float(np.median(v[y : y + h, x : x + w][keep])) for v in pair])
    delta = [c - (a + b) / 2 for c, a, b in zip(*boxes, strict=True)]
    if delta[0] == 0:
        raise ValueError("Flat reference for feature")
    return {
        "medians": boxes,
        "separation": delta,
        "change_pct": 100 * (delta[1] / delta[0] - 1),
    }


def texture(pair: tuple[Array, Array], available: Mask, side: int) -> dict[str, object]:
    """Robust spread of disjoint 2x2 mixed differences at a chosen bin size."""
    if side < 1:
        raise ValueError("Expected a positive bin size")
    h, w = (size // (2 * side) for size in available.shape)
    shape = h, 2, side, w, 2, side
    keep = available[: h * 2 * side, : w * 2 * side].reshape(shape).all(axis=(1, 2, 4, 5))
    if not keep.any():
        raise ValueError("No star-free patches")
    spread = []
    for image in pair:
        v = image[: h * 2 * side, : w * 2 * side].reshape(shape).mean(axis=(2, 5))
        residual = (v[:, 0, :, 0] - v[:, 0, :, 1] - v[:, 1, :, 0] + v[:, 1, :, 1]) / 2
        spread.append(mad(residual[keep]))
    return {"samples": int(keep.sum()), "sigma": spread}


def structure(pair: tuple[Array, Array], available: Mask) -> dict[str, object]:
    """RMS separation of 12 px cells from neighbors 24 px away on each axis."""
    h, w = (s // 12 for s in available.shape)
    shape = h, 12, w, 12
    keep = available[: 12 * h, : 12 * w].reshape(shape)
    counts = keep.sum(axis=(1, 3))
    ok = counts >= 108
    result = []
    for v in pair:
        total = (v[: 12 * h, : 12 * w].reshape(shape) * keep).sum(axis=(1, 3))
        means = total / np.maximum(counts, 1)
        differences = []
        for grid, good in ((means, ok), (means.T, ok.T)):
            use = good[2:-2] & good[:-4] & good[4:]
            differences.append((grid[2:-2] - (grid[:-4] + grid[4:]) / 2)[use])
        samples = np.concatenate(differences)
        if not samples.size:
            raise ValueError("No usable cell triples")
        result.append(float(np.sqrt(np.mean(samples**2))))
    return {"triples": int(samples.size), "rms": result}


def patch(
    pair: tuple[Array, Array], available: Mask, box: tuple[int, int, int, int]
) -> dict[str, object]:
    x, y, w, h = box
    cut = np.s_[y : y + h, x : x + w]
    keep = available[cut]
    if min(x, y) < 0 or keep.shape != (h, w) or not keep.any():
        raise ValueError("Missing patch samples")
    local = (pair[0][cut], pair[1][cut])
    return {
        "median": [float(np.median(v[keep])) for v in local],
        "mean_shift": float((local[1] - local[0])[keep].mean()),
        "structure": structure(local, keep),
        "fine": texture(local, keep, 1),
        "binned_4": texture(local, keep, 4),
    }


def rings(delta: Array, positions: NDArray[np.int64]) -> dict[str, object]:
    """Star-centered changes and a local ring test at the mask boundary."""
    if positions.ndim != 2 or positions.shape[1] != 2 or not len(positions):
        raise ValueError("Expected one or more star positions")
    x, y = positions.T
    radius = 24
    if (
        min(x.min(), y.min(), delta.shape[1] - 1 - x.max(), delta.shape[0] - 1 - y.max())
        < radius
    ):
        raise ValueError("Incomplete star aperture")
    grid = np.arange(-radius, radius + 1)
    r = np.hypot(grid[:, None], grid[None, :])
    samples = delta[
        y[:, None, None] + grid[None, :, None], x[:, None, None] + grid[None, None, :]
    ]
    core = float(np.max(abs(samples[:, r <= 10])))
    if core:
        raise ValueError("A reference star changed inside 10 px")
    profiles = []
    for lo in (10, 14, 18):
        profiles.append(samples[:, (r > lo) & (r <= lo + 4)].mean(axis=1))
    inner, middle, outer = profiles
    residual = middle - (inner + outer) / 2
    return {
        "n": len(x),
        "max_abs_core": core,
        "median_10_14_18_22": [float(np.median(v)) for v in profiles],
        "ring_median": float(np.median(residual)),
        "ring_abs_p95": float(np.percentile(abs(residual), 95)),
        "ring_abs_max": float(np.max(abs(residual))),
        "worst_xy": positions[np.argmax(abs(residual))].tolist(),
    }
