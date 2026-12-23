"""Count gains and losses of stars at fixed positions from a third image."""

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter, maximum_filter

from samefield._arrays import Array

Y, X = np.mgrid[-20:21, -20:21]
R2 = X * X + Y * Y
ANNULUS = (R2 >= 8**2) & (R2 <= 20**2)
CENTER = R2 <= 2**2
Coords = NDArray[np.int64]
Values = NDArray[np.float64]


def local(values: Array, points: Coords, mask: NDArray[np.bool_]) -> Array:
    return np.asarray(
        values[points[:, 0, None] + Y[mask], points[:, 1, None] + X[mask]], dtype=np.float32
    )


def sky(values: Array, points: Coords) -> tuple[Values, Values]:
    samples = local(values, points, ANNULUS)
    median = np.median(samples, axis=1)
    sigma = 1.4826 * np.median(np.abs(samples - median[:, None]), axis=1)
    if not np.all(sigma > 0):
        raise ValueError("Empty or constant local sky")
    return median.astype(float), sigma.astype(float)


def positions(anchor: Array) -> tuple[Coords, Values]:
    """Pick compact unsaturated peaks on an independent anchor image."""
    use = (anchor == maximum_filter(anchor, 15)) & (anchor < 45000)
    use[:24] = use[-24:] = False
    use[:, :24] = use[:, -24:] = False
    candidates = np.argwhere(use).astype(np.int64)
    kept = []
    ratios = []
    for i in range(0, len(candidates), 1024):
        p = candidates[i : i + 1024]
        center, scatter = sky(anchor, p)
        peak = anchor[p[:, 0], p[:, 1]] - center
        height = peak / scatter
        core = local(anchor, p, CENTER) - center[:, None]
        # The integral relative to peak rejects isolated bad pixels and broad nebulosity.
        area = core.sum(axis=1) / np.maximum(peak, 1e-6)
        good = (height >= 8) & (area >= 2.8) & (area <= 9.5)
        kept.append(p[good])
        ratios.append(height[good])
    if not kept:
        return np.empty((0, 2), dtype=np.int64), np.empty(0, dtype=np.float64)
    return np.vstack(kept), np.concatenate(ratios)


def detect(data: Array, points: Coords) -> Values:
    """Locally significant peak within 2 px of a fixed anchor position."""
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Expected an array of row and column pairs")
    if not len(points):
        return np.empty(0, dtype=np.float64)
    if np.any(points < 20) or np.any(points >= np.array(data.shape) - 20):
        raise ValueError("Detection aperture crosses the image boundary")
    response = gaussian_filter(data, 1.35) - gaussian_filter(data, 4.5)
    peaks = np.where(response == maximum_filter(response, 5), response, -np.inf).astype(
        np.float32
    )
    scores = []
    for i in range(0, len(points), 1024):
        p = points[i : i + 1024]
        med, sigma = sky(response, p)
        best = np.max(local(peaks, p, CENTER), axis=1)
        scores.append(np.maximum(0, (best - med) / sigma))
    return np.concatenate(scores)


def counts(a: Values, b: Values) -> dict[str, object]:
    if a.shape != b.shape or not np.isfinite([a, b]).all():
        raise ValueError("Mismatched detection samples")
    result: dict[str, object] = {"positions": len(a)}
    for threshold in (4, 5, 6):
        x, y = a >= threshold, b >= threshold
        result[str(threshold)] = {
            "control": int(x.sum()),
            "combined": int(y.sum()),
            "gained": int((y & ~x).sum()),
            "lost": int((x & ~y).sum()),
        }
    return result
