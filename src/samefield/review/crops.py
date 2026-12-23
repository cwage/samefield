"""Find corresponding native crops when frames differ by a translation."""

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree

from samefield._arrays import Array
from samefield.rendering.plates import tile


def peaks(a: Array) -> Array:
    """Bright local maxima for centering crops, including saturated stars."""
    smoothed = gaussian_filter(a, 1)
    bright = smoothed > np.median(smoothed[::8, ::8]) + 3000
    mask = bright & (smoothed == maximum_filter(smoothed, 21))
    y, x = np.where(mask)
    order = np.argsort(smoothed[mask])[::-1]
    return np.asarray([x[order], y[order]], dtype=np.float32).T


def offset(p: Array, q: Array) -> tuple[int, int, int]:
    """Vote on an integer translation. No resampling or aligned lights."""
    if min(len(p), len(q)) < 25:
        raise ValueError("Insufficient stars for matching")
    delta = (q[:90, None] - p[None, :90]).reshape(-1, 2)
    votes = cKDTree(delta).query_ball_point(delta, r=12, return_length=True)
    seed = delta[votes.argmax()]
    distance, indices = cKDTree(q).query(p + seed)
    good = distance < 10
    count = int(good.sum())
    if count < 25 or len(np.unique(indices[good])) != count:
        raise ValueError("Ambiguous field match")
    dx, dy = np.rint(np.median(q[indices[good]] - p[good], axis=0))
    return int(dx), int(dy), count


def cut(a: Array, x: int, y: int, w: int, h: int) -> Array:
    view = tile(a, (x - w // 2, y - h // 2, w, h))
    if view.shape != (h, w) or not np.isfinite(view).all():
        raise ValueError("Bad crop")
    return view


def square(a: Array, point: tuple[int, int], r: int) -> float:
    x, y = point
    if r <= 0 or x < r or y < r or x + r > a.shape[1] or y + r > a.shape[0]:
        raise ValueError("Comparison patch outside the common field")
    return float(np.median(a[y - r : y + r, x - r : x + r]))
