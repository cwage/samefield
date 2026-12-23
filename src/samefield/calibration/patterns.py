"""Compare the repeatable small-scale structure in sets of sensor-aligned flats."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, median_filter

from samefield._arrays import Array, blocks, mono


@dataclass(frozen=True)
class Pattern:
    residual: Array  # Fractional response after removing the smooth illumination.
    count: int
    shape: tuple[int, int]  # Original sensor grid, including any partial bins.
    bin_size: int
    sigma: float


def flat_pattern(
    frames: Iterable[np.ndarray],
    *,
    pedestal: float = 0.0,
    bin_size: int = 4,
    sigma: float = 3.0,
) -> Pattern:
    """Normalize each flat independently, median stack and divide out a quartic surface.

    Pedestal is in input counts. Sigma is in binned pixels. Incomplete bins at the
    right and bottom are discarded. Use the same sensor coordinates for every flat.
    """
    if not isinstance(bin_size, int) or bin_size <= 0:
        raise ValueError("Expected a positive integer bin size")
    if not np.isfinite(pedestal) or not 0 <= sigma < np.inf:
        raise ValueError("Expected a finite pedestal and nonnegative finite sigma")
    samples = []
    shape: tuple[int, int] | None = None
    for frame in frames:
        image = mono(frame)
        height, width = image.shape
        if shape is not None and image.shape != shape:
            raise ValueError("Every flat must have the same sensor dimensions")
        shape = (height, width)
        h, w = height // bin_size, width // bin_size
        if min(h, w) < 5:
            raise ValueError("A quartic surface needs at least five bins on each axis")
        grid = blocks(image[: h * bin_size, : w * bin_size], bin_size)
        values = grid.mean(axis=(1, 3), dtype=np.float64) - pedestal
        level = float(np.median(values))
        if not np.isfinite(level) or level <= 0:
            raise ValueError("Expected a positive median above the pedestal")
        samples.append(values / level)
    if shape is None:
        raise ValueError("Expected at least one flat")

    stack = median_filter(np.median(samples, axis=0), size=3)
    y, x = np.indices(stack.shape, dtype=float)
    x = 2 * x / stack.shape[1] - 1
    y = 2 * y / stack.shape[0] - 1
    terms = [x.ravel() ** i * y.ravel() ** j for i in range(5) for j in range(5 - i)]
    design = np.column_stack(terms)
    weights, _, rank, _ = np.linalg.lstsq(design, stack.ravel(), rcond=None)
    surface = (design @ weights).reshape(stack.shape)
    if rank < design.shape[1] or not np.isfinite(surface).all() or np.any(surface <= 0):
        raise ValueError("Illumination fit is undefined or nonpositive")
    residual = gaussian_filter(stack / surface - 1, sigma)
    return Pattern(mono(residual), len(samples), shape, bin_size, sigma)


@dataclass(frozen=True)
class Comparison:
    cells: int
    scatter_pct: float
    correlation: float | None


def compare_patterns(
    reference: Pattern,
    candidate: Pattern,
    *,
    border: int = 0,
    clip: float = 0.10,
) -> Comparison:
    """Compare on a shared interior mask. Return None for undefined correlation."""
    if (reference.shape, reference.bin_size, reference.sigma) != (
        candidate.shape,
        candidate.bin_size,
        candidate.sigma,
    ):
        raise ValueError("Compare the same sensor grid, binning and smoothing")
    left, right = reference.residual, candidate.residual
    if left.shape != right.shape:
        raise ValueError("Pattern dimensions differ")
    h, w = left.shape
    if not isinstance(border, int) or border < 0 or 2 * border >= min(h, w):
        raise ValueError("Border must leave a nonempty interior")
    if not 0 < clip < np.inf:
        raise ValueError("Clip must be positive and finite")
    inside = np.s_[border : h - border, border : w - border]
    a, b = left[inside], right[inside]
    keep = (np.abs(a) < clip) & (np.abs(b) < clip)
    cells = int(keep.sum())
    if cells < 2:
        raise ValueError("Fewer than two shared cells after clipping")
    x, y = a[keep].astype(float), b[keep].astype(float)
    sx, sy = float(x.std()), float(y.std())
    # A uniform flat can acquire a tiny floating-point residual from the fit.
    correlation = None
    if min(sx, sy) > np.finfo(np.float32).eps:
        correlation = float(np.corrcoef(x, y)[0, 1])
    return Comparison(cells, sy * 100, correlation)
