"""Robust sky and noise estimates in the input image's linear units."""

import numpy as np
from scipy.ndimage import gaussian_filter

from samefield._arrays import Array, mono

TILE = 64


def mad(values: np.ndarray) -> float:
    """Median absolute deviation scaled to estimate Gaussian sigma."""
    return 1.4826 * float(np.median(np.abs(values - np.median(values))))


def measure(pixels: Array) -> dict[str, float]:
    """Fit a plane to faint tile medians, with x along columns and y along rows."""
    pixels = mono(pixels)
    if min(pixels.shape) < TILE * 2:
        raise ValueError("Need at least two complete sky tiles on each axis")
    # Fit the low 15% of 64 x 64 cell medians. Re-select by residual on
    # each pass to avoid restricting the fit to the dim end of a gradient.
    ny, nx = (d // TILE for d in pixels.shape)
    boxes = pixels[: ny * TILE, : nx * TILE].reshape(ny, TILE, nx, TILE)
    medians = np.median(boxes, axis=(1, 3)).ravel().astype(np.float64)
    rows, cols = np.indices((ny, nx))
    design = np.column_stack((np.ones(ny * nx), cols.ravel(), rows.ravel()))
    low = medians <= np.percentile(medians, 15)
    for _ in range(6):
        coef, _, rank, _ = np.linalg.lstsq(design[low], medians[low], rcond=None)
        if rank < 3:
            raise ValueError("Degenerate sky fit")
        residuals = medians - design @ coef
        low = residuals <= np.percentile(residuals, 15)
    dx, dy = float(coef[1] / TILE), float(coef[2] / TILE)
    base = float(coef[0] - 0.5 * (coef[1] + coef[2]))
    yy, xx = np.ogrid[: pixels.shape[0], : pixels.shape[1]]
    flat = np.asarray(pixels - (base + dx * xx + dy * yy), dtype=np.float32)
    # Estimate brightness from extended detail. Estimate pixel noise only in
    # faint boxes. A field-wide MAD also counts the variation across the nebula.
    top = float(np.percentile(gaussian_filter(flat, 6)[::8, ::8], 99.7))
    high_pass = flat - gaussian_filter(flat, 4)
    sky = high_pass[: ny * TILE, : nx * TILE].reshape(ny, TILE, nx, TILE)
    noise = mad(sky.swapaxes(1, 2).reshape(-1, TILE, TILE)[low])
    if not 0 < noise < top:
        raise ValueError("Unusable signal range")
    return {
        "base": base,
        "dx": dx,
        "dy": dy,
        "top": top,
        "noise": noise,
        "field_mad": mad(flat[::7, ::7]),
        "peak": float(pixels.max()),
    }
