"""Look for repeatable contrast in apparently black areas of a finished image."""

import numpy as np
from numpy.typing import NDArray

from samefield._arrays import Array

GRID = 32
GAP = 3


def tiles(values: Array) -> Array:
    rows, cols = (d // GRID for d in values.shape)
    a = values[: rows * GRID, : cols * GRID]
    return a.reshape(rows, GRID, cols, GRID).transpose(0, 2, 1, 3)


def contrast(a: Array) -> Array:
    # Subtract the average of two equally spaced boxes to remove a linear gradient.
    return a[:, GAP:-GAP] - 0.5 * (a[:, : -2 * GAP] + a[:, 2 * GAP :])


def dark_triples(fraction: Array) -> NDArray[np.bool_]:
    """Use only three nearly black squares, away from the crop boundary."""
    dark = fraction >= 0.95
    keep = dark[:, GAP:-GAP] & dark[:, : -2 * GAP] & dark[:, 2 * GAP :]
    keep[:4] = keep[-4:] = False
    keep[:, :4] = keep[:, -4:] = False
    return keep


def correlation(a: Array, b: Array) -> float | None:
    if a.size < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def repeatability(
    first: Array, second: Array, fraction: Array
) -> dict[str, int | float | None]:
    """Compare two tile-median grids where a third grid gives the black fraction.

    The control shifts the second grid down four rows of tiles, without wrapping.
    """
    if first.ndim != 2 or first.shape != second.shape or first.shape != fraction.shape:
        raise ValueError("Expected matched grids of tile medians and black fractions")
    if not np.all((fraction >= 0) & (fraction <= 1)):
        raise ValueError("Black fractions must be in [0, 1]")
    keep = dark_triples(fraction)
    first, second = contrast(first), contrast(second)
    a, b = first[keep], second[keep]
    if not a.size:
        raise ValueError("No shared dark triples")
    # Control: pair different sky positions, requiring BOTH to pass the same dark cut.
    # Exclude the first four rows so the shift never wraps to the opposite edge.
    shifted = 4
    other_keep = keep & np.roll(keep, shifted, axis=0)
    other_keep[:shifted] = False
    control = np.roll(second, shifted, axis=0)[other_keep]
    high = np.abs(a) >= np.percentile(np.abs(a), 90)
    return {
        "triples": int(a.size),
        "correlation": correlation(a, b),
        "control_triples": int(control.size),
        "control_correlation": correlation(first[other_keep], control),
        "strong_same_sign_fraction": float(np.mean(a[high] * b[high] > 0)),
    }
