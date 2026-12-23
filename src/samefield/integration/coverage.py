"""Count the contributing frames at each pixel of a reference grid."""

import numpy as np
from numpy.typing import NDArray

Matrix = NDArray[np.float64]
Span = NDArray[np.int64]
Coverage = NDArray[np.int16]


def footprint(m: Matrix, w: int, h: int) -> tuple[Span, Span]:
    """Integer reference pixels inside the input, as a half-open span per row.

    Each transformation matrix maps the reference grid to source coordinates.
    With positive denominator D the source bounds are 0 <= X < wD,
    0 <= Y < hD. Each bound clips one side of each reference row.
    """
    if (
        w < 1
        or h < 1
        or m.shape != (3, 3)
        or not np.isfinite(m).all()
        or np.linalg.matrix_rank(m) < 3
    ):
        raise ValueError("Expected positive dimensions and an invertible 3 by 3 matrix")
    u, v, d = m
    if min(d @ [x, y, 1] for x in (0, w - 1) for y in (0, h - 1)) <= 0:
        raise ValueError("Projection crosses infinity")
    rows = np.arange(h, dtype=np.float64)
    lo = np.zeros(h, dtype=np.int64)
    hi = np.full(h, w, dtype=np.int64)
    for (a, b, c), strict in [(u, False), (v, False), (w * d - u, True), (h * d - v, True)]:
        intercept = b * rows + c
        if a == 0:
            hi[intercept <= 0 if strict else intercept < 0] = 0
            continue
        boundary = np.clip(-intercept / a, -1, w)
        if a > 0:
            first = np.floor(boundary) + 1 if strict else np.ceil(boundary)
            np.maximum(lo, first.astype(np.int64), out=lo)
        else:
            end = np.ceil(boundary) if strict else np.floor(boundary) + 1
            np.minimum(hi, end.astype(np.int64), out=hi)
    np.minimum(lo, w, out=lo)
    return lo, np.maximum(hi, lo)


def count_coverage(transforms: list[Matrix], w: int, h: int) -> Coverage:
    if w < 1 or h < 1 or not 0 < len(transforms) < 32768:
        raise ValueError("Unexpected field or transform list size")
    delta = np.zeros((h, w + 1), dtype=np.int16)
    rows = np.arange(h)
    for transform in transforms:
        start, end = footprint(transform, w, h)
        delta[rows, start] += 1
        delta[rows, end] -= 1
    result = np.cumsum(delta[:, :w], axis=1, dtype=np.int16)
    if result.min() < 0 or result.max() > len(transforms):
        raise ValueError("Invalid coverage")
    return np.asarray(result, dtype=np.int16)


def projected(
    matrix: Matrix, point: tuple[int, int], *, origin: tuple[int, int] = (0, 0)
) -> tuple[float, float]:
    """Map a source point to the reference frame, then subtract the crop origin (x, y)."""
    x, y, d = np.linalg.solve(matrix, [*point, 1])
    if d == 0 or not np.isfinite([x, y, d]).all():
        raise ValueError("Cannot project this point")
    return float(x / d - origin[0]), float(y / d - origin[1])
