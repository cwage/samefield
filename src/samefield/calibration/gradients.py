"""Compare gradients within the same good pixels of two linear images."""

import numpy as np

from samefield._arrays import Array, Mask, Vector, blocks


def plane(
    a: Vector, b: Vector, design: Vector, percentile: int, *, select_on: Vector | None = None
) -> dict[str, object]:
    """Adapt the original skyfit low-envelope selection to the mean of both frames.

    Columns are constant, x and y. The latter span one unit across the crop.
    Both fits use exactly the same set of cells. No fit is applied to the images.
    """
    if len(a) != len(b) or len(a) != len(design) or len(a) < 100:
        raise ValueError("Check the common field for gradient measurement")
    pooled = (a + b) / 2 if select_on is None else select_on
    low = pooled <= np.percentile(pooled, percentile)
    for _ in range(6):
        fit, _, rank, _ = np.linalg.lstsq(design[low], pooled[low], rcond=None)
        if rank != 3:
            raise ValueError("Degenerate sky sample")
        residual = pooled - design @ fit
        low = residual <= np.percentile(residual, percentile)
    result: dict[str, object] = {"cells": int(low.sum()), "percentile": percentile}
    for name, data in (("reference", a), ("candidate", b)):
        fit, _, rank, _ = np.linalg.lstsq(design[low], data[low], rcond=None)
        if rank != 3 or not np.isfinite(fit).all():
            raise ValueError("Invalid gradient fit")
        error = data[low] - design[low] @ fit
        result[name] = {
            "center": float(fit[0]),
            "right_minus_left": float(fit[1]),
            "bottom_minus_top": float(fit[2]),
            "slope": float(np.hypot(*fit[1:])),
            "residual_rms": float(np.sqrt(np.mean(error**2))),
        }
    return result


def strip(a: Array, good: Mask, width: int, bands: int = 24) -> dict[str, object]:
    """Measure paired side strips in equal horizontal bands."""
    if a.shape != good.shape or bands < 2 or len(a) % bands or not 0 < 2 * width < a.shape[1]:
        raise ValueError("Check strip geometry")
    values = []
    for section in np.split(np.arange(len(a)), bands):
        rows = slice(section[0], section[-1] + 1)
        pair = np.concatenate(
            [a[rows, sl][good[rows, sl]] for sl in (slice(width), slice(-width, None))]
        )
        if not len(pair):
            raise ValueError("Missing side samples")
        values.append(float(np.median(pair)))
    y = (np.arange(bands) + 0.5) / bands - 0.5
    slope, center = np.polyfit(y, values, 1)
    return {
        "levels": values,
        "bottom_minus_top": float(slope),
        "residual_rms": float(np.sqrt(np.mean((values - center - y * slope) ** 2))),
    }


def tiles(a: Array, b: Array, good: Mask, size: int) -> tuple[Vector, Vector, Vector]:
    """Use only complete cells. Unmeasured borders narrow symmetrically."""
    if a.shape != b.shape or a.shape != good.shape or not 0 < size <= min(good.shape):
        raise ValueError("Expected a common field and a positive tile size that fits")
    h, w = good.shape
    y0, x0 = (h % size) // 2, (w % size) // 2
    region = np.s_[y0 : y0 + h // size * size, x0 : x0 + w // size * size]
    mask = good[region].reshape(h // size, size, w // size, size).all(axis=(1, 3))
    y, x = np.nonzero(mask)
    cells = [
        np.median(blocks(frame[region], size), axis=(1, 3))[mask].astype(float)
        for frame in (a, b)
    ]
    design = np.column_stack(
        (
            np.ones(len(y)),
            ((x + 0.5) * size + x0) / w - 0.5,
            ((y + 0.5) * size + y0) / h - 0.5,
        )
    )
    return cells[0], cells[1], design


def sensitivity(a: Array, b: Array, good: Mask) -> dict[int, dict[str, dict[str, object]]]:
    """Check the effect of choosing the faint field on either stack alone."""
    checks = {}
    for size in (32, 64, 128):
        x, y, design = tiles(a, b, good, size)
        checks[size] = {
            label: plane(x, y, design, 15, select_on=source)
            for label, source in (("reference", x), ("both", None), ("candidate", y))
        }
    return checks


def gradients(
    a: Array,
    b: Array,
    good: Mask,
    size: int = 64,
    *,
    widths: tuple[int, ...] = (),
    bands: int = 24,
) -> dict[str, object]:
    x, y, design = tiles(a, b, good, size)
    return {
        "cell_size": size,
        "planes": {p: plane(x, y, design, p) for p in (10, 15, 25)},
        "strips": {
            width: [strip(frame, good, width, bands) for frame in (a, b)] for width in widths
        },
    }


def line_steps(delta: Array, good: Mask) -> dict[str, float | int]:
    """Find coherent jumps between adjacent rows of a matched difference image.

    Difference along each column first so a disappearing corner, a bright
    star or a patch of bright nebula cannot set a whole row's level.
    """
    if delta.shape != good.shape or delta.ndim != 2 or min(delta.shape) < 2:
        raise ValueError("Check shape for the seam test")
    pair = good[1:] & good[:-1]
    use = pair.sum(axis=1) >= 0.9 * pair.shape[1]
    if not use.any():
        raise ValueError("Insufficient shared lines for the seam test")
    steps = np.where(pair, np.diff(delta, axis=0), np.nan)
    values = np.nanmedian(steps[use], axis=1)
    if not np.isfinite(values).all():
        raise ValueError("Invalid row differences")
    peak = int(np.argmax(np.abs(values)))
    return {
        "line_pairs": int(len(values)),
        "p99_abs_adu": float(np.percentile(np.abs(values), 99)),
        "max_abs_adu": float(abs(values[peak])),
        "signed_peak_adu": float(values[peak]),
        "second_line_index": int(np.flatnonzero(use)[peak] + 1),
    }
