"""Track aperture flux, clipped cores and photometric changes across frames."""

import numpy as np
from numpy.typing import NDArray

from samefield._arrays import Array, Mask, Vector
from samefield.integration.coverage import Matrix
from samefield.measurements import profiles
from samefield.measurements.compare import R2, SKY, X, Y
from samefield.measurements.profiles import Match
from samefield.measurements.skyfit import mad

STAMP = np.mgrid[-3:4, -3:4].reshape(2, -1, 1)


def core_maxima(image: NDArray[np.generic], source: Vector, centers: Vector) -> Vector:
    """Use the inverse resampling map to find 7 × 7 cores in the raw sensor grid."""
    xy = source @ centers
    x, y = np.rint(xy[:2] / xy[2]).astype(np.int64)
    h, w = image.shape
    if (x < 3).any() or (x >= w - 3).any() or (y < 3).any() or (y >= h - 3).any():
        raise ValueError("A photometry core is outside the sensor")
    region = image[y + STAMP[0], x + STAMP[1]]
    return np.asarray(np.max(region, axis=0), dtype=np.float64)


RADII = (5, 7)


def stamps(
    matrix: Matrix, centers: Vector, shape: tuple[int, int]
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    xy = matrix @ centers
    x, y = np.rint(xy[:2] / xy[2]).astype(np.int64)
    h, w = shape
    if (x < 12).any() or (x >= w - 12).any() or (y < 12).any() or (y >= h - 12).any():
        raise ValueError("Photometry aperture crosses a sensor boundary")
    return y[:, None, None] + Y, x[:, None, None] + X


def apertures(data: Array) -> Vector:
    sky = np.median(data[:, SKY], axis=1)
    return np.array(
        [
            (data[:, R2 <= radius**2] - sky[:, None]).sum(axis=1, dtype=np.float64)
            for radius in RADII
        ],
        dtype=np.float64,
    )


def drift(flux: Vector, first: Mask) -> Vector:
    """Per-star change between groups, normalized against the same stars in each frame."""
    if flux.ndim != 2 or len(first) != len(flux) or not first.any() or first.all():
        raise ValueError("Need two groups of photometry")
    typical = np.median(flux, axis=0)
    if not np.isfinite(flux).all() or min(typical) <= 0:
        raise ValueError("Check stellar fluxes")
    relative = flux / typical
    transparency = np.median(relative, axis=1)
    if min(transparency) <= 0:
        raise ValueError("Check frame transparency")
    norm = relative / transparency[:, None]
    a, b = (np.median(norm[keep], axis=0) for keep in (first, ~first))
    if min(a) <= 0 or min(b) <= 0:
        raise ValueError("Nonpositive group median")
    ratio = b / a
    return np.asarray(100 * (ratio / np.median(ratio) - 1), dtype=np.float64)


def summary(before: Vector, after: Vector) -> dict[str, object]:
    return {
        "scatter_pct": [mad(np.asarray(x, np.float32)) for x in (before, after)],
        "median_abs_pct": [float(np.median(np.abs(x))) for x in (before, after)],
        "fraction_closer": float(np.mean(np.abs(after) < np.abs(before))),
    }


def sample(names: list[str], count: int) -> list[str]:
    if count <= 0 or len(names) < count:
        raise ValueError("Insufficient calibration pairs")
    return [names[int((j + 0.5) * len(names) / count)] for j in range(count)]


def measured(image: Array, xy: Vector) -> Vector:
    x, y = np.rint(xy[:2] / xy[2]).astype(int)
    h, w = image.shape
    if (x < 24).any() or (x >= w - 24).any() or (y < 24).any() or (y >= h - 24).any():
        raise ValueError("Stellar aperture outside the sensor")
    data = image[y[:, None, None] + profiles.Y, x[:, None, None] + profiles.X]
    sky = np.median(data[:, profiles.BACKGROUND], axis=1)
    return np.array(
        [
            (data[:, profiles.R2 <= r * r] - sky[:, None]).sum(axis=1, dtype=np.float64)
            for r in (7, 14)
        ]
    )


def stack_response(
    stars: list[Match], scale: float, *, height: int, bands: int = 8
) -> list[dict[str, object]]:
    """Change in the same stars in the two final stacks, in matching horizontal bands."""
    if not 0 < bands <= height:
        raise ValueError("Expected a positive number of bands within the image height")
    ratios = np.array([s.new.flux14 / s.old.flux14 for s in stars]) * scale
    y = np.array([s.y for s in stars])
    if (
        not np.isfinite(ratios).all()
        or (ratios <= 0).any()
        or (y < 0).any()
        or (y >= height).any()
    ):
        raise ValueError("Unexpected stacked stellar sample")
    rows = []
    for i in range(bands):
        change = 100 * (ratios[y * bands // height == i] - 1)
        if len(change) < 5:
            raise ValueError("Too few stars to check the vertical trend")
        rows.append(
            {
                "count": len(change),
                "quartiles_pct": np.percentile(change, [25, 50, 75]).tolist(),
            }
        )
    return rows


def endpoints(image: Array, matrix: Vector, centers: Vector) -> dict[str, int | float]:
    """Count boundary values in a calibrated image on the 0 to 1 scale and in the selected stellar cores."""
    peaks = core_maxima(image, matrix, centers)
    return {
        "pixels": image.size,
        "at_or_below_zero": int(np.count_nonzero(image <= 0)),
        "at_or_above_one": int(np.count_nonzero(image >= 1)),
        "cores": len(peaks),
        "cores_at_or_above_one": int(np.count_nonzero(peaks >= 1)),
        "brightest_core": float(peaks.max()),
    }
