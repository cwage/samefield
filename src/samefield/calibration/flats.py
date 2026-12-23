"""Flat-field response, scatter, and dust shadows at user-specified locations."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter

from samefield._arrays import Array, Mask


@dataclass(frozen=True)
class Ring:
    """Three disjoint annuli in pixels, with the dust feature in the middle."""

    radii: tuple[int, int, int] = (210, 300, 390)
    half_width: int = 20
    sectors: int = 24

    def __post_init__(self) -> None:
        if (
            len(self.radii) != 3
            or self.half_width < 1
            or self.sectors < 1
            or self.radii[0] <= self.half_width
            or min(np.diff(self.radii)) < 2 * self.half_width
        ):
            raise ValueError(
                "Expected three ordered, non-overlapping annuli and positive sectors"
            )


def field(image: Array) -> Array:
    """Plane residuals on 40 px cells, sampled at even coordinates, in percent."""
    h, w = (n // 40 for n in image.shape)
    if min(h, w) < 2:
        raise ValueError("Need at least two complete 40 px cells per axis")
    sampled = image[: h * 40 : 2, : w * 40 : 2]
    cells = np.median(sampled.reshape(h, 20, w, 20), axis=(1, 3)).astype(float)
    if not np.isfinite(cells).all() or np.median(cells) <= 0:
        raise ValueError("Expected finite cells with a positive median response")
    smooth = gaussian_filter(cells, 1.5)
    y, x = np.indices((h, w))
    a = np.column_stack((np.ones(x.size), x.ravel(), y.ravel()))
    plane = (a @ np.linalg.lstsq(a, smooth.ravel(), rcond=None)[0]).reshape(h, w)
    return np.asarray(100 * (smooth - plane) / np.median(cells), dtype=np.float32)


def difference(value: float, adjacent: float) -> float:
    if adjacent <= 0 or not np.isfinite([value, adjacent]).all():
        raise ValueError("Invalid patch values")
    return 100 * (value - adjacent) / adjacent


def dust_sectors(
    image: Array, center: tuple[int, int], *, ring: Ring = Ring()
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the ring and flanking levels at fixed radii in matched angular sectors."""
    cx, cy = center
    end = ring.radii[-1] + ring.half_width
    if cx < end or cy < end or cx + end > image.shape[1] or cy + end > image.shape[0]:
        raise ValueError("The full dust mask must fit inside the image")
    crop = image[cy - end : cy + end, cx - end : cx + end]
    y, x = np.mgrid[-end:end, -end:end]
    r = np.hypot(x, y)
    sector = np.floor(np.mod(np.arctan2(y, x), 2 * np.pi) * ring.sectors / (2 * np.pi)).astype(
        int
    )
    values = []
    for radius in ring.radii:
        take = (r >= radius - ring.half_width) & (r < radius + ring.half_width)
        data, groups = crop[take], sector[take]
        if np.unique(groups).size != ring.sectors:
            raise ValueError("At least one dust sector is empty")
        values.append([np.median(data[groups == n]) for n in range(ring.sectors)])
    inner, middle, outer = np.array(values, dtype=float)
    return middle, (inner + outer) / 2


def shadow(image: Array, center: tuple[int, int], *, ring: Ring = Ring()) -> dict[str, float]:
    """Compare the small donut to its flanks within matched azimuth sectors."""
    levels, reference = dust_sectors(image, center, ring=ring)
    if np.any(reference <= 0):
        raise ValueError("Expected positive flank levels")
    contrasts = (levels / reference - 1) * 100
    return {
        "median_pct": float(np.median(contrasts)),
        "q25_pct": float(np.percentile(contrasts, 25)),
        "q75_pct": float(np.percentile(contrasts, 75)),
    }


def fine_scatter(image: Array) -> float:
    """Robust scatter of horizontal neighbors in the center (up to 2048 x 2048 px), as percent."""
    y, x = image.shape[0] // 2, image.shape[1] // 2
    r = min(y, x, 1024)
    area = image[y - r : y + r, x - r : x + r]
    if r == 0 or np.median(area) <= 0:
        raise ValueError("Expected a positive central patch")
    diff = np.diff(area, axis=1)
    sigma = 1.4826 * np.median(np.abs(diff - np.median(diff))) / np.sqrt(2)
    return float(100 * sigma / np.median(area))


def ring_stats(
    a: Array, b: Array, good: Mask, center: tuple[int, int], *, ring: Ring = Ring()
) -> dict[str, object]:
    if a.shape != b.shape or a.shape != good.shape:
        raise ValueError("Expected a common grid for dust comparison")
    r = ring.radii[-1] + ring.half_width
    x, y = center
    patch = good[y - r : y + r, x - r : x + r]
    if patch.shape != (2 * r, 2 * r) or not patch.all():
        raise ValueError("Dust sectors outside shared coverage")
    levels = []
    for image in (a, b):
        response, adjacent = dust_sectors(image, center, ring=ring)
        levels.append(response - adjacent)
    before, after = levels
    return {
        "xy": center,
        "reference_adu": float(np.median(before)),
        "candidate_adu": float(np.median(after)),
        "paired_change_adu": float(np.median(after - before)),
        "closer_sectors": int(np.sum(np.abs(after) < np.abs(before))),
        "reference_sectors": before.tolist(),
        "candidate_sectors": after.tolist(),
    }
