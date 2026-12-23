"""Summarize stellar shape versus radius and corner from a catalog of ellipses."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

RADIUS_EDGES = (0.0, 0.25, 0.45, 0.6, 0.75, 0.9, 1.0)


@dataclass(frozen=True)
class Star:
    """Zero-based pixel center, major/minor RMS axes in pixels and angle in radians."""

    x: float
    y: float
    major: float
    minor: float
    theta: float


@dataclass(frozen=True)
class Region:
    count: int
    equivalent_fwhm_px: float | None
    axis_ratio: float | None
    elongated_pct: float | None
    oriented: int
    radial_alignment: float | None
    angle_deg: float | None
    coherence: float | None


def summarize(
    shape: tuple[int, int],
    stars: Sequence[Star],
    *,
    orientation_ratio: float = 1.15,
    elongated_ratio: float = 1.25,
) -> dict[str, Region]:
    """Group fitted stars by normalized field radius, plus center and four corners.

    The angle runs from the positive x axis toward increasing row number.
    Use doubled angles because a major axis has no preferred end.
    """
    h, w = shape
    if min(h, w) < 2 or not (1 <= orientation_ratio <= elongated_ratio < np.inf):
        raise ValueError("Check image size and axis ratio thresholds")
    data = np.asarray(
        [(s.x, s.y, s.major, s.minor, s.theta) for s in stars], dtype=float
    ).reshape(-1, 5)
    x, y, major, minor, theta = data.T
    if not np.isfinite(data).all() or np.any((minor <= 0) | (major < minor)):
        raise ValueError("Expected finite measurements with major >= minor > 0")
    if np.any((x < 0) | (x > w - 1) | (y < 0) | (y > h - 1)):
        raise ValueError("Star outside the image")
    width = 2 * np.sqrt(np.log(2) * (major**2 + minor**2))
    ratio = major / minor
    cx, cy = (w - 1) / 2, (h - 1) / 2
    dx, dy = x - cx, y - cy
    radius = np.hypot(dx, dy) / np.hypot(cx, cy)
    radial = np.arctan2(dy, dx)

    def region(mask: np.ndarray) -> Region:
        count = int(mask.sum())
        if count == 0:
            return Region(0, None, None, None, 0, None, None, None)
        selected = mask & (ratio > orientation_ratio)
        oriented = int(selected.sum())
        alignment = angle = coherence = None
        if oriented >= 4:
            axis = np.exp(2j * theta[selected]).mean()
            coherence = float(abs(axis))
            if coherence > 1e-12:
                angle = float(np.degrees(np.angle(axis)) / 2)
            away = selected & (radius > 0)
            if away.sum() >= 4:
                alignment = float(np.cos(2 * (theta[away] - radial[away])).mean())
        return Region(
            count,
            float(np.median(width[mask])),
            float(np.median(ratio[mask])),
            float(100 * np.mean(ratio[mask] > elongated_ratio)),
            oriented,
            alignment,
            angle,
            coherence,
        )

    outer = radius > 0.75
    result = {
        "center": region(radius < 0.3),
        "top_left": region(outer & (dx < 0) & (dy < 0)),
        "top_right": region(outer & (dx >= 0) & (dy < 0)),
        "bottom_left": region(outer & (dx < 0) & (dy >= 0)),
        "bottom_right": region(outer & (dx >= 0) & (dy >= 0)),
    }
    for lower, upper in zip(RADIUS_EDGES[:-1], RADIUS_EDGES[1:], strict=True):
        inside = radius <= upper if upper == 1 else radius < upper
        result[f"radius_{lower:g}_{upper:g}"] = region((radius >= lower) & inside)
    return result
