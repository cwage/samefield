"""Verify a calibrated pair and measure tilt across the side strips."""

from typing import TypedDict

import numpy as np

from samefield._arrays import Array


def verify_pair(raw: Array, dark: Array, response: Array, sub: Array, corrected: Array) -> None:
    """Check the exact subtraction and division convention with a 0.1 response floor."""
    if any(frame.shape != raw.shape for frame in (dark, response, sub, corrected)):
        raise ValueError("Expected a common sensor geometry")
    if not np.array_equal(sub, raw - dark):
        raise ValueError("Dark subtraction or sensor order differs")
    if not np.array_equal(corrected, sub / np.where(response > 0.1, response, 1)):
        raise ValueError("Flat correction or guard differs")


class Profile(TypedDict):
    levels: list[float]
    slope_pct: float
    residual_rms_pct: float


def profile(a: Array, width: int, band: int = 160) -> Profile:
    """Fit a line through pooled side medians. Fitting never changes the lights."""
    if width <= 0 or 2 * width > a.shape[1]:
        raise ValueError("Invalid edge strips")
    return fit_strip(np.concatenate((a[:, :width], a[:, -width:]), axis=1), band)


def fit_strip(strips: Array, band: int) -> Profile:
    h, w = strips.shape
    if not w or band <= 0 or h % band or h < 3 * band:
        raise ValueError("Invalid band height")
    levels = np.median(strips.reshape(h // band, -1), axis=1).astype(float)
    if not np.isfinite(levels).all() or min(levels) <= 0:
        raise ValueError("Nonpositive or nonfinite strip medians")
    y = (np.arange(len(levels)) + 0.5) / len(levels) - 0.5
    slope, center = np.polyfit(y, levels, 1)
    residual = levels - (center + slope * y)
    return {
        "levels": levels.tolist(),
        "slope_pct": float(100 * slope / center),
        "residual_rms_pct": float(100 * np.sqrt(np.mean(residual**2)) / center),
    }
