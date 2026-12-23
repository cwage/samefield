"""Detailed stellar profiles with elliptical Gaussian cores and aperture checks."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.optimize import least_squares

from samefield._arrays import Array, Mask, Vector
from samefield.measurements.compare import fwhm
from samefield.measurements.skyfit import mad

Y, X = np.mgrid[-24:25, -24:25]
R2 = X * X + Y * Y
BACKGROUND = (R2 >= 19**2) & (R2 <= 24**2)
NEIGHBOR = (R2 >= 11**2) & (R2 <= 18**2)
CORE = R2 <= 9**2
DX, DY = X[CORE], Y[CORE]
APERTURES = (12, 14, 16)


@dataclass(frozen=True)
class Profile:
    x: float
    y: float
    fwhm: float
    eccentricity: float
    residual: float
    flux12: float
    flux14: float
    flux16: float


def profile(stamp: Array, *, max_nfev: int = 60) -> Profile | None:
    """Fit an elliptical Gaussian core for the center and major/minor axis ratio.
    Measure FWHM directly on the radial profile with `measurements.compare.fwhm`.
    """
    if stamp.shape != (49, 49) or not np.isfinite(stamp).all():
        raise ValueError("Expected a finite 49 by 49 stamp")
    data = stamp - np.median(stamp[BACKGROUND])
    peak = float(np.max(data[23:26, 23:26]))
    if (
        peak <= 0
        or peak < 25 * mad(data[BACKGROUND])
        or np.max(stamp[CORE]) >= 50000
        or np.max(data[NEIGHBOR]) > peak * 0.15
    ):
        return None
    signal = np.asarray(data[CORE] / peak, dtype=np.float64)

    def error(par: Vector) -> Vector:
        x, y, a, b, rho, height, base = par
        u = (DX - x) / a
        v = (DY - y) / b
        distance = (u * u + v * v - 2 * rho * u * v) / (1 - rho * rho)
        return np.asarray(base + height * np.exp(-0.5 * distance) - signal, dtype=np.float64)

    fit = least_squares(
        error,
        [0, 0, 2.3, 2.3, 0, 1, 0],
        bounds=([-2, -2, 0.6, 0.6, -0.85, 0.5, -0.1], [2, 2, 7, 7, 0.85, 2, 0.1]),
        loss="soft_l1",
        f_scale=0.03,
        max_nfev=max_nfev,
    )
    residual = float(np.sqrt(np.mean(fit.fun**2)))
    if not fit.success or residual > 0.08 or np.any(fit.active_mask):
        return None
    x, y, a, b, rho = fit.x[:5]
    eig = np.linalg.eigvalsh([[a * a, rho * a * b], [rho * a * b, b * b]])
    ecc = float(np.sqrt(max(0, 1 - eig[0] / eig[1])))
    width = fwhm(np.asarray(data[12:37, 12:37], dtype=np.float32), x, y)
    flux = [float(np.sum(data[R2 <= r * r], dtype=np.float64)) for r in APERTURES]
    if not (np.isfinite(width) and width > 0 and min(flux) > 0):
        return None
    return Profile(float(x), float(y), float(width), ecc, residual, *flux)


@dataclass(frozen=True)
class Match:
    x: int
    y: int
    old: Profile
    new: Profile

    @property
    def offset(self) -> float:
        return float(np.hypot(self.new.x - self.old.x, self.new.y - self.old.y))


def matched_stars(old: Array, new: Array, good: Mask) -> list[Match]:
    """Choose stars before any display stretch, without sorting on measured widths."""
    if old.ndim != 2 or old.shape != new.shape or old.shape != good.shape:
        raise ValueError("Expected a common grid and mask")
    candidates = (old == maximum_filter(old, 41)) & (old > 2000) & (old < 26000)
    candidates[:25] = candidates[-25:] = False
    candidates[:, :25] = candidates[:, -25:] = False
    stars = []
    for y, x in zip(*np.nonzero(candidates), strict=True):
        region = np.s_[y - 24 : y + 25, x - 24 : x + 25]
        if not good[region].all():
            continue
        a = profile(old[region])
        if a is None:
            continue
        b = profile(new[region])
        if b is not None:
            stars.append(Match(int(x), int(y), a, b))
    if len(stars) < 50 or np.median([s.offset for s in stars]) > 0.75:
        raise ValueError(f"Check registration and photometry ({len(stars)} pairs)")
    return stars


def percentiles(values: list[float]) -> list[float]:
    return [float(v) for v in np.percentile(values, [0, 10, 50, 90, 100])]


def star_summary(
    stars: list[Match], *, labels: tuple[str, str] = ("reference", "candidate")
) -> tuple[float, dict[str, object]]:
    if not stars:
        raise ValueError("Expected one or more matched stars")
    ratios = [s.old.flux14 / s.new.flux14 for s in stars]
    factor = float(np.median(ratios))
    aperture_check = {
        r: float(
            np.median([getattr(s.old, f"flux{r}") / getattr(s.new, f"flux{r}") for s in stars])
        )
        for r in APERTURES
    }
    widths = np.asarray([(s.old.fwhm, s.new.fwhm) for s in stars])
    table: dict[str, object] = {
        "matched": len(stars),
        "percentiles": [0, 10, 50, 90, 100],
        "flux_reference": labels[0],
        "flux_aperture_px": 14,
        f"scale_{labels[1]}_to_{labels[0]}": factor,
        "scale_by_aperture": aperture_check,
        "scale_percentiles": percentiles(ratios),
        "offset_px": percentiles([s.offset for s in stars]),
        "old_fwhm_px": percentiles([s.old.fwhm for s in stars]),
        "new_fwhm_px": percentiles([s.new.fwhm for s in stars]),
        "old_eccentricity": percentiles([s.old.eccentricity for s in stars]),
        "new_eccentricity": percentiles([s.new.eccentricity for s in stars]),
        "fraction_narrower": float(np.mean(widths[:, 1] < widths[:, 0])),
        "median_width_ratio": float(np.median(widths[:, 1] / widths[:, 0])),
    }
    return factor, table


def wing_pct(stamp: Array, x: float, y: float) -> float:
    """Fraction of aperture flux between 5 and 12 px, at the same center on both images."""
    radii = (X - x) ** 2 + (Y - y) ** 2
    signal = stamp - np.median(stamp[BACKGROUND])
    total = float(signal[radii <= 14**2].sum(dtype=float))
    if total <= 0:
        raise ValueError("No stellar flux in aperture")
    return 100 * float(signal[(radii > 5**2) & (radii <= 12**2)].sum(dtype=float)) / total
