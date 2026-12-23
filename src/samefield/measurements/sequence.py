"""Relative stellar flux on a common set of apertures across a sequence of lights."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

from samefield._arrays import Array, Vector, mono
from samefield.measurements.profiles import X, Y, profile
from samefield.measurements.skyfit import mad

MIN_STARS = 10


@dataclass(frozen=True)
class Measurement:
    stars: int
    fwhm: float | None
    elongation: float | None
    sky: float
    matches: int
    apertures: int
    flipped: bool | None
    p16: float | None
    ratio: float | None
    p84: float | None


def _catalog(image: Array, limit: int) -> tuple[Vector, float | None, float | None]:
    """Bright, isolated centroids and the field's median width and axis ratio."""
    h, w = image.shape
    if min(h, w) < 49:
        raise ValueError("Each stellar stamp needs 49 pixels along both axes")
    sample = image[::7, ::7]
    floor = float(np.median(sample)) + max(1.0, 6 * mad(sample))
    peaks = (image > floor) & (image < 50000) & (image == maximum_filter(image, 21))
    peaks[:24] = peaks[-24:] = False
    peaks[:, :24] = peaks[:, -24:] = False
    ys, xs = np.nonzero(peaks)
    coordinates = []
    widths = []
    elongations = []
    for i in np.argsort(image[ys, xs])[::-1][: limit * 5]:
        x, y = int(xs[i]), int(ys[i])
        fit = profile(image[y - 24 : y + 25, x - 24 : x + 25])
        if fit is None or not 1.8 < fit.fwhm < 9:
            continue
        elongation = 1 / np.sqrt(1 - fit.eccentricity**2)
        widths.append(fit.fwhm)
        elongations.append(elongation)
        if elongation < 2.1:
            coordinates.append((x + fit.x, y + fit.y))
            if len(coordinates) >= limit:
                break
    xy = np.asarray(coordinates, dtype=float).reshape(-1, 2)
    return (
        xy,
        float(np.median(widths)) if widths else None,
        float(np.median(elongations)) if elongations else None,
    )


def _aligned(ref: Vector, observed: Vector, sign: int) -> tuple[int, Vector] | None:
    """Vote for a shift, then fit an affine map on mutual nearest neighbours."""
    if min(len(ref), len(observed)) < MIN_STARS:
        return None
    shifts = (observed[:100, None] - sign * ref[None, :100]).reshape(-1, 2)
    votes = cKDTree(shifts).query_ball_point(shifts, r=8, return_length=True)
    predicted = sign * ref + shifts[votes.argmax()]
    target = cKDTree(observed)
    base = np.column_stack((ref, np.ones(len(ref))))
    for radius in (16, 6, 2.5, 1.8):
        distance, indices = target.query(predicted)
        reverse = cKDTree(predicted).query(observed)[1]
        ok = (distance < radius) & (reverse[indices] == np.arange(len(ref)))
        if ok.sum() < MIN_STARS:
            return None
        fit, _, rank, _ = np.linalg.lstsq(base[ok], observed[indices[ok]], rcond=None)
        if rank != 3:
            return None
        predicted = base @ fit
    # The same rig should preserve pixel scale even after a pier flip.
    linear = fit[:2]
    if (
        np.linalg.det(linear) <= 0
        or sign * np.trace(linear) <= 0
        or np.max(np.abs(np.linalg.svd(linear, compute_uv=False) - 1)) > 0.01
    ):
        return None
    return int(ok.sum()), predicted


def _apertures(image: Array, positions: Vector) -> tuple[Vector, Vector]:
    """Sky-subtracted counts and estimated sky noise inside 10 px apertures."""
    h, w = image.shape
    counts = np.full(len(positions), np.nan)
    noise = np.full(len(positions), np.nan)
    for i, (x, y) in enumerate(positions):
        ix, iy = round(x), round(y)
        if not (24 <= ix < w - 24 and 24 <= iy < h - 24):
            continue
        patch = image[iy - 24 : iy + 25, ix - 24 : ix + 25].astype(float)
        radius2 = (X + ix - x) ** 2 + (Y + iy - y) ** 2
        sky = patch[(radius2 >= 15**2) & (radius2 <= 24**2)]
        core = patch[radius2 <= 10**2]
        if core.max() >= 60000:
            continue
        counts[i] = (core - np.median(sky)).sum()
        noise[i] = max(1.0, mad(sky)) * np.sqrt(core.size)
    return counts, noise


class FluxReference:
    """Measure like-for-like linear lights in 16-bit equivalent counts.

    Use identical camera settings, scale and filter. Positions and brightness
    cuts come from the reference. Candidate detections determine alignment only.
    """

    def __init__(self, image: Array, *, limit: int = 200) -> None:
        if not isinstance(limit, int) or limit < MIN_STARS:
            raise ValueError(f"Select at least {MIN_STARS} stars")
        data = mono(image)
        xy, _, _ = _catalog(data, limit)
        counts, noise = _apertures(data, xy)
        good = counts > 20 * noise
        if good.sum() < MIN_STARS:
            raise ValueError(f"Need at least {MIN_STARS} bright, isolated reference stars")
        self._xy = xy[good]
        self._counts = counts[good]
        self.shape = data.shape
        self.limit = limit

    def measure(self, image: Array) -> Measurement:
        """Return candidate/reference flux, or absent ratios on an unreliable match."""
        data = mono(image)
        if data.shape != self.shape:
            raise ValueError("Frame dimensions differ from the reference")
        xy, width, elongation = _catalog(data, self.limit)
        sky = float(np.median(data[::7, ::7]))
        fits = []
        for sign in (1, -1):
            match = _aligned(self._xy, xy, sign)
            if match is not None:
                matches, positions = match
                fits.append((matches, sign == -1, positions))
        # Equal support for both orientations leaves the flux assignment ambiguous.
        if not fits or (len(fits) == 2 and fits[0][0] == fits[1][0]):
            return Measurement(len(xy), width, elongation, sky, 0, 0, None, None, None, None)
        matches, flipped, positions = max(fits, key=lambda item: item[0])
        counts, _ = _apertures(data, positions)
        valid = np.isfinite(counts)
        ratios = counts[valid] / self._counts[valid]
        low = median = high = None
        if len(ratios) >= MIN_STARS:
            low, median, high = map(float, np.percentile(ratios, (16, 50, 84)))
        return Measurement(
            len(xy), width, elongation, sky, matches, len(ratios), flipped, low, median, high
        )
