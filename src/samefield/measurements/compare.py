"""Measure matched stellar widths, positions and faint-sky noise on two linear stacks."""

import math

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter

from samefield._arrays import FULL_SCALE, Array, mono
from samefield.measurements.skyfit import mad

Y, X = np.mgrid[-12:13, -12:13]
R2 = X**2 + Y**2
STAR = R2 <= 7**2
SKY = (R2 >= 9**2) & (R2 <= 12**2)
XY = np.column_stack((X[STAR], Y[STAR]))
# Wide stars need a long profile. Measure out to the inner sky annulus.
RADIUS = np.arange(0, 9.01, 0.10)
ANGLE = np.arange(24) * (2 * np.pi / 24)
DX = np.outer(RADIUS, np.cos(ANGLE))
DY = np.outer(RADIUS, np.sin(ANGLE))


def fwhm(stamp: Array, x: float, y: float) -> float:
    """Full width at half peak of a sky-subtracted radial profile in pixels."""
    samples = map_coordinates(stamp, (12 + y + DY, 12 + x + DX), order=3)
    profile = np.mean(samples, axis=1)
    half = profile[0] * 0.5
    below = np.flatnonzero(profile < half)
    if not len(below) or below[0] == 0:
        return float("nan")
    i = below[0]
    delta = (profile[i - 1] - half) / (profile[i - 1] - profile[i])
    return float(2 * (RADIUS[i - 1] + 0.10 * delta))


def block_noise(
    old: Array, new: Array, sky: NDArray[np.bool_], *, new_gain: Array | None = None
) -> tuple[int, float, float]:
    """Scatter in 4x4 means using adjacent triplets from the same faint sky.

    A center block minus the average of its neighbors cancels a local slope.
    Divide by sqrt(1.5) for the equivalent scatter of independent blocks.
    The ratio between stacks is independent of this convention.
    """
    if old.ndim != 2 or old.shape != new.shape or old.shape != sky.shape:
        raise ValueError("Images and sky mask must share a two-dimensional grid")
    rows, cols = old.shape[0] // 4, old.shape[1] // 4
    shape = (rows, 4, cols, 4)
    region = np.s_[: rows * 4, : cols * 4]
    use = np.asarray(sky[region].reshape(shape).all(axis=(1, 3)), dtype=bool)
    keep = use[:, :-2] & use[:, 1:-1] & use[:, 2:]
    count = int(keep.sum())
    if count < 100:
        raise ValueError("Too little shared sky to compare block noise")

    def scatter(data: Array, gain: Array | None = None) -> float:
        avg = data[region].reshape(shape).mean(axis=(1, 3))
        contrast = avg[:, 1:-1] - 0.5 * (avg[:, :-2] + avg[:, 2:])
        sample = contrast[keep]
        if gain is not None:
            # Work on residuals only. Scaling the image before differencing
            # would introduce artificial edges at the boundaries of tiles.
            if gain.shape != data.shape or not np.isfinite(gain).all() or gain.min() <= 0:
                raise ValueError("Invalid local stellar scale")
            sample = sample / gain[2 : rows * 4 : 4, 6 : (cols - 1) * 4 : 4][keep]
        return mad(sample) / math.sqrt(1.5)

    return count, scatter(old), scatter(new, new_gain)


def compare(reference: Array, candidate: Array) -> dict[str, float]:
    """Compare registered, linear mono images in 16-bit equivalent counts.

    The first image sets the flux scale. The returned scale multiplies the second
    image, while width changes are candidate minus reference in pixels.
    """
    old, new = mono(reference), mono(candidate)
    if old.shape != new.shape:
        raise ValueError("Images must share the same shape and registration")
    # Use the same isolated, unsaturated local peaks and sky annuli for both.
    candidates = (old == maximum_filter(old, 25)) & (old > 3000) & (old < 26000)
    # Reject plateaus such as a constant pedestal or padded border.
    candidates[1:, :] &= old[1:, :] != old[:-1, :]
    candidates[:-1, :] &= old[1:, :] != old[:-1, :]
    candidates[:, 1:] &= old[:, 1:] != old[:, :-1]
    candidates[:, :-1] &= old[:, 1:] != old[:, :-1]
    candidates[:16] = candidates[-16:] = False
    candidates[:, :16] = candidates[:, -16:] = False
    stars = []
    for y, x in zip(*np.nonzero(candidates), strict=True):
        box = np.s_[y - 12 : y + 13, x - 12 : x + 13]
        pair = np.stack([old[box], new[box]])
        if np.max(pair[1]) >= 40000:
            continue
        pair -= np.median(pair[:, SKY], axis=1)[:, None, None]
        if np.any(pair[:, ~STAR].max(axis=1) > 0.25 * pair[:, 12, 12]):
            continue
        flux = pair[:, STAR].sum(axis=1)
        if np.any(flux <= 0):
            continue
        centers = pair[:, STAR] @ XY / flux[:, None]
        if np.any(np.abs(centers) > 2):
            continue
        offset = np.linalg.norm(centers[1] - centers[0])
        widths = [fwhm(pair[i], *centers[i]) for i in (0, 1)]
        if all(1 < w < 8 for w in widths):
            stars.append((flux[0] / flux[1], offset, *widths))
    if len(stars) < 60:
        raise ValueError(
            f"Only {len(stars)} stars in common (need 60). "
            "Check registration, orientation and full scale"
        )
    sample = np.asarray(stars, dtype=np.float64)
    scale, delta, width_old, width_new = np.median(sample, axis=0)
    if delta > 0.75:
        raise ValueError(f"Unexpected centroid offset {delta} pixels")
    smooth = gaussian_filter(old, 4)
    valid = smooth <= np.percentile(smooth, 30)
    valid[:16] = valid[-16:] = False
    valid[:, :16] = valid[:, -16:] = False
    if not valid.any():
        raise ValueError("No faint reference sky away from the image edges")
    rms_old = mad((old - smooth)[valid])
    smooth_new = gaussian_filter(new, 4)
    rms_new = float(scale) * mad((new - smooth_new)[valid])
    # Require a faint background in BOTH images for the second measure.
    shared = valid & (smooth_new <= np.percentile(smooth_new, 30))
    n_blocks, blocks_old, blocks_new = block_noise(old, new, shared)
    blocks_new *= float(scale)
    if rms_old <= 0 or blocks_old <= 0:
        raise ValueError("Cannot measure a noise ratio with zero reference scatter")
    reference_sky = float(np.median(old[shared]))
    candidate_sky = float(np.median(new[shared]))
    # The median of paired changes need not equal the change of the medians.
    # Report both and show how consistent the direction is across matched stars.
    paired_change = sample[:, 3] - sample[:, 2]
    return {
        "matched_stars": len(stars),
        "median_offset_px": float(delta),
        "p95_offset_px": float(np.percentile(sample[:, 1], 95)),
        "flux_scale": float(scale),
        "reference_fwhm_px": float(width_old),
        "candidate_fwhm_px": float(width_new),
        "paired_fwhm_change_px": float(np.median(paired_change)),
        "candidate_narrower_fraction": float(np.mean(paired_change < 0)),
        "reference_sky_adu": reference_sky,
        "candidate_sky_adu": candidate_sky,
        "shared_sky_pixels": int(shared.sum()),
        "reference_at_or_below_black": int(np.count_nonzero(old <= 0)),
        "candidate_at_or_below_black": int(np.count_nonzero(new <= 0)),
        "reference_at_or_above_white": int(np.count_nonzero(old >= FULL_SCALE)),
        "candidate_at_or_above_white": int(np.count_nonzero(new >= FULL_SCALE)),
        "reference_zero_pixels": int(np.count_nonzero(old == 0)),
        "candidate_zero_pixels": int(np.count_nonzero(new == 0)),
        "reference_range_adu_min": float(old.min()),
        "reference_range_adu_max": float(old.max()),
        "candidate_range_adu_min": float(new.min()),
        "candidate_range_adu_max": float(new.max()),
        "sky_pixels": int(valid.sum()),
        "reference_noise_adu": rms_old,
        "candidate_noise_matched_adu": rms_new,
        "noise_ratio": rms_new / rms_old,
        "sky_block_triples": n_blocks,
        "reference_block_noise_adu": blocks_old,
        "candidate_block_noise_matched_adu": blocks_new,
        "block_noise_ratio": blocks_new / blocks_old,
    }
