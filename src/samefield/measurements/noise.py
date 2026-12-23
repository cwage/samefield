"""Compare noise using shared or frozen sky masks and independently measured gains."""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from samefield._arrays import Array, Mask
from samefield.measurements.compare import block_noise
from samefield.measurements.profiles import Match
from samefield.measurements.skyfit import mad


def faint_mask(a: Array, b: Array, good: Mask, quantile: int) -> Mask:
    """Intersect the faint tails of two smoothed images inside the common crop."""
    if a.ndim != 2 or a.shape != b.shape or a.shape != good.shape:
        raise ValueError("Expected a common grid and mask")
    inside = good.copy()
    inside[:16] = inside[-16:] = False
    inside[:, :16] = inside[:, -16:] = False
    if not inside.any():
        raise ValueError("No shared interior pixels")
    return np.asarray(
        inside
        & (a <= np.percentile(a[inside], quantile))
        & (b <= np.percentile(b[inside], quantile)),
        dtype=bool,
    )


def sky_sample(
    old: Array,
    new: Array,
    good: Mask,
    scale: float,
    quantile: int = 30,
    *,
    mask_source: Array | None = None,
) -> dict[str, float]:
    """Use shared faint pixels at both scales. A third image can freeze an earlier mask."""
    a, b = gaussian_filter(old, 4), gaussian_filter(new, 4)
    selection = b if mask_source is None else gaussian_filter(mask_source, 4)
    valid = faint_mask(a, selection, good, quantile)
    if valid.sum() < 10000:
        raise ValueError("Insufficient common faint sky")
    old_noise = mad(old[valid] - a[valid])
    new_noise = scale * mad(new[valid] - b[valid])
    count, blocks_old, blocks_new = block_noise(old, new, valid)
    if min(old_noise, new_noise, blocks_old, blocks_new) <= 0:
        raise ValueError("Unexpected noise statistics")
    return {
        "faint_percentile": quantile,
        "native_pixels": int(valid.sum()),
        "median_old": float(np.median(old[valid])),
        "median_new": float(np.median(new[valid])),
        "native_old": old_noise,
        "native_new": new_noise,
        "native_ratio": new_noise / old_noise,
        "triplets": count,
        "blocks_old": blocks_old,
        "blocks_new": scale * blocks_new,
        "blocks_ratio": scale * blocks_new / blocks_old,
    }


def match(data: Array, scale: float, sky: dict[str, float]) -> Array:
    if scale <= 0 or not np.isfinite([scale, sky["median_old"], sky["median_new"]]).all():
        raise ValueError("Bad flux normalization")
    return np.asarray((data - sky["median_new"]) * scale + sky["median_old"], dtype=np.float32)


def local_check(
    a: Array, b: Array, good: Mask, pairs: list[Match], scale: float
) -> dict[str, object]:
    """Does a change in noise follow the local brightness of stars?

    Divide only the already measured residuals by the local gain. The gain
    map never rescales an image.
    """
    if len(pairs) < 16:
        raise ValueError("Local noise checks need at least 16 matched stars")
    low_a, low_b = gaussian_filter(a, 4), gaussian_filter(b, 4)
    valid = faint_mask(low_a, low_b, good, 30)
    if not valid.any():
        raise ValueError("No common sky for local checks")
    hp_a = (a - low_a)[valid]
    hp_b = (b - low_b)[valid] * scale
    noise_a = mad(hp_a)
    if noise_a <= 0:
        raise ValueError("Zero reference scatter")
    h, w = a.shape
    tile = 64
    y, x = np.mgrid[0:h:tile, 0:w:tile]
    centers = np.column_stack(
        [
            (grid.ravel() + np.minimum(grid.ravel() + tile, edge) - 1) / 2
            for grid, edge in ((x, w), (y, h))
        ]
    )
    tree = cKDTree([(s.x, s.y) for s in pairs])
    dist, near = tree.query(centers, k=16)
    gains = np.array([scale * s.new.flux14 / s.old.flux14 for s in pairs])
    checks = {}
    for k in (4, 8, 16):
        grid = np.median(gains[near[:, :k]], axis=1).reshape(y.shape).astype(np.float32)
        gain = grid.repeat(tile, axis=0).repeat(tile, axis=1)[:h, :w]
        triplets, old4, new4 = block_noise(a, b, valid, new_gain=gain)
        if old4 <= 0:
            raise ValueError("Zero reference block scatter")
        local = gain[valid]
        checks[k] = {
            "median_max_radius_px": float(np.median(dist[:, k - 1])),
            "gain_p10_p50_p90": np.percentile(local, [10, 50, 90]).tolist(),
            "native_ratio": mad(hp_b / local) / noise_a,
            "blocks_ratio": new4 * scale / old4,
            "triplets": triplets,
        }
    return {
        "pixels": int(valid.sum()),
        "tile_size": tile,
        "aperture_radius": 14,
        "neighbors": checks,
    }


def apply_scale(data: Array, sky: float, gain: float) -> Array:
    return np.asarray((data - np.float32(sky)) * np.float32(gain), dtype=np.float32)
