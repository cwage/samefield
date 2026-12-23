"""Check direct narrowband assignments and compare the same displayed midtones."""

import numpy as np
from numpy.typing import NDArray

from samefield._arrays import Array, Mask

MAPPINGS = {"SHO": ["SII", "Ha", "OIII"], "HOO": ["Ha", "OIII", "OIII"]}

TILE = 64
PERCENTILE = 99.7
RGB16 = NDArray[np.uint16]


def white_level(data: Array, plane: dict[str, float], full: Mask) -> tuple[float, int]:
    """Exclude incomplete blocks. Median within each tile resists point sources."""
    if full.shape != data.shape or not np.isfinite(data).all():
        raise ValueError("Invalid source data or coverage")
    h, w = (n // TILE for n in data.shape)
    shape = (h, TILE, w, TILE)
    crop = np.s_[: h * TILE, : w * TILE]
    use = full[crop].reshape(shape).all(axis=(1, 3))
    y, x = np.ogrid[: h * TILE, : w * TILE]
    sky = plane["base"] + x * plane["dx"] + y * plane["dy"]
    med = np.median((data[crop] - sky).reshape(shape), axis=(1, 3))[use]
    if not med.size:
        raise ValueError("No complete tiles")
    white = float(np.percentile(med, PERCENTILE))
    if not np.isfinite(white) or not white > plane["noise"] > 0:
        raise ValueError("No usable diffuse signal")
    return white, int(med.size)


def check_rgb(name: str, rgb: RGB16, planes: dict[str, RGB16]) -> None:
    """Compare each 16-bit component with the channel saved before recombination."""
    for i, band in enumerate(MAPPINGS[name]):
        if not np.array_equal(rgb[:, :, i], planes[band]):
            raise ValueError(f"Unexpected {name} channel {i} for {band}")


def check_shared(sho: Array, hoo: Array) -> None:
    """All common channels must agree in the floating point exports, even at stars."""
    if not np.array_equal(sho[1], hoo[0]):
        raise ValueError("Hα changed between SHO and HOO")
    if not np.array_equal(sho[2], hoo[1]) or not np.array_equal(sho[2], hoo[2]):
        raise ValueError("OIII changed between assignments")


def region(rgb: Array) -> dict[str, object]:
    """Compare displayed RGB and relative luminance in the same sRGB region."""
    values = rgb.reshape(-1, 3).astype(np.float64) / 255
    linear = np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)
    return {
        "median_rgb_255": (255 * np.median(values, axis=0)).tolist(),
        "median_relative_luminance": float(np.median(linear @ [0.2126, 0.7152, 0.0722])),
    }


def clipping(image: Array) -> dict[str, int]:
    return {
        "black": int((image.max(axis=2) == 0).sum()),
        "white": int((image.min(axis=2) == 255).sum()),
        "any_channel_at_max": int((image.max(axis=2) == 255).sum()),
    }


def limits(image: Array) -> dict[str, object]:
    return {
        **clipping(image),
        "any_channel_at_zero": int(np.count_nonzero(image.min(axis=2) == 0)),
        "zero_rgb": (image == 0).sum(axis=(0, 1)).tolist(),
        "maximum_rgb": (image == 255).sum(axis=(0, 1)).tolist(),
    }


def color_change(old: Array, preview: Array, new: Array, full: Mask) -> dict[str, object]:
    """Measure the two successive changes on one set of original midtones."""
    level = old.mean(axis=2)
    use = full & (level > 255 * 0.18) & (level < 255 * 0.70)
    for image in (old, preview, new):
        use &= image.max(axis=2) < 0.90 * 255
    if use.sum() < 100000:
        raise ValueError("Too few shared midtones")
    levels = [im[use].mean(axis=0, dtype=np.float64) for im in (old, preview, new)]
    rmb = [float(r - b) for r, _, b in levels]
    return {
        "pixels": int(use.sum()),
        "order": ["reference", "new_oxygen_only", "candidate"],
        "mean_rgb_255": [v.tolist() for v in levels],
        "mean_red_minus_blue_255": rmb,
        "change_oxygen_255": rmb[1] - rmb[0],
        "change_ha_sii_255": rmb[2] - rmb[1],
        "total_change_255": rmb[2] - rmb[0],
    }
