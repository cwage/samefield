"""Check RGB changes within a star selection and preserve linear luminance."""

import numpy as np

from samefield._arrays import Array
from samefield.rendering.star_mask import linearize

FLOOR, FRACTION = 0.004, 0.20
LUMA = [0.2126, 0.7152, 0.0722]


def luminance(rgb: Array) -> Array:
    """Relative display luminance of a channel-first, linear-light array."""
    return np.asarray(np.einsum("i,i...->...", np.asarray(LUMA, np.float32), rgb), np.float32)


def expected(rgb: Array, field: Array, mask: Array) -> Array:
    """Independent calculation in linear light. Alpha-composite neutral white over the gas."""
    lum, sky = luminance(rgb), luminance(field)
    rise = np.maximum(lum - sky, 0)
    alpha = rise / np.maximum(1 - sky, 1e-7)
    neutral = (1 - alpha) * field + alpha
    t = np.minimum(1, rise / (FLOOR + FRACTION * sky))
    w = mask * (3 * t**2 - 2 * t**3)
    return np.asarray(rgb * (1 - w) + neutral * w, np.float32)


def compare(before: Array, after: Array, field: Array, mask: Array) -> tuple[float, float, int]:
    """All samples. Reject any change outside support, including on the faintest stars."""
    if (
        before.shape != after.shape
        or before.shape != field.shape
        or before.shape[1:] != mask.shape
    ):
        raise ValueError("Mismatched fields")
    changed = (before != after).any(axis=0)
    if np.any(changed & (mask == 0)):
        raise ValueError("Changed pixels outside star selection")
    src, dst = linearize(before), linearize(after)
    error = float(np.max(abs(dst - expected(src, field, mask))))
    delta_y = float(np.max(abs(luminance(src) - luminance(dst))))
    if not (error <= 3e-6 and delta_y <= 1e-6):
        raise ValueError(f"Check transfer and luminance, {error=} {delta_y=}")
    return error, delta_y, int(changed.sum())
