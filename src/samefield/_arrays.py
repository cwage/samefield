"""Shared numeric types and linear image validation."""

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float32]
Mask = NDArray[np.bool_]
Vector = NDArray[np.float64]
FULL_SCALE = 65535.0


def mono(pixels: np.ndarray) -> Array:
    """Require one finite image. Keep out-of-range samples for auditing."""
    if pixels.ndim != 2 or not pixels.size or pixels.dtype.kind not in "iuf":
        raise ValueError("Expected a nonempty, real, two-dimensional monochrome image")
    image = np.asarray(pixels, dtype=np.float32)
    if not np.isfinite(image).all():
        raise ValueError("Expected finite pixel values")
    return image


def blocks(a: Array, size: int) -> Array:
    h, w = a.shape
    if size <= 0 or h % size or w % size:
        raise ValueError("Image dimensions must be multiples of a positive block size")
    return a.reshape(h // size, size, w // size, size)
