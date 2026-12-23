"""Shared display curves, crops, difference views and write-once PNGs."""

import io
from pathlib import Path

import numpy as np
from PIL import Image

from samefield._arrays import Array, blocks


def save_plate(canvas: Image.Image, path: Path) -> None:
    with io.BytesIO() as stream:
        canvas.save(stream, format="PNG")
        if path.exists():
            if path.read_bytes() != stream.getvalue():
                raise ValueError(f"Preserving a different plate at {path}")
        else:
            with path.open("xb") as output:
                output.write(stream.getbuffer())


def screen(a: Array, center: float, span: float) -> Image.Image:
    """Map a fixed symmetric fractional range to 8-bit gray for display only."""
    if not np.isfinite([center, span]).all() or min(center, span) <= 0:
        raise ValueError("Expected a positive center and fractional span")
    gray = (a / center - 1) * (127.5 / span) + 127.5
    return Image.fromarray(np.rint(np.clip(gray, 0, 255)).astype(np.uint8))


# One display curve for both flux-matched images. Exponential end sections
# join the asinh at equal value and slope without forcing all faint sky to black.
FLOOR, SOFT, TOP, KNEE = 0.16, 28.0, 4000.0, 0.91


def stretch(data: Array) -> Array:
    gain = (1 - FLOOR) / np.arcsinh(TOP / SOFT)
    value = FLOOR + gain * np.arcsinh(np.maximum(data, 0) / SOFT)
    value = np.where(
        data < 0, FLOOR * np.exp(np.minimum(data, 0) * gain / (SOFT * FLOOR)), value
    )
    value = np.where(
        value > KNEE, 1 - (1 - KNEE) * np.exp(-np.maximum(value - KNEE, 0) / (1 - KNEE)), value
    )
    return np.asarray(value, dtype=np.float32)


def gray(data: Array) -> Image.Image:
    return Image.fromarray(np.rint(255 * stretch(data)).astype(np.uint8))


def overview(data: Array) -> Image.Image:
    """Average 4 × 4 in linear light, trimming partial blocks around the center."""
    h, w = data.shape
    if min(h, w) < 4:
        raise ValueError("Expected at least one full block")
    y, x = (h % 4) // 2, (w % 4) // 2
    area = data[y : y + h // 4 * 4, x : x + w // 4 * 4]
    return gray(blocks(area, 4).mean(axis=(1, 3)))


def display_frame(data: Array, filename: Path) -> dict[str, int]:
    pixels = np.empty(data.shape, dtype=np.uint16)
    for j in range(0, len(data), 256):
        pixels[j : j + 256] = np.rint(65535 * stretch(data[j : j + 256])).astype(np.uint16)
    save_plate(Image.fromarray(pixels), filename)
    return {
        "pixels": int(pixels.size),
        "black_16bit": int((pixels == 0).sum()),
        "white_16bit": int((pixels == 65535).sum()),
    }


def tile(frame: Array, box: tuple[int, int, int, int]) -> Array:
    x, y, w, h = box
    region = frame[y : y + h, x : x + w]
    if x < 0 or y < 0 or min(w, h) <= 0 or region.shape != (h, w):
        raise ValueError("Native crop outside the image")
    return region


def residual_image(delta: Array, span: float) -> Image.Image:
    # Display signed changes around neutral gray. All clipping is confined to this diagnostic.
    if not (np.isfinite(span) and span > 0):
        raise ValueError("Expected positive difference range")
    return Image.fromarray(
        np.rint(np.clip(127.5 + delta * (127.5 / span), 0, 255)).astype(np.uint8)
    )


def colorize(values: Array, limit: float) -> Image.Image:
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("Expected a positive difference range")
    tones = np.array([[255, 183, 98], [26, 33, 45], [94, 234, 203]], dtype=np.float32)
    v = np.clip(values / limit, -1, 1)[:, :, None]
    rgb = tones[1] + np.abs(v) * (np.where(v < 0, tones[0], tones[2]) - tones[1])
    return Image.fromarray(np.rint(rgb).astype(np.uint8))


def window(a: Array, low: float, high: float, soft: float = 0) -> Image.Image:
    if not np.isfinite([low, high, soft]).all() or low >= high or soft < 0:
        raise ValueError("Expected a positive range and nonnegative softening")
    if soft:
        a = np.arcsinh(a / soft)
        low, high = np.arcsinh([low / soft, high / soft])
    values = np.clip((a - low) / (high - low), 0, 1)
    return Image.fromarray(np.rint(255 * values).astype(np.uint8))
