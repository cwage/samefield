"""Make a matched overview, a native crop, a signed residual and a blink view."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from samefield._arrays import Array
from samefield.measurements.noise import apply_scale
from samefield.rendering.plates import (
    display_frame,
    gray,
    overview,
    residual_image,
    save_plate,
    tile,
)
from samefield.review.blink import blink


def sheet(views: dict[str, tuple[Image.Image, Image.Image]]) -> Image.Image:
    """Put the same two views side by side, with the reference on the left."""
    gap = 16
    field, crop = views["field"], views["crop"]
    width = max(field[0].width, crop[0].width, 180)
    height = field[0].height + crop[0].height + 116
    canvas = Image.new("RGB", (2 * width + 3 * gap, height), "#0c1017")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=16)
    for i, (label, color) in enumerate((("Reference", "#79e1c9"), ("Candidate", "#ffc67a"))):
        x = gap + i * (width + gap)
        for pair, title, y in ((field, "4 x 4", 16), (crop, "1:1", 68 + field[0].height)):
            draw.text((x, y), f"{label}   /   {title}", fill=color, font=font)
            canvas.paste(pair[i], (x + (width - pair[i].width) // 2, y + 30))
    return canvas


def write_review(
    reference: Array,
    candidate: Array,
    stats: dict[str, float],
    dest: Path,
    report: str,
) -> None:
    """Create a new folder. Leave every previous report and the input arrays untouched."""
    dest.mkdir(parents=True, exist_ok=False)
    a = apply_scale(reference, stats["reference_sky_adu"], 1)
    b = apply_scale(candidate, stats["candidate_sky_adu"], stats["flux_scale"])
    h, w = a.shape
    cw = min(w, 960, max(w // 4, 360))
    ch = min(h, cw * 5 // 8)
    box = ((w - cw) // 2, (h - ch) // 2, cw, ch)
    views = {
        "field": (overview(a), overview(b)),
        "crop": (gray(tile(a, box)), gray(tile(b, box))),
    }
    save_plate(sheet(views), dest / "comparison.png")
    display_frame(a, dest / "reference.png")
    display_frame(b, dest / "candidate.png")
    save_plate(residual_image(b - a, stats["difference_span_adu"]), dest / "difference.png")
    blink(views, stats, dest)
    with (dest / "metrics.json").open("x", encoding="utf-8") as stream:
        stream.write(report)
