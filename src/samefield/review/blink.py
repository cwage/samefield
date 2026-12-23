"""Generate a stand-alone HTML comparison with embedded matched PNGs."""

import base64
import io
from pathlib import Path

from PIL import Image


def measurements(stats: dict[str, float]) -> str:
    rows: list[str] = []

    def row(name: str, a: str, b: str, delta: str) -> None:
        rows.append(
            f'<tr><th scope="row">{name}</th><td>{a}</td><td>{b}</td><td>{delta}</td></tr>'
        )

    def relative(name: str, a: float, b: float) -> None:
        row(name, f"{a:.3f}", f"{b:.3f}", f"{100 * (b / a - 1):+.2f}%")

    relative("Median FWHM (px)", stats["reference_fwhm_px"], stats["candidate_fwhm_px"])
    relative("Pixel noise", stats["reference_noise_adu"], stats["candidate_noise_matched_adu"])
    relative(
        "Noise in 4 × 4 means",
        stats["reference_block_noise_adu"],
        stats["candidate_block_noise_matched_adu"],
    )
    return "\n".join(rows)


def blink(
    views: dict[str, tuple[Image.Image, Image.Image]], stats: dict[str, float], dest: Path
) -> None:
    """No network, scripts or external data. Embed the same lossless pixels as the PNG sheets."""
    content = []
    for key in ("field", "crop"):
        images = views[key]
        w, h = images[0].size
        content.append(f'<figure class="{key}" style="--w:{w}px;--fit:{76 * w / h:.2f}vh">')
        for image, cls, label in zip(
            images, ("first", "second"), ("reference", "candidate"), strict=True
        ):
            with io.BytesIO() as b:
                image.save(b, format="PNG")
                png = base64.b64encode(b.getvalue()).decode("ascii")
            content.append(
                f'<img class="{cls}" width="{w}" height="{h}" alt="{key}, {label}" src="data:image/png;base64,{png}">'
            )
        content.append("</figure>")
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    if template.count("<!--PAIRS-->") != 1 or template.count("<!--NUMBERS-->") != 1:
        raise ValueError("Missing template slot")
    html = template.replace("<!--PAIRS-->", "\n".join(content))
    html = html.replace("<!--NUMBERS-->", measurements(stats))
    summary = (
        f"Matched {stats['matched_stars']:,} stars. "
        f"Median centroid separation {stats['median_offset_px']:.3f} px. "
        f"Candidate flux multiplier {stats['flux_scale']:.4f}."
    )
    html = html.replace("<!--SUMMARY-->", summary)
    path = dest / "blink.html"
    if path.exists():
        if path.read_text(encoding="utf-8") != html:
            raise ValueError(f"Preserving a different viewer in {path}")
    else:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(html)
