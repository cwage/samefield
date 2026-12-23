"""Compare one directory of reference flats with one or more other flat sets."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from samefield._arrays import FULL_SCALE
from samefield.calibration.patterns import Pattern, compare_patterns, flat_pattern
from samefield.fits import read_mono


def panel(pattern: Pattern, label: str, limit: float) -> Image.Image:
    levels = np.clip(0.5 + pattern.residual / (2 * limit), 0, 1)
    tile = Image.fromarray(np.rint(255 * levels).astype(np.uint8))
    tile.thumbnail((560, 480), Image.Resampling.LANCZOS)
    result = Image.new("L", (max(160, tile.width), tile.height + 22))
    result.paste(tile, (0, 22))
    ImageDraw.Draw(result).text((4, 3), label, fill=255)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidates", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True, help="new results directory")
    parser.add_argument("--pedestal", type=float, default=0, help="offset in FITS counts")
    parser.add_argument("--full-scale", type=float, default=FULL_SCALE)
    parser.add_argument("--bin-size", type=int, default=4)
    parser.add_argument("--sigma", type=float, default=3, help="blur in binned pixels")
    parser.add_argument(
        "--border", type=int, default=0, help="omit this many binned edge pixels"
    )
    parser.add_argument("--limit", type=float, default=0.03, help="display range as a fraction")
    args = parser.parse_args()
    if not (0 < args.full_scale < np.inf and 0 < args.limit < np.inf):
        parser.error("full scale and display limit must be positive and finite")
    if args.output.exists():
        parser.error("choose a new output directory")

    tiles = []
    rows = []
    suffixes = (".fits", ".fit", ".fts", ".fits.gz", ".fit.gz", ".fts.gz")
    for index, folder in enumerate([args.reference, *args.candidates], start=1):
        files = sorted(
            p for p in folder.iterdir() if p.is_file() and p.name.lower().endswith(suffixes)
        )
        if not files:
            parser.error(f"no FITS files in set {index}")
        pattern = flat_pattern(
            (read_mono(path, full_scale=args.full_scale) for path in files),
            pedestal=args.pedestal * FULL_SCALE / args.full_scale,
            bin_size=args.bin_size,
            sigma=args.sigma,
        )
        if index == 1:
            reference = pattern
        stats = compare_patterns(reference, pattern, border=args.border)
        rows.append({"set": index, "frames": pattern.count, **asdict(stats)})
        value = "n/a" if stats.correlation is None else f"{stats.correlation:+.2f}"
        tiles.append(panel(pattern, f"Set {index}    r = {value}", args.limit))

    w, h = tiles[0].size
    columns = min(len(tiles), 3)
    sheet = Image.new("L", ((w + 6) * columns - 6, h * ((len(tiles) + columns - 1) // columns)))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((w + 6) * (i % columns), h * (i // columns)))
    report = {
        "sensor_shape": reference.shape,
        "bin_size": args.bin_size,
        "sigma_bins": args.sigma,
        "border_bins": args.border,
        "pedestal": args.pedestal,
        "full_scale": args.full_scale,
        "clip_fraction": 0.1,
        "display_limit": args.limit,
        "sets": rows,
    }
    text = json.dumps(report, allow_nan=False, indent=2)
    args.output.mkdir(parents=True)
    sheet.save(args.output / "patterns.png")
    (args.output / "patterns.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
