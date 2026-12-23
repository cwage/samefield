"""Measure center and corner star shapes on an 8-bit display image."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import sep
from PIL import Image

from samefield.measurements.corners import Star, summarize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument(
        "--trim", type=int, help="ignore a dark outer border at or below this level"
    )
    parser.add_argument("--catalog", type=Path, help="new CSV in original image coordinates")
    parser.add_argument("--sigma", type=float, default=4.0, help="detection threshold")
    parser.add_argument("--min-peak", type=float, default=25, help="minimum peak above sky")
    parser.add_argument("--max-peak", type=float, default=235, help="maximum total peak")
    parser.add_argument(
        "--max-area", type=int, default=80, help="upper bound on footprint in pixels"
    )
    args = parser.parse_args()
    if not (
        0 < args.sigma < np.inf
        and 0 <= args.min_peak < args.max_peak <= 255
        and args.max_area > 4
    ):
        parser.error("check the detection limits")
    with Image.open(args.image) as original:
        if original.mode not in {"L", "RGB"}:
            parser.error("use a grayscale or RGB display image")
        image = np.asarray(original.convert("L"), dtype=np.float32)
    x0 = y0 = 0
    if args.trim is not None:
        if not 0 <= args.trim < 255:
            parser.error("trim must be between 0 and 254")
        rows = np.flatnonzero(image.max(axis=1) > args.trim)
        cols = np.flatnonzero(image.max(axis=0) > args.trim)
        if not rows.size or not cols.size:
            parser.error("no field above the trim level")
        x0, y0 = int(cols[0]), int(rows[0])
        image = np.ascontiguousarray(image[y0 : rows[-1] + 1, x0 : cols[-1] + 1])

    background = sep.Background(image, bw=32, bh=32, fw=3, fh=3)
    sky = background.back()
    objects = sep.extract(
        image - sky, args.sigma, err=background.globalrms, minarea=4, deblend_cont=0.005
    )
    stars = []
    peaks = []
    for obj in objects:
        peak = float(obj["peak"])
        total = peak + sky[obj["ypeak"], obj["xpeak"]]
        if (
            obj["flag"]
            or obj["npix"] >= args.max_area
            or peak <= args.min_peak
            or total >= args.max_peak
        ):
            continue
        stars.append(Star(*(float(obj[key]) for key in ("x", "y", "a", "b", "theta"))))
        peaks.append(peak)

    if not stars:
        parser.error("no clean unsaturated stars at these thresholds")
    h, w = image.shape
    regions = summarize((h, w), stars)
    report = {
        "measurement": "8-bit display image",
        "crop_xywh": [x0, y0, w, h],
        "detected": len(objects),
        "selected": len(stars),
        "sky_rms": float(background.globalrms),
        "limits": {
            "sigma": args.sigma,
            "min_peak": args.min_peak,
            "max_peak": args.max_peak,
            "max_area": args.max_area,
            "trim": args.trim,
        },
        "regions": {key: asdict(value) for key, value in regions.items()},
    }
    if args.catalog:
        with args.catalog.open("x", newline="", encoding="utf-8") as stream:
            table = csv.writer(stream)
            table.writerow(["x", "y", "major_px", "minor_px", "theta_rad", "peak_above_sky"])
            for star, peak in zip(stars, peaks, strict=True):
                table.writerow(
                    [star.x + x0, star.y + y0, star.major, star.minor, star.theta, peak]
                )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
