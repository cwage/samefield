"""Compare two registered linear mono FITS images of the same field."""

import argparse
import json
from pathlib import Path

from samefield._arrays import FULL_SCALE
from samefield.fits import read_mono
from samefield.measurements.compare import compare
from samefield.review.report import write_review


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="samefield", description=__doc__)
    actions = parser.add_subparsers(required=True)
    pair = actions.add_parser("compare", help=__doc__, description=__doc__)
    pair.add_argument("reference", type=Path)
    pair.add_argument("candidate", type=Path)
    pair.add_argument(
        "--full-scale",
        type=float,
        default=FULL_SCALE,
        help="white level for both inputs after FITS scaling (default 65535, use 1 for normalized data)",
    )
    pair.add_argument(
        "-o",
        "--output",
        type=Path,
        help="new folder for matched PNGs, an offline blink viewer and metrics.json",
    )
    args = parser.parse_args(argv)
    try:
        if args.output is not None and args.output.exists():
            raise ValueError("Output folder already exists. Choose a new folder")
        a = read_mono(args.reference, full_scale=args.full_scale)
        b = read_mono(args.candidate, full_scale=args.full_scale)
        stats = compare(a, b)
        stats.update(
            width=a.shape[1],
            height=a.shape[0],
            input_full_scale=args.full_scale,
            difference_span_adu=5 * stats["reference_noise_adu"],
        )
        report = json.dumps(stats, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if args.output is not None:
            write_review(a, b, stats, args.output, report)
    except (ValueError, OSError) as exc:
        pair.error(str(exc))
    print(report, end="")
    return 0
