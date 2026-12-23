"""Measure relative stellar flux across a like-for-like sequence of linear lights."""

import argparse
import csv
import sys
from pathlib import Path

from astropy.io import fits

from samefield._arrays import FULL_SCALE
from samefield.fits import read_mono
from samefield.measurements.sequence import FluxReference

SETTINGS = ("EXPTIME", "GAIN", "OFFSET", "FILTER")
COLUMNS = (
    "name",
    "utc_start",
    "pier",
    "stars",
    "fwhm",
    "elongation",
    "sky",
    "matches",
    "apertures",
    "p16",
    "ratio",
    "p84",
    "reference",
    "flipped",
)


def header(path: Path) -> fits.Header:
    with path.open("rb") as stream:
        info = fits.getheader(stream)
    for key in SETTINGS:
        if info.get(key) is None or not str(info[key]).strip():
            raise ValueError(f"missing {key} in a FITS header")
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("lights", nargs="+", type=Path)
    parser.add_argument("--full-scale", type=float, default=FULL_SCALE)
    parser.add_argument("--limit", type=int, default=200, help="maximum alignment stars")
    parser.add_argument(
        "--include-identifiers",
        action="store_true",
        help="include file names, DATE-OBS and PIERSIDE in the TSV",
    )
    parser.add_argument("--no-header", action="store_true")
    args = parser.parse_args()
    try:
        ref_header = header(args.reference)
        reference = FluxReference(
            read_mono(args.reference, full_scale=args.full_scale), limit=args.limit
        )
        table = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
        if not args.no_header:
            table.writerow(COLUMNS)
        missing = False
        for index, path in enumerate(args.lights, start=1):
            info = header(path)
            for key in SETTINGS:
                if info[key] != ref_header[key]:
                    raise ValueError(f"frame {index} differs from reference in {key}")
            result = reference.measure(read_mono(path, full_scale=args.full_scale))
            if result.ratio is None:
                missing = True
                print(f"Frame {index} has no reliable flux ratio", file=sys.stderr)
            table.writerow(
                [
                    path.name if args.include_identifiers else index,
                    info.get("DATE-OBS", "") if args.include_identifiers else "",
                    info.get("PIERSIDE", "") if args.include_identifiers else "",
                    result.stars,
                    result.fwhm,
                    result.elongation,
                    result.sky,
                    result.matches,
                    result.apertures,
                    result.p16,
                    result.ratio,
                    result.p84,
                    args.reference.name if args.include_identifiers else "reference",
                    result.flipped,
                ]
            )
            sys.stdout.flush()
        return int(missing)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
