# SameField

Tools for measuring and comparing astrophotography processing results.

Did a new stack bring out faint detail, or just smooth away the noise? Did the
stars get wider? SameField compares **two registered, linear monochrome FITS
images** of the same field. It measures the same stars in both, matches their
brightness and shows both images with one stretch.

You can use exports from any processing workflow. The comparison runs locally
and needs no connection to the program that produced the images.

## Try it on synthetic data

From the repository root, use Python 3.10 or newer and [uv](https://docs.astral.sh/uv/).
The first run installs the locked dependencies.

```sh
uv sync --locked
```

Create a pair with known changes in star width, sky level, brightness and noise.

```sh
uv run --locked python examples/synthetic_pair.py results/synthetic
```

Compare the two images and save a review.

```sh
uv run --locked samefield compare results/synthetic/reference.fits results/synthetic/candidate.fits --output results/review
```

Open `results/review/blink.html` in a browser. Switch between the full field
and the native crop. In this example the candidate has about **29% less
pixel noise** and its stars are about **0.37 pixels wider**. Blink the images
to see what those numbers mean.

The generator and the review both require a new directory. Choose fresh
paths for another run.

## Compare your own stacks

Use the same band, field, pixel grid and orientation. Crop away borders
with missing coverage first. Each primary FITS image must be two-dimensional
and finite. SameField checks stellar offsets and assumes the images have
already been registered.

For data on a 0–65535 scale, use the defaults.

```sh
uv run --locked samefield compare reference.fits candidate.fits --output results/first-pair
```

For two normalized images where white is 1, set the input scale explicitly.
Omit the output directory to print only the JSON measurements.

```sh
uv run --locked samefield compare reference.fits candidate.fits --full-scale 1
```

Both inputs must use the same scale after FITS scaling. The initial
star-selection thresholds suit well-sampled, star-rich fields. A comparison
needs at least 60 usable stars, a median centroid offset of at most 0.75 px
and enough common faint sky. See [how it works](docs/measurements.md) for
the exact cuts, units and limitations.

## What you get

| Output | What to inspect |
| --- | --- |
| `metrics.json` | Matched stars, relative flux, FWHM, centroid offsets, noise on two scales and pixels at or beyond the input limits |
| `comparison.png` | Overview and centered 1:1 crop with the reference on the left |
| `blink.html` | Standalone viewer with embedded images, manual switching, blink and a small measurements table |
| `reference.png` and `candidate.png` | Full-resolution 16-bit display images using a shared curve |
| `difference.png` | Candidate minus reference after sky and flux matching. Gray is zero and lighter pixels are positive |

The JSON is also printed to standard output. The report omits input paths
and FITS headers. The PNGs and viewer contain your image data. Review them
before sharing.

## Python tools

```python
from pathlib import Path
from samefield.fits import read_mono
from samefield.measurements.compare import compare

reference = read_mono(Path("reference.fits"))
candidate = read_mono(Path("candidate.fits"))
metrics = compare(reference, candidate)
print(metrics["paired_fwhm_change_px"], metrics["noise_ratio"])
```

The package also contains experimental tools for flat-field diagnostics,
frame selection and coverage, stellar photometry, rendering and color review.
See the [module guide](docs/modules.md) and the
[Rosette example](examples/rosette/README.md). The star-mask and neutral-color
tools use the optional `stars` extra.

## Nix shell

The flake provides Python 3.12, uv and the shared libraries that the
prebuilt Python packages load. Use it on NixOS, or anywhere you prefer
to keep Python off the host.

```sh
nix develop
```

Inside the shell, run the commands in this README unchanged. Python
packages still come from `uv.lock`. Two things differ from a host setup.

* Start every program with `uv run`. Only uv and the programs it starts
  can see the shared libraries. An activated `.venv` cannot import NumPy.
* The shell builds `.venv` on its own Python and replaces one built on
  another interpreter. Use that `.venv` only inside the shell.

## Development

Use the complete dependency set for all tests. The suite uses generated
arrays and temporary files.

```sh
uv sync --locked --all-extras
```

```sh
uv run --locked --all-extras python -m unittest discover -s tests
```

```sh
uv run --locked --all-extras ruff check src tests examples
```

```sh
uv run --locked --all-extras ruff format --check src tests examples
```

```sh
uv run --locked --all-extras mypy src tests examples
```

The tests and the type check run on Python 3.10 and 3.12.

## License

SameField is available under the [MIT License](LICENSE). Its dependencies
retain their own licenses.
