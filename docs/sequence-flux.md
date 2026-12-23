# Measuring a sequence across a pier flip

A frame can still contain many detectable stars after their flux has fallen.
Choose one clear reference exposure and compare like-for-like monochrome
lights. Small shifts and a 180° pier flip are fine. Use the same field,
pixel scale, filter, exposure, gain and offset. Use linear data in a
consistent calibration state.

```sh
uv run --locked python examples/sequence_flux.py clear.fits frames/*.fits
```

The example prints tab-separated rows in argument order. It checks
`EXPTIME`, `GAIN`, `OFFSET`, `FILTER` and dimensions. Verify the header
values, especially filter labels, before interpreting a sequence.
Use `--full-scale 1` for normalized files. The default full scale is 65535.

By default the rows are numbered. Use `--include-identifiers` to put
basenames, observation times and pier sides in the table. Review these
before sharing. Use `--no-header` when appending another batch.

## Interpreting the measurements

* `ratio` is the median candidate/reference aperture flux. A value of
  0.8 means the typical measured star has 80% of its reference counts.
  The 16th and 84th percentiles describe the spread between stars.
* `stars` is the number of alignment candidates, capped at 200 by
  default. `--limit` adjusts the cap. `matches` counts the stars used
  for geometry. `apertures` includes positions of reference stars even
  if they have become too dim to detect. `flipped` describes the inferred
  rotation relative to the reference.
* FWHM is in pixels, elongation is the major/minor axis ratio, and sky
  is the median of a sparse grid in 16-bit equivalent counts. Dimming
  can reflect altitude, focus, thin clouds, sensor position or flat
  correction. Only compare ratios against the same reference.

The [array API](../src/samefield/measurements/sequence.py) uses
`FluxReference(reference).measure(candidate)` with arrays in 16-bit
equivalent counts. The usual registered-stack comparison is separate.

Isolated profile fits supply centroids. Alignment votes for shifts in
both orientations and refines a map on mutual nearest neighbours. A
valid fit needs ten matches and scale changes below about 1%. Ties,
excessive rotation, crowded fields or too few stars can leave the
alignment uncertain. Never use a blank ratio as evidence of a dark frame.

Photometry uses a 10 px aperture and median sky at 15–24 px. Reference
counts must exceed 20 times the estimated aperture sky noise. The peak
limit is 50,000 for catalog fits and 60,000 for flux apertures. Apertures
crossing the edge are omitted. Fewer than ten usable apertures or no
reliable alignment leaves the ratio blank. The example continues and
returns status 1 after such a batch. Invalid inputs stop the run.
