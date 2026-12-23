# Comparing star shapes at the center and corners

Do stars point toward the center, stretch along arcs or lean the same
way across the frame? The [catalog API](../src/samefield/measurements/corners.py)
accepts positions and ellipse measurements. The optional [display example](../examples/corner_stars.py)
uses SEP to find objects in a grayscale or RGB picture.

```sh
uv run --locked --extra corners python examples/corner_stars.py picture.png
```

Use a finished 8-bit display image, with any labels and overlays removed.
A stretch, sharpening, compression or resampling can change these numbers.
Compare like renderings and check the linear originals before making
equipment decisions.

To omit a black border and save the selected star positions in a new CSV,
use the following form.

```sh
uv run --locked --extra corners python examples/corner_stars.py picture.png --trim 8 --catalog stars.csv
```

Trimming uses the rectangle enclosing pixels brighter than the supplied
level. Inspect the reported origin and size, especially with a dark sky.
Coordinates in the CSV refer to the original picture. The example never
overwrites a catalog. Without that option it prints only the JSON summary.

## Reading the summary

* Distances are fractions of the half diagonal. The center covers radii
  below 0.3. Corners start beyond 0.75 and are split by quadrant.
  Six radial bins provide a separate view of the same sample.
* The equivalent FWHM is the width of a Gaussian with the mean of the two
  fitted axis variances. This second-moment estimate depends on wings,
  background and detection thresholds. Axis ratio is major divided by
  minor. The percentage counts stars with ratio above 1.25.
* To estimate angles, at least four stars must have ratio above 1.15.
  Radial alignment runs from −1 for tangential to +1 for radial. Coherence
  near 1 means a common direction within that group. The mean axis angle
  runs from the positive column axis toward increasing row number, modulo
  180 degrees. JSON `null` indicates an unavailable statistic.

By default SEP detects groups of at least four pixels at 4 sigma above a
local background. The example rejects flagged detections, footprints of
80 pixels or more, and stars with peaks at most 25 levels above the sky
or at least 235 including the sky. Tune the cuts with `--sigma`,
`--max-area`, `--min-peak` and `--max-peak`.

## From a catalog

No SEP install is needed to call the geometry functions directly.
Use zero-based positions, RMS ellipse axes in pixels and angles in radians.

```python
from samefield.measurements.corners import Star, summarize

stars = [Star(x=30, y=24, major=2.1, minor=1.5, theta=0.6)]
regions = summarize((480, 640), stars)
print(regions["top_left"].axis_ratio)
```
