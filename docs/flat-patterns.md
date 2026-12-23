# Comparing flat-field patterns

Does the same small shadow show up through several filters? Supply at least
two folders, one per filter, with the same camera, binning, orientation
and sensor crop. Use linear monochrome FITS flats or twilight frames.
Avoid clipped exposures. This example uses the checkout's locked environment.

```sh
uv run --locked python examples/flat_patterns.py flats/red flats/blue flats/green --output results/patterns
```

The first directory is the reference. The others appear in argument order.
The example reads the FITS files directly inside each directory. It writes
a grayscale comparison sheet and JSON measurements to a new directory.
Set numbers keep local paths and filter names out of the report. Save the
ordering with your own notes. The sheet still depicts your sensor.

## Reading the result

* Each frame has a constant pedestal subtracted and is binned by averaging.
  Set `--pedestal` in original FITS units for uncorrected frames. Leave
  it at zero for already corrected inputs. A constant pedestal cannot
  remove a spatial bias pattern. For normalized data use `--full-scale 1`.
* Each binned frame is divided by its own median. The median stack gets
  a 3 × 3 median filter and is divided by a fitted fourth-degree surface.
  This suppresses illumination gradients and broad vignetting. The
  residual is smoothed and expressed as a fraction of the fitted level.
* The defaults use 4 × 4 bins, a Gaussian sigma of 3 bins and a ±3%
  display range. Adjust `--bin-size`, `--sigma` and `--limit` for the
  size and amplitude of your features. Partial edge bins are discarded.
  The display range affects only the sheet.
* For each pair, `--border` drops a margin in binned pixels and the
  common mask excludes cells with absolute residuals of 10% or more in
  either map. The report gives the retained cell count, the candidate's
  standard deviation in percent and Pearson correlation with the reference.
  A featureless map has no meaningful correlation and gives JSON `null`.

High correlation suggests a shared pattern. Camera-window dust, uneven
illumination and other common structure can all contribute. Inspect the
map and repeat the comparison before attributing a feature to a filter.

The same arrays are available from `flat_pattern` and `compare_patterns`
in [calibration.patterns](../src/samefield/calibration/patterns.py).
