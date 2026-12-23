# Reading a comparison

## Inputs

Use primary FITS images of the same band, registered to the same grid,
with a common crop and no missing edges. SameField keeps the original array
order. It neither reprojects images nor checks sky coordinates in headers.
The first array index is row (y), the second is column (x). In the previews
the first row appears at the top.

The reader applies FITS scaling and converts physical values to 16-bit
equivalent counts by multiplying by 65535 divided by `--full-scale`.
Both files use the same option. Values below zero and above white survive.
An `_adu` field in the comparison uses these equivalent counts. Treat them
as detector counts only when the input convention supports that interpretation.

## What the command measures

1. **Common stars.** Find isolated local maxima on the reference using a
   25 × 25 window and a 16 px image margin. Reference peaks must fall
   strictly between 3000 and 26000 counts. The candidate stamp must stay
   below 40000. A surrounding annulus from 9 to 12 px supplies the local
   sky for each stamp. Compare net flux within a 7 px aperture and reject
   close neighbors, poorly centered peaks and widths outside the open
   interval from 1 to 8 px.
2. **Registration and flux.** Require at least 60 matched stars. The median
   centroid separation must be at most 0.75 px. Also inspect `p95_offset_px`
   for a high-offset tail. `flux_scale` is the median of reference flux
   divided by candidate flux for each star. It multiplies the candidate.
3. **Width.** Measure the full width at half maximum (FWHM) of the radial
   profile around each flux centroid. `paired_fwhm_change_px` is the median
   of candidate width minus reference width for each pair. Negative values
   indicate narrower stars. Subtracting the two individual medians can
   produce a different value.
4. **Pixel noise.** Subtract a Gaussian-smoothed version of each image
   (sigma 4 px). Measure 1.4826 times the median absolute deviation of
   each residual on the same faint reference pixels, using the bottom
   30% of the smoothed reference and excluding the outer 16 px.
5. **Noise in 4 × 4 means.** Require faint sky in both smoothed images.
   Keep complete horizontal triples of adjacent 4 × 4 blocks. Subtract
   the average of the two outer means from the middle mean to cancel a
   local slope. Divide the scaled median absolute deviation by √1.5.
   At least 100 triples must survive. These overlapping samples can be
   correlated.
6. **Input limits.** Count exact zeros and samples at or beyond black and
   white before display normalization. These are warnings about range.
   A clipped source, a padded border and a valid calibrated negative value
   have different interpretations.

Both noise ratios are candidate divided by reference after matching stellar
flux. A ratio of 0.8 means 20% lower measured scatter. Spatial smoothing,
correlated noise and real faint structure can all affect the result. A
smaller number alone cannot establish that the candidate preserved detail.

## Display conventions

For each image, subtract its median over the same shared faint pixels.
Multiply the sky-subtracted candidate by `flux_scale`. This changes the
display copies only. The two views use the same asinh curve with soft
shadows and highlights. The overview averages 4 × 4 pixels in linear light
and trims partial blocks around the center. The 1:1 crop uses the same
center coordinates on both images.

The difference PNG shows the matched candidate minus the reference in
linear light. Midgray means zero. The endpoints are ±`difference_span_adu`,
five times the reference pixel noise. The residual display clips larger
changes. Keep the FITS files for numerical work.

## Library conventions

The two-image command is the entry point with the smallest set of assumptions.
For finer control see the [module guide](modules.md).

* `measurements.compare.compare` takes two arrays in 16-bit equivalent
  counts. `fits.read_mono` performs the conversion for local FITS files.
  `measurements.noise.sky_sample` optionally freezes the sky selection
  from another stack and uses the same shared mask at both scales.
* A coverage transform maps reference (x, y, 1) to homogeneous source
  coordinates. `integration.coverage.projected` inverts this direction
  and subtracts the requested crop origin. Detection positions from
  `measurements.detection.positions` use NumPy row, column order.
* `review.palettes.check_rgb` uses channel-last 16-bit RGB.
  `review.palettes.region`, `limits` and `color_change` use channel-last
  0–255 display levels. `check_shared` compares channel-first float planes.
* `review.tint` and `review.contrast.transfer` use channel-first RGB
  normalized to 0–1. `review.neutral.compare` accepts normalized sRGB
  before and after, a linear-light diffuse field and a two-dimensional mask.
  `review.neutral.expected` works entirely in linear light.
