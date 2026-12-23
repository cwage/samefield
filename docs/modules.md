# Modules and their assumptions

SameField began as a copy of the analysis and review routines from a
private astrophotography processing project. This repository starts with
fresh Git history. The two-image comparison in the [README](../README.md)
is the supported entry point. The other modules are experimental and
their Python APIs can still change.

## Module guide

Module names are relative to [src/samefield](../src/samefield).

| Module | What it does |
| --- | --- |
| `calibration.flats` | Plane residuals, flat scatter and sector-based dust measurements. The caller supplies the center and can set the ring geometry. |
| `calibration.gradients` | Paired background planes, strip levels, sensitivity to sky selection and row or column steps. |
| `calibration.patterns` | [Compare recurring structure in flat sets](flat-patterns.md) after removing broad illumination. |
| `calibration.strips` | Check an explicit dark and flat correction convention, then separate slope from residual curvature. |
| `integration.coverage` | Project footprints, count coverage and locate source points on a crop. Supply the matrices and crop origin. |
| `integration.selection` | Group exposures by time and pier side. Compare flux and width cuts on supplied measurements. Return frame numbers and depth estimates. |
| `measurements.compare` | Matched aperture fluxes, radial FWHM, centroid offsets and native and block noise. Also report the shared sky and sample limits. |
| `measurements.corners` | [Compare stellar size and elongation](corner-stars.md) by radius and corner. Read a catalog or use the optional display-image example. |
| `measurements.skyfit` | Scaled median absolute deviation and iterative background fits on arrays of any suitable size. |
| `measurements.profiles` | Elliptical Gaussian fits, aperture checks, eccentricity and wing flux. |
| `measurements.photometry` | Sensor-coordinate aperture photometry, peak checks, transparency and spatial drift. |
| `measurements.sequence` | [Measure relative stellar flux](sequence-flux.md) across dithers and pier flips. |
| `measurements.noise` | Freeze a sky mask, compare the local stellar gain and apply one global brightness match. |
| `measurements.detection` | Pick anchors from a third image and count gained and lost detections at fixed positions. |
| `measurements.faint` | Check for repeatable contrast in dark tiles against a shifted control. |
| `rendering.plates` | Shared stretch, crops, overviews and neutral or colored residuals. |
| `rendering.star_mask` | Find compact peaks in two channels. Build soft masks and estimate the underlying diffuse field. |
| `review.blink` and `viewer.html` | Self-contained comparison with a generic field, center crop and measurements. |
| `review.crops` | Integer offset voting, checked crops and patch medians. |
| `review.contrast` | Gain checks, center-to-flank contrast, texture, broad structure and ring residuals. |
| `review.neutral` | Check a star-color adjustment against expected luminance and mask support. |
| `review.palettes` | Diffuse white level, channel assignments, clipping and common-midtone color changes. |
| `review.tint` | Estimate the contribution of oxygen to one particular mixed narrowband palette. |

The FITS reader, command line, report assembly and synthetic example tie
these pieces together.

## How a processing workflow can use this package

The caller chooses the inputs and supplies registered images. It can invoke
the command with local FITS files or import the Python functions. It can also
supply a coverage mask, transform matrices, frame measurements or selected
sky positions to individual functions. Keep application control, proprietary
formats, site configuration, file discovery, naming, credentials and approvals
in that project.

## Sharing a finished image

The [standalone PNG export example](png-export.md) makes a size-limited upload
copy of an already finished sRGB image on Linux. It uses external tools and
runs independently of the Python package.

## Assumptions to revisit on another field

* Star detection and mask radii reflect the sampling in the original
  narrowband work. Validate them at a different image scale. Ring radii are
  in pixels and should come from the flat under test.
* `integration.selection` has example cuts at 70% of reference flux and
  4.5 px FWHM. It accepts explicit thresholds, reference periods and sample
  ranges. Its relative depth assumes independent frames and noise measured
  on a consistent scale.
* The contrast gain, neutral-star adjustment and tint model each describe
  a particular finishing recipe. They can audit that recipe if the inputs
  match its conventions. Other palettes or processing methods can need
  different models.
* RGB checks name their input layouts in [the measurement notes](measurements.md).
  Check shape and display encoding before reusing these experimental APIs.
