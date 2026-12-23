# A Rosette Nebula comparison

One question behind SameField was whether adding a shorter night of
O III exposures helped a deeper integration. The full image can look
brighter just because the output scaling changed. A common field and
matched stars make the trade easier to see.

1. Export a linear monochrome stack from the longer session as the
   reference. Export a second stack that includes the additional night.
   Hold calibration, alignment reference, pixel grid and integration
   settings fixed wherever possible. Record any differences.
2. Crop both to the same area with full coverage. Save them as
   `inputs/long.fits` and `inputs/combined.fits`. For normalized FITS
   exports run the comparison from the repository root.

```sh
uv run --locked samefield compare inputs/long.fits inputs/combined.fits --full-scale 1 --output results/oxygen
```

3. Open `results/oxygen/blink.html` and inspect registration, faint
   nebulosity and the star profiles. Check `difference.png` for changes
   localized to one side of the image. Compare the two noise ratios and
   the paired width change.
4. Write down the tradeoff you see. If the extra night makes the
   background smoother, check whether the fine structure and star profiles
   still suit the intended image. Keep that choice with the review.

This is a recipe for your own exports. The [synthetic pair](../synthetic_pair.py)
provides a repeatable exercise without any observational data.
