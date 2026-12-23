# Preparing an upload copy

Use this [standalone Bash example](../examples/astrobin-export.sh) for a
finished RGB PNG with an embedded sRGB profile. The script does no upload.
It expects Linux, GNU coreutils, `cmp`, `ionice`, ExifTool and ImageMagick's
integer Q16 `convert` command. It has been tested with ImageMagick 6.

```sh
bash examples/astrobin-export.sh finished.png
```

The default budget is 50,000,000 bytes. Set your own byte limit for a
different destination or plan.

```sh
ASTROBIN_MAX_BYTES=20000000 bash examples/astrobin-export.sh finished.png
```

* If the input fits, the script reports its size and writes nothing.
  **The original still contains its original metadata.** Review it before
  sharing. The size check alone tells you nothing about privacy.
* For larger inputs the script tries full-resolution opaque 8-bit RGB.
  Each 16-bit sample is rounded to the nearest 8-bit level. If the file
  still exceeds the budget, each trial uses a smaller percentage of the
  original dimensions and starts from the original pixels.
* The script strips other metadata from the new image and copies the ICC
  profile verbatim. It uses the profile description to check for sRGB.
  It does no color-space conversion. Check the profile and visible content
  before publishing.
* The new file appears beside the input as `finished-astrobin.png`. The
  script checks the actual size, dimensions, format and embedded profile
  before creating this name. It refuses to overwrite an existing destination.
  The output directory must support hard links. Keep the original master
  for measurement and subsequent edits.

## Running the checks

With the external tools present, the test suite verifies conversion of
all 65,536 levels in each channel, profile retention, metadata removal,
resizing, transparency rejection and existing-file protection. The tests
skip on systems without these optional tools.

```sh
uv run --locked --all-extras python -m unittest discover -s tests -p test_png_export.py
```
