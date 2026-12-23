#!/usr/bin/env bash
# Prepare a display copy of a finished sRGB PNG. Never edit the original.
set -euo pipefail

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

[[ $# == 1 ]] || fail "Usage: $0 finished.png"
src=$(realpath -e -- "$1")
[[ -f $src && ${src,,} == *.png ]] || fail "Expected a regular .png file"
dst=${src%.*}-astrobin.png
limit=${ASTROBIN_MAX_BYTES:-50000000}
[[ $limit =~ ^[1-9][0-9]{0,17}$ ]] || fail "Expected a positive byte limit of at most 18 digits"

describe_png() {
    exiftool -n -T -FileType -ColorType -BitDepth -ImageWidth -ImageHeight -Transparency -ProfileDescription "$1"
}

IFS=$'\t' read -r format color bits width height transparent profile < <(describe_png "$src")
[[ $format == PNG && $color == 2 && $transparent == - && $profile == *sRGB* ]] ||
    fail "Expected a finished opaque RGB PNG with an embedded sRGB profile"
size=$(stat -c %s -- "$src")
if (( size <= limit )); then
    printf '%s already fits (%s bytes, %sx%s, %s-bit), original metadata remains\n' "$src" "$size" "$width" "$height" "$bits"
    exit 0
fi
[[ ! -e $dst && ! -L $dst ]] || fail "Output already exists: $dst"
[[ $(convert -version) == *" Q16 "* ]] || fail "Use an integer Q16 build of ImageMagick"

tmp=$(mktemp --tmpdir="$(dirname -- "$src")" .astrobin.XXXXXXXX)
trap 'unlink -- "$tmp"' EXIT
resize=()
percent=100

render() {
    # One 8-bit step is 257 Q16 levels. Integer division here rounds to the
    # nearest level, while ImageMagick 6's -depth 8 alone truncates.
    # Read through stdin so paths with brackets are literal. Copy the original
    # ICC profile alone. Review the profile itself before sharing the result.
    ionice -c 3 nice -n 15 convert -limit thread 1 -limit memory 256MiB -limit map 0 -limit disk 512MiB \
        PNG:- "${resize[@]}" -evaluate Divide 257 -evaluate Multiply 257 \
        -depth 8 -strip -define png:exclude-chunk=all PNG24:- < "$src"
}

while true; do
    render | nice -n 15 exiftool -q -TagsFromFile "$src" -ICC_Profile - > "$tmp"
    size=$(stat -c %s -- "$tmp")
    (( size <= limit )) && break
    # A smaller render always starts from the original, never the previous copy.
    percent=$((percent * 9 / 10))
    (( percent > 0 )) || fail "Could not meet the requested byte limit"
    resize=(-resize "$percent%")
done

IFS=$'\t' read -r format color bits w h transparent output_profile < <(describe_png "$tmp")
[[ $format == PNG && $color == 2 && $bits == 8 && $transparent == - && $profile == "$output_profile" ]] ||
    fail "Unexpected output format or color profile"
(( percent < 100 || (w == width && h == height) )) || fail "Unexpected image size"
cmp <(exiftool -b -ICC_Profile "$src") <(exiftool -b -ICC_Profile "$tmp")
ln -T -- "$tmp" "$dst"
printf '%s (%s bytes, %sx%s, %s-bit)\n' "$dst" "$size" "$w" "$h" "$bits"
