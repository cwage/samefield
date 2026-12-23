"""Estimate the contribution of oxygen to one particular narrowband color blend."""

import numpy as np

from samefield._arrays import Vector as Array

# Channel-first RGB followed by aligned, tone-mapped Ha, SII and OIII samples.
Samples = tuple[Array, Array, Array, Array]


def red_minus_blue(rgb: Array, ha: Array, sii: Array, oiii: Array) -> Array:
    """Estimate only the R minus B difference for a 50/50 SHO and HOO blend, in levels out of 255."""
    # Recover brightness from the actual RGB. This approximation works in the
    # midtones. Check it against both reference renders before reporting a swap.
    lum = rgb.mean(axis=0)
    tint = 0.7 * np.clip((lum - 0.045) / 0.14, 0, 1) * np.clip((0.99 - lum) / 0.15, 0, 1)
    tint *= np.clip(1.7 * ha / np.maximum(lum, 0.1), 0.16, 1)

    def difference(r: Array, g: Array, b: Array) -> Array:
        mean = (r + g + b) / 3
        factor = tint / np.maximum(mean, 0.05)
        ratio = 1 + factor * (np.maximum.reduce((r, g, b)) - mean)
        return np.asarray(np.minimum(lum, 1 / ratio) * factor * (r - b), dtype=np.float64)

    green = 0.15 * ha + 0.85 * np.minimum(ha, 0.5 * (sii + oiii))
    return 127.5 * (difference(sii, green, oiii) + difference(ha, oiii, oiii))


def compare_color(first: Samples, second: Samples) -> dict[str, float]:
    a, h1, s1, o1 = first
    b, h2, s2, o2 = second
    value = a.mean(axis=0)
    use = (value > 0.18) & (value < 0.70) & (a.max(axis=0) < 0.90) & (b.max(axis=0) < 0.90)
    old, new = (a[0] - a[2]) * 255, (b[0] - b[2]) * 255
    ref, test = red_minus_blue(*first), red_minus_blue(*second)
    if use.sum() < 10000:
        raise ValueError("Need at least 10000 matched midtones")
    error = max(float(abs(ref - old)[use].mean()), float(abs(test - new)[use].mean()))
    if not np.isfinite(error) or error > 0.5:
        raise ValueError("The sampled model does not reproduce the two rendered palettes")
    # Swap only the OIII layer, including its sky fit and tone curve. Measure
    # both ways to bound the effect of the other stack's brightness and tint.
    left = red_minus_blue(a, h1, s1, o2) - ref
    right = test - red_minus_blue(b, h2, s2, o1)
    return {
        "sampled_midtones": int(use.sum()),
        "max_of_two_mean_absolute_errors": error,
        "mean_red_minus_blue_change": float((new - old)[use].mean()),
        "oiii_change_on_reference": float(left[use].mean()),
        "oiii_change_on_candidate": float(right[use].mean()),
        "mean_oiii_contribution": float(0.5 * (left + right)[use].mean()),
    }
