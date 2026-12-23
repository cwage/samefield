"""Inspect existing frame measurements and the effect of candidate selection cuts."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import groupby
from typing import TypedDict

import numpy as np
from scipy.stats import rankdata

from samefield._arrays import Array


def observing_blocks(times: dict[str, datetime]) -> list[list[str]]:
    """Group consecutive exposures by timestamp, splitting at gaps over ten minutes."""
    blocks: list[list[str]] = []
    for key in sorted(times, key=times.__getitem__):
        if not blocks or times[key] - times[blocks[-1][-1]] > timedelta(minutes=10):
            blocks.append([])
        blocks[-1].append(key)
    return blocks


def sample_groups(
    times: dict[str, datetime], sides: Mapping[str, str | None] | None = None
) -> list[list[str]]:
    """Split at gaps over ten minutes and pier changes before subdividing long runs."""
    parts: list[list[str]] = []
    if sides is not None and sides.keys() != times.keys():
        raise ValueError("Missing pier sides")
    for block in observing_blocks(times):
        for _, members in groupby(
            block, key=sides.__getitem__ if sides is not None else lambda _: None
        ):
            group = list(members)
            n = (len(group) + 39) // 40
            parts.extend(
                group[i * len(group) // n : (i + 1) * len(group) // n] for i in range(n)
            )
    return parts


@dataclass(frozen=True)
class Light:
    number: int
    start: datetime
    side: str
    stars: int
    fwhm: float
    elongation: float
    sky: int
    flux: float
    apertures: int
    other_width: float
    noise: float
    across: float
    down: float

    def sky_span(self, ref: float) -> float:
        """Larger of two absolute strip differences, scaled to the reference flux."""
        return max(abs(self.across), abs(self.down)) * ref / self.flux


def noise_adu(image: Array) -> float:
    diff = np.diff(image, axis=1)
    sigma = float(1.4826 * np.median(np.abs(diff - np.median(diff))) / np.sqrt(2))
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Invalid local noise")
    return sigma


def sky_differences(image: Array, side: str) -> tuple[float, float]:
    """Compare the two strips and their outer thirds in pre-flip orientation."""
    if (
        side not in ("EAST", "WEST")
        or image.ndim != 2
        or image.shape[0] % 2
        or min(image.shape) < 2
        or image.shape[1] < 3
    ):
        raise ValueError(
            "Expected EAST or WEST and two equal strips at least three columns wide"
        )
    if side == "EAST":
        image = image[::-1, ::-1]
    third = image.shape[1] // 3
    top, bottom = np.split(image, 2)
    return (
        float(np.median(image[:, -third:]) - np.median(image[:, :third])),
        float(np.median(bottom) - np.median(top)),
    )


def reference(lights: list[Light], first: int, last: int) -> float:
    """Median reference flux over an inclusive range chosen before selection."""
    values = [light.flux for light in lights if first <= light.number <= last]
    if not values or not np.isfinite(values).all() or min(values) <= 0:
        raise ValueError("Need positive fluxes for the reference period")
    return float(np.median(values))


def choose(
    light: Light,
    ref: float,
    *,
    other: bool = False,
    flux_floor: float = 0.70,
    width_limit: float = 4.5,
) -> dict[str, bool]:
    flux = light.flux >= flux_floor * ref
    width = (light.other_width if other else light.fwhm) <= width_limit
    return {"all": True, "flux": flux, "width": width, "both": flux and width}


def samples(lights: list[Light], periods: Mapping[str, tuple[int, int]]) -> dict[str, Light]:
    """Choose by central rank in each period before looking at the pictures."""
    result = {}
    for label, (first, last) in periods.items():
        group = [light for light in lights if first <= light.number <= last]
        if not group:
            raise ValueError(f"No frames in period {label}")
        ranks = rankdata([(light.fwhm, light.sky, light.flux) for light in group], axis=0)
        score = np.sum((ranks - (len(group) + 1) / 2) ** 2, axis=1)
        result[label] = group[int(np.argmin(score))]
    return result


def ranges(nums: list[int]) -> str:
    terms = []
    for _, group in groupby(enumerate(nums), key=lambda t: t[1] - t[0]):
        values = [x for _, x in group]
        first, last = values[0], values[-1]
        terms.append(f"{first:03}" if first == last else f"{first:03}–{last:03}")
    return ", ".join(terms)


class Summary(TypedDict):
    frames: int
    kept: list[int]
    west: int
    east: int
    fwhm: list[float]
    flux_pct: list[float]
    depth_pct: float
    rejected: str
    width_crosscheck: list[int]


def summarize(
    lights: list[Light], ref: float, *, flux_floor: float = 0.70, width_limit: float = 4.5
) -> dict[str, Summary]:
    """Report kept frame numbers and estimated relative depth for each cut."""
    if not lights or len({light.number for light in lights}) != len(lights):
        raise ValueError("Expected unique frame numbers")
    if (
        not np.isfinite([ref, flux_floor, width_limit]).all()
        or ref <= 0
        or flux_floor < 0
        or width_limit <= 0
    ):
        raise ValueError("Invalid reference or selection thresholds")
    for light in lights:
        values = (light.flux, light.noise, light.fwhm, light.other_width)
        if not np.isfinite(values).all() or min(values) <= 0:
            raise ValueError("Expected positive flux, noise and widths")

    def passes(light: Light, *, other: bool = False) -> dict[str, bool]:
        return choose(light, ref, other=other, flux_floor=flux_floor, width_limit=width_limit)

    # Independent diffuse signal, weighted by inverse variance after flux matching.

    weights = {light.number: (light.flux / light.noise) ** 2 for light in lights}
    table: dict[str, Summary] = {}
    for option in ("all", "flux", "width", "both"):
        kept = [light for light in lights if passes(light)[option]]
        lost = [light.number for light in lights if not passes(light)[option]]

        table[option] = {
            "frames": len(kept),
            "kept": [light.number for light in kept],
            "west": sum(light.side == "WEST" for light in kept),
            "east": sum(light.side == "EAST" for light in kept),
            "fwhm": np.percentile([light.fwhm for light in kept], [10, 50, 90]).tolist()
            if kept
            else [],
            "flux_pct": np.percentile(
                [100 * light.flux / ref for light in kept], [10, 50, 90]
            ).tolist()
            if kept
            else [],
            "depth_pct": 100
            * float(
                np.sqrt(sum(weights[light.number] for light in kept) / sum(weights.values()))
            ),
            "rejected": ranges(lost),
            "width_crosscheck": [
                light.number
                for light in lights
                if passes(light)[option] != passes(light, other=True)[option]
            ],
        }
    return table
