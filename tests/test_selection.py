"""Frame grouping, sampling and selection on invented measurements."""

import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np

from samefield.integration.selection import (
    Light,
    choose,
    noise_adu,
    ranges,
    reference,
    sample_groups,
    samples,
    sky_differences,
    summarize,
)

FRAME = Light(
    number=127,
    start=datetime(2000, 1, 1, tzinfo=timezone.utc),
    side="WEST",
    stars=150,
    fwhm=4.5,
    elongation=1.3,
    sky=2000,
    flux=2.0,
    apertures=92,
    other_width=4.5,
    noise=200,
    across=-12,
    down=8,
)


class SelectionTest(unittest.TestCase):
    def test_ranges(self) -> None:
        self.assertEqual(ranges([1, 2, 3, 7, 125, 127, 128]), "001–003, 007, 125, 127–128")
        self.assertEqual(ranges([]), "")

    def test_limits_and_alternate_width(self) -> None:
        edge = replace(FRAME, flux=1.4, other_width=4.51)
        self.assertTrue(all(choose(edge, 2.0).values()))
        self.assertFalse(choose(edge, 2.0, other=True)["width"])
        dim = replace(edge, flux=1.399)
        self.assertEqual(choose(dim, 2.0), dict(all=True, flux=False, width=True, both=False))
        self.assertEqual(
            choose(dim, 2.0, other=True), dict(all=True, flux=False, width=False, both=False)
        )

    def test_reference_and_sample_periods(self) -> None:
        lights = [
            replace(FRAME, number=n, flux=f)
            for n, f in (
                (1, 0.7),
                (2, 0.9),
                (3, 0.6),
                (125, 0.1),
                (127, 2.0),
                (199, 1.8),
                (200, 1.0),
                (416, 1.3),
            )
        ]
        self.assertAlmostEqual(reference(lights, 127, 199), 1.9)
        self.assertEqual(
            [
                v.number
                for v in samples(
                    lights, {"a": (1, 30), "b": (127, 199), "c": (200, 240), "d": (400, 416)}
                ).values()
            ],
            [1, 127, 200, 416],
        )

    def test_lists_keep_order_reasons_and_noise_weight(self) -> None:
        dim = replace(FRAME, number=1, flux=1.0)
        wide = replace(FRAME, number=201, side="EAST", fwhm=4.51, noise=400)
        data = summarize([dim, FRAME, wide], 2)
        self.assertEqual(data["all"]["frames"], 3)
        self.assertEqual(data["flux"]["rejected"], "001")
        self.assertEqual(data["width"]["rejected"], "201")
        self.assertEqual(data["width"]["width_crosscheck"], [201])
        self.assertEqual(data["both"]["east"], 0)
        self.assertAlmostEqual(data["both"]["depth_pct"], 100 * np.sqrt(4 / 6))
        self.assertEqual(data["both"]["kept"], [127])
        self.assertEqual(data["flux"]["kept"], [127, 201])
        self.assertEqual(summarize([FRAME], 2, width_limit=3)["both"]["frames"], 0)
        with self.assertRaises(ValueError):
            summarize([FRAME, FRAME], 2)

    def test_noise_and_pier_orientation(self) -> None:
        rng = np.random.default_rng(12)
        a = rng.normal(2000, 50, (96, 1000)).astype(np.float32)
        self.assertAlmostEqual(noise_adu(a), 50, delta=1)
        with self.assertRaises(ValueError):
            noise_adu(np.ones_like(a))
        s = np.tile(np.arange(12, dtype=np.float32), (4, 1))
        s[2:] -= 15
        self.assertEqual(sky_differences(s, "WEST"), (8, -15))
        self.assertEqual(sky_differences(s[::-1, ::-1], "EAST"), (8, -15))
        self.assertEqual(FRAME.sky_span(3), 18)

    def test_selection_respects_pauses_and_spreads_samples_over_long_blocks(self) -> None:
        start = datetime(2000, 1, 1, 2)
        times = {
            f"{j:03}": start + timedelta(seconds=j * 66 + 630 * (j >= 38)) for j in range(190)
        }
        parts = sample_groups(dict(reversed(list(times.items()))))
        self.assertEqual([len(g) for g in parts], [38] * 5)
        self.assertEqual([g[len(g) // 2] for g in parts], ["019", "057", "095", "133", "171"])
        self.assertEqual([x for g in parts for x in g], list(times))
        self.assertEqual(sample_groups({}), [])
        parts = sample_groups(
            {"a": start, "b": start + timedelta(minutes=10), "c": start + timedelta(minutes=21)}
        )
        self.assertEqual(parts, [["a", "b"], ["c"]])

    def test_split_at_flip_with_no_time_gap(self) -> None:
        start = datetime(2000, 1, 2, 2)
        times = {f"{j:03}": start + timedelta(seconds=j * 64) for j in range(1, 422) if j != 9}
        sides = {k: "WEST" if int(k) <= 203 else "EAST" for k in times}
        parts = sample_groups(times, sides)
        self.assertTrue(all(1 <= len(g) <= 40 for g in parts))
        self.assertTrue(all(len({sides[k] for k in g}) == 1 for g in parts))
        self.assertEqual([k for g in parts for k in g], list(times))
        with self.assertRaisesRegex(ValueError, "pier sides"):
            sample_groups(times, {"001": "WEST"})
