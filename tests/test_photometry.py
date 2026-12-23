"""Photometry, noise and star recovery on known inputs."""

import unittest
from dataclasses import replace

import numpy as np

from samefield.measurements.compare import block_noise
from samefield.measurements.detection import counts, detect, positions
from samefield.measurements.noise import apply_scale, local_check, match, sky_sample
from samefield.measurements.photometry import (
    apertures,
    core_maxima,
    drift,
    endpoints,
    measured,
    sample,
    stack_response,
    stamps,
)
from samefield.measurements.profiles import Match, Profile, profile, star_summary, wing_pct


class Photometry(unittest.TestCase):
    def test_saturation_check_across_a_flip(self) -> None:
        field = np.zeros((30, 40), dtype=np.float32)
        field[18, 34] = 65504
        field[10, 10] = 55000
        xy = np.array([[7.0, 29.0], [11.0, 19.0], [1.0, 1.0]])
        flip = np.array([[-1.0, 0.0, 39.0], [0.0, -1.0, 29.0], [0.0, 0.0, 1.0]])
        np.testing.assert_array_equal(core_maxima(field, flip, xy), [65504.0, 55000.0])
        np.testing.assert_array_equal(core_maxima(field, np.eye(3), xy), [55000.0, 0.0])
        with self.assertRaises(ValueError):
            core_maxima(field, flip, np.array([[1.0], [3.0], [1.0]]))

    def test_same_photometry_after_linear_brightness_change(self) -> None:
        y, x = np.mgrid[-24:25, -24:25]
        image = (
            2500 * np.exp(-0.5 * (((x - 0.32) / 3) ** 2 + ((y + 0.14) / 3) ** 2)) + 600
        ).astype(np.float32)
        a = profile(image)
        b = profile(image * 0.5 + 125)
        assert a is not None and b is not None
        self.assertAlmostEqual(a.fwhm, 3 * np.sqrt(8 * np.log(2)), delta=0.02)
        self.assertAlmostEqual(a.fwhm, b.fwhm, places=4)
        self.assertAlmostEqual(a.x, 0.32, places=4)
        self.assertAlmostEqual(a.y, -0.14, places=4)
        scale, stats = star_summary([Match(49, 49, a, b)])
        self.assertAlmostEqual(scale, 2, places=5)
        self.assertEqual(stats["matched"], 1)
        image[24, 24] = 60000
        self.assertIsNone(profile(image))

    def test_ellipticity_and_sky_ratio(self) -> None:
        y, x = np.mgrid[-24:25, -24:25]
        image = (2200 * np.exp(-0.5 * ((x / 3) ** 2 + (y / 2.4) ** 2)) + 500).astype(np.float32)
        p = profile(image)
        assert p is not None
        self.assertAlmostEqual(p.eccentricity, 0.6, places=4)
        sky = np.random.default_rng(75).normal(800, 20, (512, 512)).astype(np.float32)
        good = np.ones_like(sky, dtype=bool)
        good[:40] = False
        other = sky * 0.5 + 125
        other[:20] += 300
        s = sky_sample(sky, other, good, 2.0)
        self.assertAlmostEqual(s["native_ratio"], 1, delta=0.001)
        self.assertAlmostEqual(s["blocks_ratio"], 1, delta=0.001)

    def test_flux_and_sky_offset_are_one_global_transform(self) -> None:
        a = np.arange(100, dtype=np.float32).reshape(10, 10)
        b = 2 * a + 100
        info = {"median_old": 30.0, "median_new": 160.0}
        np.testing.assert_array_equal(match(b, 0.5, info), a)
        with self.assertRaises(ValueError):
            match(b, -1, info)
        p = Profile(0, 0, 2.25, 0.3, 0.01, 10, 12, 14)
        q = Profile(0, 0, 2.25, 0.3, 0.01, 20, 24, 28)
        pairs = [Match(8, 8, p, q)]
        scale, stats = star_summary(pairs, labels=("dark", "flat"))
        self.assertEqual(scale, 0.5)
        self.assertEqual(stats["scale_flat_to_dark"], scale)
        self.assertEqual(star_summary(pairs)[1]["scale_candidate_to_reference"], scale)

    def test_per_star_drift_removes_transparency_and_preserves_spatial_pattern(self) -> None:
        flux = np.outer([1.0, 3, 4, 2], [100, 80, 10, 30, 65])
        first = np.array([True, True, False, False])
        np.testing.assert_allclose(drift(flux, first), np.zeros(5), atol=1e-9)
        flux[~first] *= [0.95, 1.04, 1.0, 1.0, 1.0]
        np.testing.assert_allclose(drift(flux, first), [-5, 4, 0, 0, 0], atol=1e-9)
        with self.assertRaises(ValueError):
            drift(flux, np.ones(4, dtype=bool))
        self.assertEqual(sample(list("abcdefgh"), 4), list("bdfh"))

    def test_photometry_survives_rotation_and_pedestal(self) -> None:
        center = np.array([[30.0], [29.0], [1.0]])
        transform = np.array([[-1.0, 0.0, 89.0], [0.0, -1.0, 79.0], [0.0, 0.0, 1.0]])
        image = np.full((80, 90), 20, dtype=np.float32)
        image[50, 59] += 25
        stamp = image[stamps(transform, center, image.shape)]
        self.assertEqual(stamp.shape, (1, 25, 25))
        np.testing.assert_allclose(apertures(stamp), 25)
        np.testing.assert_allclose(measured(image + 10, transform @ center), 25)
        with self.assertRaises(ValueError):
            stamps(np.eye(3), center - [[20.0], [0], [0]], image.shape)

    def test_local_noise_compares_residuals_to_neighboring_star_flux(self) -> None:
        a = np.random.default_rng(45).normal(250, 3, (389, 525)).astype(np.float32)
        # Change sky level and amplitude together. Dividing by the
        # independently known stellar gain must recover both noise scales.
        b = 2 * a + 25
        p = Profile(0, 0, 2, 0.3, 0.01, 100, 100, 100)
        q = Profile(0, 0, 2, 0.3, 0.01, 200, 200, 200)
        pairs = [Match(x, y, p, q) for x in range(30, 500, 80) for y in range(30, 360, 80)]
        good = a > 0
        stats = local_check(a, b, good, pairs, 1.0)
        rows = stats["neighbors"]
        assert isinstance(rows, dict)
        for check in rows.values():
            self.assertAlmostEqual(check["native_ratio"], 1.0, places=4)
            self.assertAlmostEqual(check["blocks_ratio"], 1.0, places=4)
        with self.assertRaises(ValueError):
            block_noise(a, b, good, new_gain=np.zeros_like(a))
        with self.assertRaises(ValueError):
            block_noise(a, b, good, new_gain=np.ones_like(a[:-1]))

    def test_clipped_pixels_and_selected_star_cores_are_distinct(self) -> None:
        image = np.full((64, 64), 0.5, np.float32)
        image[2, 2] = 0
        image[60, 60] = 1
        image[35, 20] = 1
        sensor = np.eye(3)
        sensor[0, 2] = 4
        centers = np.array([[16, 40], [35, 31], [1, 1]], dtype=float)
        values = endpoints(image, sensor, centers)
        self.assertEqual(values["at_or_below_zero"], 1)
        self.assertEqual(values["at_or_above_one"], 2)
        self.assertEqual(values["cores"], 2)
        self.assertEqual(values["cores_at_or_above_one"], 1)

    def test_stack_brightness_uses_relative_flux_at_fixed_positions(self) -> None:
        stars: list[Match] = []
        for band in range(8):
            original = Profile(0, 0, 2, 0.3, 0.01, 100, 100, 100)
            corrected = replace(original, flux14=2 * (100 + band))
            stars.extend(Match(x, band * 40, original, corrected) for x in range(10))
        rows = stack_response(stars, 0.5, height=320)
        self.assertEqual(len(rows), 8)
        for i, row in enumerate(rows):
            self.assertEqual(row["count"], 10)
            np.testing.assert_allclose(np.array(row["quartiles_pct"]), [i] * 3)
        with self.assertRaises(ValueError):
            stack_response(stars[:70], 0.5, height=320)
        with self.assertRaises(ValueError):
            stack_response(stars, -1, height=320)

    def test_selection_frozen_even_if_sky_gradient_changes_direction(self) -> None:
        rng = np.random.default_rng(870)
        a = (np.arange(512) + rng.normal(size=(512, 512))).astype(np.float32)
        good = np.ones_like(a, dtype=bool)
        prior = sky_sample(a, a, good, 1.0)
        # Reversing the ramp leaves no overlap between the two faint tails.
        b = -2 * a
        with self.assertRaises(ValueError):
            sky_sample(a, b, good, 0.5)
        result = sky_sample(a, b, good, 0.5, mask_source=a)
        for key in ("median_old", "native_pixels", "triplets", "native_old", "blocks_old"):
            self.assertEqual(result[key], prior[key])
        self.assertEqual(result["native_ratio"], 1.0)
        self.assertEqual(result["blocks_ratio"], 1.0)

    def test_sky_and_gain_do_not_change_wing_fraction(self) -> None:
        stamp = np.full((49, 49), 42.0, np.float32)
        with self.assertRaises(ValueError):
            wing_pct(stamp, 0, 0)
        stamp[24, 24] += 70
        stamp[24, 30] += 20
        stamp[24, 37] += 10
        for data in (stamp, apply_scale(stamp, 31, 2)):
            self.assertEqual(wing_pct(data, 0, 0), 20)
        # Moving the center moves the near edge of the wing annulus.
        self.assertEqual(wing_pct(stamp, 1, 0), 10)

    def test_detection_tracks_gains_and_losses_at_each_cut(self) -> None:
        a = np.array([3.0, 4.0, 5.0, 6.0, 7.0])
        b = np.array([5.0, 6.0, 4.0, 6.0, 7.0])
        results = counts(a, b)
        self.assertEqual(results["5"], {"control": 3, "combined": 4, "gained": 2, "lost": 1})
        self.assertEqual(results["4"], {"control": 4, "combined": 5, "gained": 1, "lost": 0})
        self.assertEqual(results["6"], {"control": 2, "combined": 3, "gained": 1, "lost": 0})
        with self.assertRaises(ValueError):
            counts(a, b[:-1])
        with self.assertRaises(ValueError):
            counts(a, np.full_like(a, np.nan))

    def test_detects_fixed_star_but_rejects_displaced_peak_and_hot_pixel(self) -> None:
        y, x = np.mgrid[:128, :128]
        sky = np.random.default_rng(3).normal(200, 2, size=x.shape)
        stars = (sky + 100 * np.exp(-((x - 47) ** 2 + (y - 53) ** 2) / 4)).astype(np.float32)
        stars[95, 80] = 500
        coords, heights = positions(stars)
        self.assertEqual(coords.tolist(), [[53, 47]])
        self.assertGreater(heights[0], 25)
        self.assertGreater(detect(stars, coords)[0], 6)
        self.assertLess(detect(np.roll(stars, 5, axis=1), coords)[0], 4)
