"""Verify the span algorithm against explicit pointwise projection."""

import unittest

import numpy as np

from samefield.integration.coverage import count_coverage, footprint, projected


class Coverage(unittest.TestCase):
    def test_coverage_matches_direct_projection(self) -> None:
        width, height = 80, 60
        x, y = np.meshgrid(np.arange(width), np.arange(height))
        coords = np.stack([x.ravel(), y.ravel(), np.ones(height * width)])
        expected = np.zeros((height, width), np.int16)
        matrices = [
            np.eye(3),
            np.array([[1.0, 0.0, -3.0], [0.0, 1.0, 4.0], [0.0, 0.0, 1.0]]),
            np.array([[-1.0, 0.0, width - 1.0], [0.0, -1.0, height - 1.0], [0.0, 0.0, 1.0]]),
            np.array([[0.999, 0.035, 2.6], [-0.035, 0.999, -1.3], [0.0001, 0.0003, 1.0]]),
            np.array([[0.0, -1.0, 49.0], [-1.0, 0.0, 60.0], [0.0, 0.0, 1.0]]),
        ]
        for transform in matrices:
            uvw = transform @ coords
            u, v = uvw[:2] / uvw[2]
            mask = ((u >= 0) & (u < width) & (v >= 0) & (v < height)).reshape(height, width)
            start, end = footprint(transform, width, height)
            np.testing.assert_array_equal((x >= start[:, None]) & (x < end[:, None]), mask)
            expected += mask
        np.testing.assert_array_equal(count_coverage(matrices, width, height), expected)
        with self.assertRaises(ValueError):
            footprint(-np.eye(3), width, height)
        with self.assertRaises(ValueError):
            count_coverage([], width, height)

    def test_projection_inverts_before_cropping(self) -> None:
        m = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, -10.0], [0.0, 0.0, 1.0]])
        point = (17 + 25, 19 + 36)
        self.assertEqual(projected(m, point, origin=(17, 19)), (20, 46))
