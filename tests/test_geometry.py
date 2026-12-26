import unittest

import numpy as np

from endocast._processing import _ellipsoid_crop, _full_resolution_precision


class FitTests(unittest.TestCase):
    def test_refined_center_can_fit_a_larger_ellipsoid(self):
        z, y, x = np.ogrid[:96, :96, :112]
        mask = ((z - 48) / 25) ** 2 + ((y - 48) / 29) ** 2 + ((x - 52) / 34) ** 2 <= 1
        mask[38:57, 38:57, 20:48] = False
        _, _, original = _ellipsoid_crop(mask, (1.0, 1.0, 1.0), factor=4,
                                         radius_scale=0.8, center_iterations=0)
        _, _, fitted = _ellipsoid_crop(mask, (1.0, 1.0, 1.0), factor=4,
                                       radius_scale=0.8, center_iterations=3)
        center = np.asarray(fitted["ellipsoid_center_working_zyx"])
        axes = np.asarray(fitted["ellipsoid_semiaxes_mm_zyx"])
        self.assertLess(abs(center[2] - 52), abs(fitted["sphere_center_working_zyx"][2] - 52))
        self.assertGreater(np.prod(axes), np.prod(original["ellipsoid_semiaxes_mm_zyx"]))
        self.assertGreaterEqual(_full_resolution_precision(mask, center, axes, np.ones(3)), 0.9)

    def test_precision_includes_outside_image_in_denominator(self):
        mask = np.ones((3, 3, 3), dtype=bool)
        self.assertAlmostEqual(
            _full_resolution_precision(mask, np.zeros(3), np.ones(3), np.ones(3)), 4 / 7)


if __name__ == "__main__":
    unittest.main()
