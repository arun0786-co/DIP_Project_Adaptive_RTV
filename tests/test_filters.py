import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lowlight.filters import (box_mean, correlate1d, gaussian_blur, gaussian_kernel1d,
                              opencv_gaussian_radius)

# our border names -> scipy.ndimage modes
SCIPY_MODE = {"reflect101": "mirror", "symmetric": "reflect", "replicate": "nearest",
              "zero": "constant"}


class CorrelateTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(0).normal(size=(37, 53, 2))

    def test_matches_scipy_for_every_border(self):
        kernel = np.random.default_rng(1).normal(size=9)
        for border, mode in SCIPY_MODE.items():
            for axis in (0, 1):
                ours = correlate1d(self.x, kernel, axis, border)
                ref = ndimage.correlate1d(self.x, kernel, axis=axis, mode=mode, cval=0.0)
                self.assertLess(np.abs(ours - ref).max(), 1e-12, (border, axis))

    def test_fft_path_equals_direct_path(self):
        kernel = gaussian_kernel1d(9.0, 40)  # 81 taps -> fft path
        fft = correlate1d(self.x, kernel, 1, "reflect101")
        direct = sum(kernel[k] * np.pad(self.x, ((0, 0), (40, 40), (0, 0)), mode="reflect")[:, k:k + 53]
                     for k in range(81))
        self.assertLess(np.abs(fft - direct).max(), 1e-10)

    def test_kernel_wider_than_image_reflects_repeatedly(self):
        # reflect-101 is periodic with period 2(n-1); a constant stays constant
        x = np.full((5, 7), 3.0)
        out = gaussian_blur(x, 50.0, radius=200)
        self.assertLess(np.abs(out - 3.0).max(), 1e-10)

    def test_opencv_radius_rule(self):
        self.assertEqual(opencv_gaussian_radius(15), 60)
        self.assertEqual(opencv_gaussian_radius(80), 320)
        self.assertEqual(opencv_gaussian_radius(250), 1000)


class BoxTests(unittest.TestCase):
    def test_box_mean_matches_brute_force(self):
        x = np.random.default_rng(2).uniform(size=(20, 31))
        r = 3
        brute = np.zeros_like(x)
        for i in range(20):
            for j in range(31):
                brute[i, j] = x[max(i - r, 0):i + r + 1, max(j - r, 0):j + r + 1].mean()
        self.assertLess(np.abs(box_mean(x, r) - brute).max(), 1e-12)

    def test_box_mean_colour(self):
        x = np.random.default_rng(3).uniform(size=(15, 17, 3))
        for c in range(3):
            self.assertLess(np.abs(box_mean(x, 2)[..., c] - box_mean(x[..., c], 2)).max(), 1e-12)


if __name__ == "__main__":
    unittest.main()
