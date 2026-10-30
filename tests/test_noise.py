import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lowlight.noise import kernel_response, noise_std
from lowlight.variants import exposure_normalised, noise_lambda_scale, noise_normalised


class NoiseTests(unittest.TestCase):
    def test_flat_image_with_gaussian_noise(self):
        rng = np.random.default_rng(0)
        img = 0.4 + 0.02 * rng.normal(size=(200, 300))
        self.assertAlmostEqual(noise_std(img), 0.02, delta=0.001)

    def test_linear_ramp_has_no_response(self):
        yy, xx = np.mgrid[:40, :50]
        self.assertLess(np.abs(kernel_response(0.01 * xx + 0.02 * yy)).max(), 1e-12)

    def test_structure_barely_inflates_the_robust_estimate(self):
        # the kernel ignores anything constant along one axis, so use small squares
        rng = np.random.default_rng(1)
        img = np.zeros((200, 300))
        for y in range(0, 200, 10):
            for x in range(0, 300, 10):
                img[y:y + 2, x:x + 2] = 1.0
        img += 0.01 * rng.normal(size=img.shape)
        mean_abs = np.sqrt(np.pi / 2) * np.abs(kernel_response(img)).mean() / 6.0
        self.assertAlmostEqual(noise_std(img), 0.01, delta=0.003)
        self.assertGreater(mean_abs, 0.03)

    def test_colour_image_uses_luminance(self):
        rng = np.random.default_rng(2)
        img = 0.3 + 0.02 * rng.normal(size=(150, 150, 1)) * np.ones((1, 1, 3))
        self.assertAlmostEqual(noise_std(img), 0.02, delta=0.0015)


class NoiseAwareRTVTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        img = np.full((48, 64, 3), 0.05)
        img[:, 32:] = 0.2
        self.img = np.clip(img + 0.01 * rng.normal(size=img.shape), 0, 1)

    def test_reference_noise_gives_variant_e(self):
        s_ref = noise_std(self.img / (self.img.max(axis=2).mean() / 0.5))
        a = noise_normalised(self.img, 0.01, 2.0, s_ref)
        b = exposure_normalised(self.img, 0.01, 2.0)
        self.assertLess(np.abs(a - b).max(), 1e-9)

    def test_follows_the_exposure(self):
        ref = noise_normalised(self.img, 0.01, 2.0, 0.02)
        for k in (0.4, 3.0):
            self.assertLess(np.abs(noise_normalised(k * self.img, 0.01, 2.0, 0.02) / k - ref).max(), 1e-9)

    def test_cleaner_images_get_a_smaller_lambda(self):
        rng = np.random.default_rng(4)
        flat = np.full((64, 64), 0.5)
        noisy = flat + 0.04 * rng.normal(size=flat.shape)
        clean = flat + 0.004 * rng.normal(size=flat.shape)
        self.assertGreater(noise_lambda_scale(noisy, 0.02), 1.0)
        self.assertLess(noise_lambda_scale(clean, 0.02), 0.1)
        self.assertEqual(noise_lambda_scale(flat, 0.02), 0.01)  # clipped at 1/100


if __name__ == "__main__":
    unittest.main()
