import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lowlight.fusion import noise_aware_ratio
from lowlight.noise import clipped_windows, kernel_response, noise_std
from lowlight.variants import exposure_normalised, noise_lambda_scale, noise_normalised, normalised_noise_std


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


class ClippedWindowTests(unittest.TestCase):
    def test_windows_inside_a_black_or_white_block(self):
        img = np.full((10, 12, 3), 0.5)
        img[:5, :6] = 0.0
        img[6:, 7:] = 1.0
        mask = clipped_windows(img)
        self.assertEqual(mask.shape, (8, 10))
        self.assertTrue(mask[:3, :4].all())     # windows wholly in the black block
        self.assertFalse(mask[3, :4].any())     # windows that reach row 5
        self.assertTrue(mask[6:, 7:].all())     # windows wholly in the white block
        self.assertEqual(int(mask.sum()), 3 * 4 + 2 * 3)

    def test_a_mostly_black_image_keeps_its_noise_estimate(self):
        rng = np.random.default_rng(5)
        img = np.zeros((200, 300, 3))
        img[:, 220:] = np.clip(0.3 + 0.02 * rng.normal(size=(200, 80, 1)), 0, 1)
        self.assertEqual(noise_std(img), 0.0)   # the median of the responses is zero
        self.assertAlmostEqual(noise_std(img, clipped_windows(img)), 0.02, delta=0.002)

    def test_an_all_black_image_has_no_estimate_and_n_falls_back_to_e(self):
        img = np.zeros((60, 80, 3))
        img[30, 40] = 0.2
        self.assertTrue(np.isnan(normalised_noise_std(img)))
        self.assertEqual(noise_lambda_scale(float("nan"), 0.03), 1.0)
        self.assertEqual(noise_aware_ratio(float("nan"), 0.1, -0.15, 0.03), 0.1)
        np.testing.assert_allclose(noise_normalised(img, 0.003, 3.0, 0.03), exposure_normalised(img, 0.003, 3.0))


class NoiseAwareRTVTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        img = np.full((48, 64, 3), 0.05)
        img[:, 32:] = 0.2
        self.img = np.clip(img + 0.01 * rng.normal(size=img.shape), 0, 1)

    def test_reference_noise_gives_variant_e(self):
        s_ref = normalised_noise_std(self.img)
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
        self.assertGreater(noise_lambda_scale(noise_std(noisy), 0.02), 1.0)
        self.assertLess(noise_lambda_scale(noise_std(clean), 0.02), 0.1)
        self.assertEqual(noise_lambda_scale(noise_std(flat), 0.02), 0.01)  # clipped at 1/100


if __name__ == "__main__":
    unittest.main()
