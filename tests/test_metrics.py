import sys
import unittest
from pathlib import Path

import numpy as np
from skimage.metrics import structural_similarity

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lowlight.data import LOL_DIR, load_pair
from lowlight.metrics.fullref import psnr, ssim
from lowlight.metrics.loe import loe
from lowlight.metrics.niqe import imresize, niqe


class FullReferenceTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.a = rng.integers(0, 256, size=(40, 50, 3)).astype(np.uint8)
        self.b = np.clip(self.a + rng.normal(0, 10, size=self.a.shape), 0, 255).astype(np.uint8)

    def test_ssim_matches_skimage_gaussian_version(self):
        ref = structural_similarity(self.a, self.b, data_range=255, channel_axis=2, gaussian_weights=True,
                                    sigma=1.5, use_sample_covariance=False)
        self.assertAlmostEqual(ssim(self.a, self.b), ref, places=10)
        self.assertAlmostEqual(ssim(self.a, self.a), 1.0, places=12)

    def test_psnr_formula(self):
        mse = np.mean((self.a.astype(float) - self.b.astype(float)) ** 2)
        self.assertAlmostEqual(psnr(self.a, self.b), 10 * np.log10(255 ** 2 / mse), places=10)


class LOETests(unittest.TestCase):
    def setUp(self):
        self.img = np.random.default_rng(1).integers(0, 256, size=(100, 150, 3)).astype(np.uint8)

    def test_identity_and_monotone_maps_give_zero(self):
        self.assertEqual(loe(self.img, self.img), 0.0)
        brighter = (255 * (self.img / 255.0) ** 0.5).astype(np.float64)
        self.assertEqual(loe(self.img, brighter), 0.0)

    def test_inverted_lightness_gives_a_large_error(self):
        self.assertGreater(loe(self.img, 255 - self.img.astype(float)), 0.5 * (100 // 2) * (150 // 2))


class NIQETests(unittest.TestCase):
    def test_imresize_halves_a_ramp(self):
        ramp = np.tile(np.arange(16.0), (8, 1))
        out = imresize(ramp, 0.5)
        self.assertEqual(out.shape, (4, 8))
        # interior samples sit halfway between the two input pixels they replace
        self.assertTrue(np.allclose(out[:, 2:6], [4.5, 6.5, 8.5, 10.5]))

    @unittest.skipUnless(LOL_DIR.exists(), "LOL dataset not downloaded")
    def test_noise_raises_niqe(self):
        _, high = load_pair("eval15/1")
        noisy = np.clip(high + np.random.default_rng(2).normal(0, 25, size=high.shape), 0, 255).astype(np.uint8)
        self.assertGreater(niqe(noisy), niqe(high) + 1.0)


if __name__ == "__main__":
    unittest.main()
