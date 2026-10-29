import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lowlight.lime import illumination, lime
from lowlight.zero_dce import WEIGHTS, zero_dce


class LIMETests(unittest.TestCase):
    def test_constant_image_keeps_its_illumination(self):
        low = np.full((20, 30, 3), 51, dtype=np.uint8)
        self.assertLess(np.abs(illumination(low) - 0.2).max(), 1e-9)
        # output = L / T^0.8 = 0.2^0.2
        self.assertTrue(np.all(np.abs(lime(low).astype(float) - 255 * 0.2 ** 0.2) <= 0.5))

    def test_illumination_is_smooth_but_keeps_a_step(self):
        rng = np.random.default_rng(0)
        low = np.full((48, 64, 3), 20.0)
        low[:, 32:] = 120.0
        low = np.clip(low + rng.normal(0, 4, low.shape), 0, 255).astype(np.uint8)
        t = illumination(low)
        self.assertLess(t[:, 4:28].std(), 0.5 * (low[:, 4:28].max(axis=2) / 255.0).std())
        self.assertGreater(t[:, 36:60].mean() - t[:, 4:28].mean(), 0.3)


@unittest.skipUnless(WEIGHTS.exists(), "Zero-DCE weights not downloaded (tools/download_zero_dce.sh)")
class ZeroDCETests(unittest.TestCase):
    def test_brightens_a_dark_image(self):
        rng = np.random.default_rng(1)
        low = rng.integers(5, 40, size=(32, 48, 3)).astype(np.uint8)
        out = zero_dce(low)
        self.assertEqual(out.shape, low.shape)
        self.assertGreater(out.mean(), 2 * low.mean())


if __name__ == "__main__":
    unittest.main()
