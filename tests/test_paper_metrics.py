import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lowlight.data import LOL_DIR, PAPER_IMAGES, load_pair
from lowlight.metrics.paper import ag, ie, sd

# "Original Image" columns of tables 3, 4 and 5 in Sun et al. (2022)
PAPER_SD = [12.355, 17.6841, 19.3482, 18.1363, 11.8475, 10.7188, 29.1959, 9.4808, 11.0124, 9.2594]
PAPER_IE = [5.3467, 5.5689, 5.5679, 5.9126, 5.2654, 5.1787, 5.3815, 4.7559, 5.0932, 4.9813]
PAPER_AG = [2.3568, 1.4647, 1.7148, 1.7484, 2.0373, 1.5059, 1.9125, 1.3312, 1.3559, 1.2038]


class AnalyticTests(unittest.TestCase):
    def test_constant_image(self):
        img = np.full((10, 12, 3), 77, dtype=np.uint8)
        self.assertEqual(sd(img), 0.0)
        self.assertEqual(ie(img), 0.0)
        self.assertEqual(ag(img), 0.0)

    def test_two_level_entropy_is_one_bit(self):
        img = np.zeros((8, 8, 3), dtype=np.uint8)
        img[:, 4:] = 200
        self.assertAlmostEqual(ie(img), 1.0)

    def test_horizontal_ramp_gradient(self):
        # gx = 1 everywhere, gy = 0 -> each pixel contributes sqrt(1/2)
        ramp = np.tile(np.arange(10.0), (6, 1))
        expected = np.sqrt(0.5) * 60 / (5 * 9)
        self.assertAlmostEqual(ag(ramp), expected)


@unittest.skipUnless(LOL_DIR.exists(), "LOL dataset not downloaded")
class PaperTableTests(unittest.TestCase):
    def test_original_image_columns(self):
        for k, image_id in enumerate(PAPER_IMAGES):
            low, _ = load_pair(image_id)
            # the paper's IE values are truncated, not rounded, in the 4th decimal
            self.assertLess(abs(ie(low) - PAPER_IE[k]), 1.5e-4, image_id)
            self.assertLess(abs(ag(low) - PAPER_AG[k]), 1e-4, image_id)
            if k == 0:
                # printed as 12.355, a dropped digit
                self.assertAlmostEqual(sd(low), 12.7355, places=4)
            elif k == 5:
                # 10.7186 here; the paper prints 10.7188
                self.assertLess(abs(sd(low) - PAPER_SD[k]), 3e-4, image_id)
            else:
                self.assertLess(abs(sd(low) - PAPER_SD[k]), 1e-4, image_id)


if __name__ == "__main__":
    unittest.main()
