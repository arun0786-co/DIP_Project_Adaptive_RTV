import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lowlight.abc import abc_maximize
from lowlight.color import to_uint8
from lowlight.filters import box_mean, box_sum
from lowlight.fusion import FusionObjective
from lowlight.metrics.paper import ag, ie, sd
from lowlight.pipeline import PAPER, SunConfig, compensation_layer, enhance
from lowlight.retinex import msrcr_rtv, simplest_color_balance


class SharedIlluminationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.low = rng.integers(0, 60, size=(40, 48, 3)).astype(np.uint8)
        self.structure = np.clip(self.low / 255.0 + 0.01, 0, 1)

    def test_shared_map_is_the_channel_mean(self):
        mean = np.repeat(self.structure.mean(axis=2, keepdims=True), 3, axis=2)
        self.assertTrue(np.array_equal(msrcr_rtv(self.low, self.structure, shared=True), msrcr_rtv(self.low, mean)))

    def test_grey_structure_gives_the_same_result_either_way(self):
        grey = np.repeat(self.structure[..., :1], 3, axis=2)
        self.assertTrue(np.array_equal(msrcr_rtv(self.low, grey, shared=True), msrcr_rtv(self.low, grey)))

    def test_paper_config_skips_the_gamma_step(self):
        with_gamma = compensation_layer(self.low, self.structure, SunConfig(reading="shared", bf_sigma_color=200.0,
                                                                            bf_sigma_space=200.0))
        self.assertFalse(np.array_equal(compensation_layer(self.low, self.structure, PAPER), with_gamma))
        self.assertEqual(SunConfig().reading, "chain")  # the study's results depend on this default

    def test_colour_balance_without_a_low_clip(self):
        img = np.random.default_rng(1).integers(0, 256, size=(20, 20, 3)).astype(np.uint8)
        out = simplest_color_balance(img, 0.0, 0.99)
        self.assertEqual(out.min(), img.min())


class FitnessWeightTests(unittest.TestCase):
    def test_ag_weight(self):
        rng = np.random.default_rng(2)
        M = rng.integers(0, 256, size=(30, 36, 3)).astype(np.uint8)
        C = rng.integers(0, 256, size=(30, 36, 3)).astype(np.uint8)
        fused = to_uint8(0.613 * M.astype(float) + 0.287 * C.astype(float))
        for k in (1.0, 3.0, 3.0 * 2 ** 0.5):
            ref = (sd(fused) + ie(fused) + k * ag(fused)) / 3.0
            self.assertLess(abs(FusionObjective(M, C, k)((0.613, 0.287)) - ref), 1e-4)


class RobustnessTests(unittest.TestCase):
    def test_box_sum_on_an_image_smaller_than_the_window(self):
        x = np.random.default_rng(3).random((5, 7))
        brute = np.array([[x[max(i - 16, 0):i + 17, max(j - 16, 0):j + 17].sum() for j in range(7)] for i in range(5)])
        self.assertLess(np.abs(box_sum(x, 16) - brute).max(), 1e-12)
        self.assertLess(np.abs(box_mean(x, 16) - x.mean()).max(), 1e-12)

    def test_abc_with_zero_fitness_everywhere(self):
        x, best, _ = abc_maximize(lambda v: 0.0, [0, 0], [1, 1], max_iter=3, seed=0)
        self.assertEqual(best, 0.0)

    def test_pipeline_on_a_black_and_on_a_tiny_image(self):
        for cfg in (SunConfig(), PAPER):
            self.assertEqual(enhance(np.zeros((12, 14, 3), np.uint8), cfg=cfg)["output"].shape, (12, 14, 3))


class SharpnessTests(unittest.TestCase):
    def test_gradient_map_sums_to_ag(self):
        from experiments.paper_pipeline import _gradient
        rng = np.random.default_rng(1)
        img = rng.integers(0, 256, size=(30, 41, 3)).astype(np.uint8)
        h, w = img.shape[:2]
        self.assertAlmostEqual(_gradient(img).sum() / ((h - 1) * (w - 1)), ag(img), places=9)


if __name__ == "__main__":
    unittest.main()
