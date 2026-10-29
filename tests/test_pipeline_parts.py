import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lowlight.abc import abc_maximize
from lowlight.color import to_uint8
from lowlight.data import LOL_DIR, load_pair
from lowlight.fusion import FusionObjective, fuse
from lowlight.metrics.paper import fitness, ie, sd
from lowlight.retinex import gaussian_surround, msrcr, simplest_color_balance
from lowlight.rtv import rtv
from lowlight.variants import (exposure_normalised, exposure_scale, illumination_lambda_map, structure,
                                texture_lambda_map)


def dongb5_balance(img, low_clip, high_clip):
    """literal port of dongb5's simplestColorBalance loop, as the reference."""
    img = img.copy()
    total = img.shape[0] * img.shape[1]
    for i in range(img.shape[2]):
        unique, counts = np.unique(img[:, :, i], return_counts=True)
        current = 0
        for u, c in zip(unique, counts):
            if float(current) / total < low_clip:
                low_val = u
            if float(current) / total < high_clip:
                high_val = u
            current += c
        img[:, :, i] = np.maximum(np.minimum(img[:, :, i], high_val), low_val)
    return img


class RetinexTests(unittest.TestCase):
    def test_colour_balance_matches_the_reference_loop(self):
        img = np.random.default_rng(0).integers(0, 256, size=(30, 40, 3)).astype(np.uint8)
        self.assertTrue(np.array_equal(simplest_color_balance(img, 0.01, 0.99), dongb5_balance(img, 0.01, 0.99)))

    def test_wide_surround_keeps_a_constant(self):
        img = np.full((20, 30, 3), 7.0)
        self.assertLess(np.abs(gaussian_surround(img, 250) - 7.0).max(), 1e-9)

    @unittest.skipUnless(LOL_DIR.exists(), "LOL dataset not downloaded")
    def test_msrcr_reproduces_the_paper_column(self):
        low, _ = load_pair("our485/6")
        out = msrcr(low)
        self.assertLess(abs(sd(out) - 30.6476), 1e-4)
        self.assertLess(abs(ie(out) - 6.6234), 1.5e-4)


class ABCTests(unittest.TestCase):
    def test_finds_a_smooth_maximum(self):
        f = lambda v: -((v[0] - 0.3) ** 2 + (v[1] - 0.7) ** 2)
        x, best, info = abc_maximize(f, [0, 0], [1, 1], seed=1)
        self.assertLess(np.abs(x - [0.3, 0.7]).max(), 1e-3)
        self.assertGreaterEqual(info["n_evals"], 45 + 100 * 90)

    def test_finds_the_global_peak_of_a_multimodal_function(self):
        # many local maxima on [0, 1]^2, global maximum 2 at (0.5, 0.5)
        f = lambda v: 2 - sum(20 * (c - 0.5) ** 2 - np.cos(2 * np.pi * 10 * (c - 0.5)) + 1 for c in v) / 10
        x, best, _ = abc_maximize(f, [0, 0], [1, 1], seed=2)
        self.assertLess(np.abs(x - 0.5).max(), 0.01)

    def test_respects_bounds_and_is_reproducible(self):
        f = lambda v: v[0] + v[1]
        a = abc_maximize(f, [0, 0], [1, 1], max_iter=20, seed=3)
        b = abc_maximize(f, [0, 0], [1, 1], max_iter=20, seed=3)
        self.assertTrue(np.array_equal(a[0], b[0]))
        self.assertTrue(np.all(a[0] <= 1.0))


class FusionTests(unittest.TestCase):
    def test_fast_fitness_matches_the_metric_functions(self):
        rng = np.random.default_rng(4)
        M = rng.integers(0, 256, size=(40, 50, 3)).astype(np.uint8)
        C = rng.integers(0, 256, size=(40, 50, 3)).astype(np.uint8)
        objective = FusionObjective(M, C)
        for w in rng.uniform(0, 1, size=(10, 2)):
            ref = fitness(to_uint8(w[0] * M.astype(float) + w[1] * C.astype(float)))
            self.assertLess(abs(objective(w) - ref), 1e-4)

    def test_corrections(self):
        M = np.full((4, 4, 3), 100, dtype=np.uint8)
        C = np.full((4, 4, 3), 200, dtype=np.uint8)
        self.assertTrue(np.all(fuse(M, C, (0.5, 0.5), "normalize") == 150))
        self.assertTrue(np.all(fuse(M, C, (1.0, 1.0), "clip") == 255))
        ramp = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
        out = fuse(ramp, ramp, (0.3, 0.2), "stretch")
        self.assertEqual((out.min(), out.max()), (0, 255))


class VariantTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        img = np.full((48, 64, 3), 0.05)
        img[:, 32:] = 0.4
        self.img = np.clip(img + 0.01 * rng.normal(size=img.shape), 0, 1)
        self.low = to_uint8(255 * self.img)

    def test_illumination_map_favours_dark_regions(self):
        m = illumination_lambda_map(self.img, 2.0, 1.0)
        self.assertGreater(m[:, :20].mean(), 1.0)
        self.assertLess(m[:, 44:].mean(), 1.0)
        self.assertTrue(np.all((m >= 0.25) & (m <= 4.0)))

    def test_texture_map_favours_noise_over_edges(self):
        S = self.img
        m = texture_lambda_map(1.0)(S, 2.0)
        self.assertGreater(np.median(m[:, 4:24]), m[24, 31])

    def test_fixed_spec_is_plain_rtv(self):
        spec = {"kind": "fixed", "lam": 0.01, "sigma": 2.0}
        self.assertLess(np.abs(structure(self.low, spec) - rtv(self.low / 255.0, 0.01, 2.0)).max(), 1e-12)

    def test_multiscale_with_one_scale_is_fixed_rtv(self):
        spec = {"kind": "C", "lam": 0.01, "sigma": 2.0, "spread": 1.0}
        fixed = {"kind": "fixed", "lam": 0.01, "sigma": 2.0}
        self.assertLess(np.abs(structure(self.low, spec) - structure(self.low, fixed)).max(), 1e-9)

    def test_exposure_normalised_rtv_follows_the_exposure(self):
        ref = exposure_normalised(self.img, 0.01, 2.0)
        for k in (0.3, 2.5):
            self.assertLess(np.abs(exposure_normalised(k * self.img, 0.01, 2.0) / k - ref).max(), 1e-9)
        # and it equals fixed RTV with lambda and both eps rescaled by the exposure
        c = exposure_scale(self.img)
        fixed = rtv(self.img, 0.01 * c * c, 2.0, sharpness=0.02 * c, eps=1e-3 * c)
        self.assertLess(np.abs(ref - fixed).max(), 1e-9)

    def test_exposure_normalised_spec(self):
        spec = {"kind": "E", "lam": 0.01, "sigma": 2.0}
        self.assertLess(np.abs(structure(self.low, spec) - exposure_normalised(self.low / 255.0, 0.01, 2.0)).max(),
                        1e-12)


if __name__ == "__main__":
    unittest.main()
