import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lowlight.enhance_ops import bilateral_filter, bilateral_gamma, equalize_channel
from lowlight.guided import edge_aware_weight, guided_filter, wgif


class HistogramEqualizationTests(unittest.TestCase):
    def test_matches_cdf_formula(self):
        x = np.random.default_rng(0).integers(10, 60, size=(30, 40)).astype(np.uint8)
        out = equalize_channel(x)
        hist = np.bincount(x.ravel(), minlength=256)
        cdf = np.cumsum(hist)
        cmin = hist[hist > 0][0]
        for v in np.unique(x):
            expected = np.rint((cdf[v] - cmin) * 255.0 / (x.size - cmin))
            self.assertTrue(np.all(out[x == v] == expected))
        self.assertEqual(out.min(), 0)
        self.assertEqual(out.max(), 255)

    def test_constant_channel_is_unchanged(self):
        x = np.full((5, 6), 42, dtype=np.uint8)
        self.assertTrue(np.all(equalize_channel(x) == 42))


class BilateralTests(unittest.TestCase):
    def test_matches_brute_force(self):
        rng = np.random.default_rng(1)
        img = rng.integers(0, 256, size=(9, 11, 3)).astype(np.uint8)
        d, sc, ss = 5, 30.0, 2.0
        r = d // 2
        x = img.astype(np.float64)
        pad = np.pad(x, ((r, r), (r, r), (0, 0)), mode="reflect")
        ref = np.zeros_like(x)
        for i in range(9):
            for j in range(11):
                num = np.zeros(3)
                den = 0.0
                for dy in range(-r, r + 1):
                    for dx in range(-r, r + 1):
                        if dy * dy + dx * dx > r * r:
                            continue
                        q = pad[i + r + dy, j + r + dx]
                        dist = np.abs(q - x[i, j]).sum()
                        w = np.exp(-(dy * dy + dx * dx) / (2 * ss * ss) - dist * dist / (2 * sc * sc))
                        num += w * q
                        den += w
                ref[i, j] = num / den
        out = bilateral_filter(img, d, sc, ss)
        self.assertLessEqual(np.abs(out.astype(int) - np.rint(ref).astype(int)).max(), 1)

    def test_flat_image_is_unchanged(self):
        img = np.full((12, 12, 3), 90, dtype=np.uint8)
        self.assertTrue(np.all(bilateral_filter(img) == 90))


class GammaTests(unittest.TestCase):
    def test_printed_formula_values(self):
        img = np.array([[[40, 40, 40], [200, 200, 200]]], dtype=np.uint8)
        m = 120.0
        g_dark = 0.5 ** ((40 - m) / m)
        g_bright = 0.5 ** ((200 - m) / m)
        expected = [np.floor(255 * (40 / 255) ** g_dark + 0.5),
                    np.floor(255 * (1 - (1 - 200 / 255) ** g_bright) + 0.5)]
        out = bilateral_gamma(img)
        self.assertEqual(out[0, 0, 0], expected[0])
        self.assertEqual(out[0, 1, 0], expected[1])

    def test_printed_sign_darkens_both_branches(self):
        img = np.random.default_rng(2).integers(0, 256, size=(20, 20, 3)).astype(np.uint8)
        self.assertTrue(np.all(bilateral_gamma(img).astype(int) <= img.astype(int) + 1))


class GuidedFilterTests(unittest.TestCase):
    def test_matches_window_least_squares(self):
        rng = np.random.default_rng(3)
        G = rng.uniform(size=(8, 9))
        X = rng.uniform(size=(8, 9))
        r, lam = 1, 0.05
        a = np.zeros_like(G)
        b = np.zeros_like(G)
        for i in range(8):
            for j in range(9):
                g = G[max(i - r, 0):i + r + 1, max(j - r, 0):j + r + 1].ravel()
                x = X[max(i - r, 0):i + r + 1, max(j - r, 0):j + r + 1].ravel()
                cov = np.mean(g * x) - g.mean() * x.mean()
                a[i, j] = cov / (np.var(g) + lam)
                b[i, j] = x.mean() - a[i, j] * g.mean()
        ref = np.zeros_like(G)
        for i in range(8):
            for j in range(9):
                win = (slice(max(i - r, 0), i + r + 1), slice(max(j - r, 0), j + r + 1))
                ref[i, j] = a[win].mean() * G[i, j] + b[win].mean()
        self.assertLess(np.abs(guided_filter(G, X, r, lam) - ref).max(), 1e-12)

    def test_unit_weight_gives_the_plain_filter(self):
        rng = np.random.default_rng(4)
        G = rng.uniform(size=(20, 20))
        self.assertLess(np.abs(guided_filter(G, G, 2, 0.01, np.ones_like(G)) - guided_filter(G, G, 2, 0.01)).max(),
                        1e-14)

    def test_weight_is_larger_on_edges(self):
        G = np.zeros((40, 40))
        G[:, 20:] = 1.0
        G += 0.01 * np.random.default_rng(5).normal(size=G.shape)
        weight = edge_aware_weight(G, smooth_sigma=0)
        # Gamma is relative to the whole image; where nearly everything is
        # flat noise the flat pixels sit near 1, edges far above
        self.assertGreater(weight[20, 19], 100 * np.median(weight[:, 3:15]))

    def test_tiny_lambda_returns_the_guide(self):
        G = np.random.default_rng(6).uniform(size=(16, 16))
        self.assertLess(np.abs(wgif(G, G, 2, 1e-12) - G).max(), 1e-6)


if __name__ == "__main__":
    unittest.main()
