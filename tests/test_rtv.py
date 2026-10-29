import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lowlight.rtv import rtv, solve_system, texture_weights, variation_ratio


def energy(S, I, ex, ey):
    dx = S[:, 1:] - S[:, :-1]
    dy = S[1:] - S[:-1]
    return ((S - I) ** 2).sum() + (ex[:, :-1, None] * dx ** 2).sum() + (ey[:-1, :, None] * dy ** 2).sum()


def textured_step(h=48, w=64, seed=0):
    """left half dark, right half bright, both covered by a fine checkerboard."""
    img = np.full((h, w), 0.25)
    img[:, w // 2:] = 0.75
    yy, xx = np.mgrid[:h, :w]
    img += 0.08 * np.where((yy + xx) % 2 == 0, 1.0, -1.0)
    img += 0.005 * np.random.default_rng(seed).normal(size=(h, w))
    return img


class SolverTests(unittest.TestCase):
    def test_solution_minimises_the_quadratic_energy(self):
        rng = np.random.default_rng(1)
        I = rng.uniform(size=(9, 11, 2))
        ex = rng.uniform(0, 3, size=(9, 11))
        ey = rng.uniform(0, 3, size=(9, 11))
        ex[:, -1] = 0
        ey[-1, :] = 0
        S = solve_system(I, ex, ey)
        e0 = energy(S, I, ex, ey)
        for _ in range(20):
            d = 1e-3 * rng.normal(size=S.shape)
            self.assertGreater(energy(S + d, I, ex, ey), e0)

    def test_solution_matches_dense_normal_equations(self):
        rng = np.random.default_rng(2)
        h, w = 6, 7
        I = rng.uniform(size=(h, w, 1))
        ex = rng.uniform(0, 2, size=(h, w))
        ey = rng.uniform(0, 2, size=(h, w))
        ex[:, -1] = 0
        ey[-1, :] = 0
        A = np.eye(h * w)
        for i in range(h):
            for j in range(w):
                p = i * w + j
                for q, wt in (((i * w + j + 1), ex[i, j]), (((i + 1) * w + j), ey[i, j])):
                    if wt == 0:
                        continue
                    A[p, p] += wt
                    A[q, q] += wt
                    A[p, q] -= wt
                    A[q, p] -= wt
        dense = np.linalg.solve(A, I[..., 0].ravel()).reshape(h, w)
        self.assertLess(np.abs(solve_system(I, ex, ey)[..., 0] - dense).max(), 1e-12)


class RTVTests(unittest.TestCase):
    def test_constant_image_is_unchanged(self):
        img = np.full((20, 30, 3), 0.4)
        self.assertLess(np.abs(rtv(img) - 0.4).max(), 1e-12)

    def test_tiny_lambda_returns_input(self):
        img = textured_step()
        self.assertLess(np.abs(rtv(img, lam=1e-9) - img).max(), 1e-6)

    def test_removes_texture_and_keeps_the_step(self):
        img = textured_step()
        out = rtv(img, lam=0.01, sigma=3.0)
        left, right = out[:, 8:24], out[:, 40:56]
        self.assertLess(left.std(), 0.2 * img[:, 8:24].std())
        self.assertLess(right.std(), 0.2 * img[:, 40:56].std())
        self.assertGreater(right.mean() - left.mean(), 0.4)

    def test_constant_map_equals_scalar_lambda(self):
        img = textured_step()
        a = rtv(img, lam=0.01)
        b = rtv(img, lam=0.005, lam_map=np.full(img.shape, 2.0))
        self.assertLess(np.abs(a - b).max(), 1e-10)

    def test_larger_lambda_smooths_more(self):
        img = textured_step()
        tv = [np.abs(np.diff(rtv(img, lam=lam), axis=1)).sum() for lam in (0.002, 0.01, 0.05)]
        self.assertGreater(tv[0], tv[1])
        self.assertGreater(tv[1], tv[2])

    def test_weights_zero_on_last_row_and_column(self):
        wx, wy = texture_weights(textured_step()[..., None], 2.0)
        self.assertTrue(np.all(wx[:, -1] == 0))
        self.assertTrue(np.all(wy[-1, :] == 0))


class ScaleTests(unittest.TestCase):
    def test_scaling_law(self):
        # rtv(c I, c^2 lam, c eps_s, c eps) = c rtv(I, lam, eps_s, eps)
        img = textured_step()
        ref = rtv(img, lam=0.01, sigma=3.0)
        for c in (0.1, 0.37, 4.0):
            out = rtv(c * img, lam=0.01 * c * c, sigma=3.0, sharpness=0.02 * c, eps=1e-3 * c)
            self.assertLess(np.abs(out / c - ref).max(), 1e-9)

    def test_fixed_lambda_smooths_a_darker_copy_more(self):
        img = textured_step()
        kept = []
        for c in (1.0, 0.25, 0.0625):
            out = rtv(c * img, lam=0.01, sigma=3.0) / c
            kept.append(np.abs(np.diff(out, axis=1)).sum() / np.abs(np.diff(img, axis=1)).sum())
        self.assertGreater(kept[0], kept[1])
        self.assertGreater(kept[1], kept[2])


class RatioTests(unittest.TestCase):
    def test_noise_scores_high_and_a_clean_edge_scores_near_one(self):
        noise = np.random.default_rng(3).normal(0.5, 0.05, size=(64, 64))
        self.assertGreater(np.median(variation_ratio(noise, 2.0)), 2.0)
        step = np.zeros((64, 64))
        step[:, 32:] = 1.0
        self.assertLess(variation_ratio(step, 2.0)[32, 31], 1.05)


if __name__ == "__main__":
    unittest.main()
