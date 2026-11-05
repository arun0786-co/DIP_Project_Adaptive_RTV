import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lowlight import api, cli, presets
from lowlight.data import read_rgb, write_rgb
from lowlight.fusion import fuse, noise_aware_ratio, ratio_weights
from lowlight.retinex import msrcr


def _low(h=48, w=64, seed=0):
    """a dark, noisy test image with a few edges."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w]
    base = 20.0 + 25.0 * (xx > w // 2) + 15.0 * (yy > h // 3)
    img = base[..., None] * np.array([1.0, 0.8, 0.6]) + rng.normal(0.0, 3.0, (h, w, 3))
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


class RatioTests(unittest.TestCase):
    def test_weights_give_the_ratio(self):
        for t in (0.05, 0.3, 0.5, 0.8, 1.0):
            w1, w2 = ratio_weights(t)
            self.assertAlmostEqual(w1 / (w1 + w2), t)
            self.assertEqual(max(w1, w2), 1.0)

    def test_fused_output_is_the_blend(self):
        rng = np.random.default_rng(1)
        m = rng.integers(0, 256, (8, 9, 3)).astype(np.uint8)
        c = rng.integers(0, 256, (8, 9, 3)).astype(np.uint8)
        out = fuse(m, c, ratio_weights(0.25), "normalize").astype(float)
        self.assertLessEqual(np.abs(out - (0.25 * m + 0.75 * c)).max(), 0.5 + 1e-9)

    def test_noisier_inputs_get_a_smaller_ratio(self):
        a, b, s_ref = presets.N_RATIO["a"], presets.N_RATIO["b"], presets.N_RATIO["s_ref"]
        ts = [noise_aware_ratio(s, a, b, s_ref) for s in (0.003, 0.01, 0.03, 0.1)]
        self.assertEqual(ts, sorted(ts, reverse=True))
        self.assertTrue(all(0.0 <= t <= 1.0 and abs(t / 0.05 - round(t / 0.05)) < 1e-9 for t in ts))


class ApiTests(unittest.TestCase):
    def test_every_classical_method_returns_an_image_of_the_input_size(self):
        low = _low()
        for method in api.METHODS:
            if method == "zero-dce":
                continue
            with self.subTest(method=method):
                out = api.enhance(low, method)
                self.assertEqual(out.dtype, np.uint8)
                self.assertEqual(out.shape, low.shape)
                self.assertGreater(out.mean(), low.mean())

    def test_switch_skips_rtv_only_on_clean_inputs(self):
        noisy = _low()
        clean = _low()
        clean[:] = np.round(np.median(_low().reshape(-1, 3), axis=0))  # flat: no noise at all
        clean[:, :32] //= 2
        self.assertTrue(np.array_equal(api.enhance(clean, "msrcr-auto"), msrcr(clean)))
        self.assertTrue(np.array_equal(api.enhance(noisy, "msrcr-auto"), api.enhance(noisy, "msrcr-n")))
        self.assertFalse(np.array_equal(msrcr(noisy), api.enhance(noisy, "msrcr-n")))

    def test_abc_methods_are_deterministic_for_a_seed(self):
        low = _low(seed=3)
        np.testing.assert_array_equal(api.enhance(low, "sun2022", seed=4), api.enhance(low, "sun2022", seed=4))

    def test_zero_dce_when_available(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch is not installed")
        from lowlight.zero_dce import WEIGHTS
        if not WEIGHTS.exists():
            self.skipTest("Zero-DCE weights not downloaded")
        out = api.enhance(_low(), "zero-dce")
        self.assertEqual(out.shape, (48, 64, 3))

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            api.enhance(_low().astype(float))
        with self.assertRaises(ValueError):
            api.enhance(_low()[..., 0])
        with self.assertRaises(ValueError):
            api.enhance(_low(), "no-such-method")


class CliTests(unittest.TestCase):
    def _run(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cli.main([str(a) for a in argv])
        return buf.getvalue()

    def test_enhance_a_file_and_a_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write_rgb(tmp / "in" / "a.png", _low())
            write_rgb(tmp / "in" / "b.png", _low(seed=1))
            self._run("enhance", tmp / "in" / "a.png", "-o", tmp / "one.png", "-m", "he")
            np.testing.assert_array_equal(read_rgb(tmp / "one.png"), api.enhance(_low(), "he"))
            self._run("enhance", tmp / "in", "-o", tmp / "out", "-m", "he")
            self.assertEqual(sorted(p.name for p in (tmp / "out").iterdir()), ["a.png", "b.png"])

    def test_large_inputs_are_downscaled(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write_rgb(tmp / "big.png", _low(90, 120))
            self._run("enhance", tmp / "big.png", "-o", tmp / "out.png", "-m", "he", "--max-side", 60)
            self.assertEqual(read_rgb(tmp / "out.png").shape, (45, 60, 3))

    def test_methods_and_metrics(self):
        self.assertIn("[default]", self._run("methods"))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            low, ref = _low(200, 300), _low(200, 300, seed=2)  # NIQE needs several 96 x 96 blocks
            write_rgb(tmp / "low.png", low)
            write_rgb(tmp / "ref.png", ref)
            write_rgb(tmp / "out.png", api.enhance(low, "he"))
            text = self._run("metrics", tmp / "out.png", "--reference", tmp / "ref.png", "--input", tmp / "low.png")
            names = [line.split()[0] for line in text.splitlines() if line and not line.startswith("LPIPS skipped")]
            for name in ("PSNR", "SSIM", "NIQE", "LOE", "SD", "IE", "AG"):
                self.assertIn(name, names)


if __name__ == "__main__":
    unittest.main()
