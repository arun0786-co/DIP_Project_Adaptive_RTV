import csv
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lowlight import api, presets
from lowlight.data import LOL_DIR, load_pair
from lowlight.finishing import CURRENT, blend, finish, msrcr_raw, ramp_weight
from lowlight.metrics.fullref import ssim
from lowlight.retinex import msrcr
from lowlight.variants import skips_rtv


def _low(seed=0, h=48, w=64):
    rng = np.random.default_rng(seed)
    base = np.linspace(10, 60, w)[None, :, None] * np.ones((h, 1, 3))
    return np.clip(base + rng.normal(0, 6, (h, w, 3)), 0, 255).astype(np.uint8)


class FinishingTests(unittest.TestCase):
    def test_current_setting_is_msrcr(self):
        low = _low()
        np.testing.assert_array_equal(finish(msrcr_raw(low), **CURRENT), msrcr(low))

    def test_restretch_uses_the_full_range(self):
        out = finish(msrcr_raw(_low(1)), **presets.BLEND_FINISH)
        for c in range(3):
            self.assertEqual((out[..., c].min(), out[..., c].max()), (0, 255))

    def test_equal_thresholds_give_the_hard_switch(self):
        tau = presets.SWITCH_TAU
        for s in (1e-4, tau * 0.99, tau, tau * 3, float("nan")):
            self.assertEqual(ramp_weight(s, tau, tau), float(skips_rtv(s, tau)))

    def test_ramp_is_monotone_and_on_the_grid(self):
        lo, hi = presets.BLEND_TAU_LO, presets.BLEND_TAU_HI
        ws = [ramp_weight(s, lo, hi) for s in np.geomspace(lo / 2, hi * 2, 40)]
        self.assertEqual((ws[0], ws[-1]), (1.0, 0.0))
        self.assertTrue(all(a >= b for a, b in zip(ws, ws[1:])))
        self.assertTrue(all(abs(w * 20 - round(w * 20)) < 1e-9 for w in ws))

    def test_blend_endpoints(self):
        a, b = _low(2), _low(3)
        np.testing.assert_array_equal(blend(a, b, 1.0), a)
        np.testing.assert_array_equal(blend(a, b, 0.0), b)


@unittest.skipUnless(LOL_DIR.exists(), "LOL not downloaded (see Data in README.md)")
class AgreementTests(unittest.TestCase):
    def test_command_reproduces_the_evaluated_rows(self):
        path = ROOT / "results" / "results_improve" / "test" / "per_image.csv"
        with open(path, newline="") as f:
            rows = {r["image"]: float(r["SSIM"]) for r in csv.DictReader(f) if r["method"] == "+ both"}
        for image_id in ("eval15/1", "eval15/22", "v2syn/r1915909et"):
            low, high = load_pair(image_id)
            self.assertAlmostEqual(ssim(high, api.enhance(low, "msrcr-blend")), rows[image_id], places=12)


if __name__ == "__main__":
    unittest.main()
