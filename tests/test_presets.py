import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lowlight import api, presets

RESULTS = ROOT / "results"


def _json(*parts):
    return json.loads(RESULTS.joinpath(*parts).read_text())


class PresetTests(unittest.TestCase):
    """the constants of lowlight.presets are the ones the experiments selected on the tune set."""

    def test_rtv_settings(self):
        self.assertEqual(presets.TUNED_RTV, _json("grid", "selected.json")["tuned"])
        self.assertEqual(presets.N_RTV, _json("tune_noise", "selected.json")["N"])
        self.assertEqual(presets.PAPER_RTV, _json("tune_variants", "selected.json")["default"])

    def test_noise_aware_ratio(self):
        rule = _json("fusion_analysis", "noise_rule.json")
        expected = {"a": rule["rules"]["N"]["a"], "b": rule["rules"]["N"]["b"], "s_ref": rule["s_ref"]}
        self.assertEqual(presets.N_RATIO, expected)
        self.assertEqual(presets.N_RATIO["s_ref"], presets.N_RTV["sigma_ref"])

    def test_switch_threshold(self):
        self.assertEqual(presets.SWITCH_TAU, _json("switch", "selected.json")["tau"])
        self.assertEqual(_json("switch", "selected.json")["s_ref"], presets.N_RTV["sigma_ref"])

    def test_blend_settings(self):
        sel = json.loads((ROOT / "results" / "results_improve" / "tune_ramp" / "selected.json").read_text())
        self.assertEqual(presets.BLEND_FINISH, sel["finishes"]["new"])
        self.assertEqual(presets.BLEND_FINISH, json.loads((ROOT / "results" / "results_improve" / "tune_finish" /
                                                           "selected.json").read_text())["finish"])
        self.assertEqual((presets.BLEND_TAU_LO, presets.BLEND_TAU_HI),
                         (sel["ramps"]["new"]["tau_lo"], sel["ramps"]["new"]["tau_hi"]))

    def test_default_method(self):
        self.assertEqual(presets.DEFAULT_METHOD, "msrcr-blend")
        # the default before the improvements of dip_report.pdf, Section 4.6
        self.assertEqual(_json("switch", "selected.json")["default"], "msrcr-auto")
        self.assertEqual(api.DEFAULT, presets.DEFAULT_METHOD)
        # the choice before the fifth amendment, among the two methods built on N
        self.assertEqual(_json("final", "selected.json")["method"], "msrcr-n")


if __name__ == "__main__":
    unittest.main()
