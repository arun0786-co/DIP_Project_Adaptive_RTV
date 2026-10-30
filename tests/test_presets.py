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

    def test_default_method(self):
        self.assertEqual(presets.DEFAULT_METHOD, _json("final", "selected.json")["method"])
        self.assertEqual(api.DEFAULT, presets.DEFAULT_METHOD)


if __name__ == "__main__":
    unittest.main()
