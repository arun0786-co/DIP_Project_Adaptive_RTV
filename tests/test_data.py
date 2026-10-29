import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lowlight.data import LOL_DIR, LOLV2_DIR, LOLV2_REAL_TUNE_SCENES, load_pair, lolv2_sets, splits


@unittest.skipUnless(LOL_DIR.exists(), "LOL not downloaded")
class SplitTests(unittest.TestCase):
    def test_splits_are_disjoint_and_sized(self):
        s = splits()
        self.assertEqual([len(s[k]) for k in ("paper10", "tune", "eval15", "holdout")], [10, 40, 15, 100])
        ids = [i for v in s.values() for i in v]
        self.assertEqual(len(ids), len(set(ids)))


@unittest.skipUnless(LOL_DIR.exists() and LOLV2_DIR.exists(), "LOL or LOL-v2 not downloaded")
class LOLv2Tests(unittest.TestCase):
    def test_excluded_images_share_the_reference_of_a_tune_image(self):
        tune = set(splits()["tune"])
        for stem, v1 in LOLV2_REAL_TUNE_SCENES.items():
            self.assertIn(v1, tune)
            self.assertTrue(np.array_equal(load_pair(f"v2real/{stem}")[1], load_pair(v1)[1]))

    def test_sets(self):
        s = lolv2_sets()
        self.assertEqual((len(s["v2real"]), len(s["v2syn"])), (91, 100))
        self.assertFalse({f"v2real/{k}" for k in LOLV2_REAL_TUNE_SCENES} & set(s["v2real"]))
        low, high = load_pair(s["v2syn"][0])
        self.assertEqual(low.shape, high.shape)


if __name__ == "__main__":
    unittest.main()
