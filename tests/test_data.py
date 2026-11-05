import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lowlight.data import (LOL_DIR, LOLV2_DIR, LOLV2_REAL_TUNE_SCENES, LOLV2_TUNE, SICE2_DIR, SICE2_LABEL_TURN,
                           SICE_DIR, SICE_LONG_SIDE, load_pair, lolv2_sets, lolv2_tune, mixed_tune, sice2_images,
                           sice_images, splits)


def thumb(img):
    """log luminance of a thumbnail of 8 x 8 block means, normalised to mean 0 and variance 1."""
    h, w = img.shape[0] // 8 * 8, img.shape[1] // 8 * 8
    g = np.log(img[:h, :w].mean(axis=2).reshape(h // 8, 8, w // 8, 8).mean(axis=(1, 3)) + 1.0)
    return (g - g.mean()) / g.std()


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


@unittest.skipUnless(LOL_DIR.exists() and (LOLV2_DIR / LOLV2_TUNE[1]).exists(),
                     "clean tune pairs not downloaded (tools/download_lolv2_test.py --tune)")
class CleanTuneTests(unittest.TestCase):
    def test_mixed_tune_set(self):
        clean = lolv2_tune()
        self.assertEqual(len(clean), 40)
        self.assertEqual(mixed_tune(), splits()["tune"] + clean)
        low, high = load_pair(clean[0])
        self.assertEqual(low.shape, high.shape)

    def test_no_clean_tune_reference_matches_a_test_reference(self):
        test = [thumb(load_pair(i)[1]) for i in lolv2_sets()["v2syn"]]
        self.assertFalse({i.split("/")[1] for i in lolv2_tune()} & {i.split("/")[1] for i in lolv2_sets()["v2syn"]})
        for image_id in lolv2_tune():
            t = thumb(load_pair(image_id)[1])
            self.assertLess(max(float((t * u).mean()) for u in test), 0.95, image_id)


@unittest.skipUnless(SICE_DIR.exists(), "SICE not downloaded (tools/download_sice_test.py)")
class SICETests(unittest.TestCase):
    def test_shots(self):
        ids = sice_images()
        self.assertEqual((len(ids), len({i.split("/")[1] for i in ids})), (176, 47))
        self.assertEqual(ids[:2], ["sice/sample_4/low1", "sice/sample_4/low2"])

    def test_shots_are_downscaled_like_their_reference(self):
        low, ref = load_pair(sice_images()[0])
        self.assertEqual(max(low.shape[:2]), SICE_LONG_SIDE)
        self.assertEqual(low.shape, ref.shape)


@unittest.skipUnless(SICE2_DIR.exists(), "SICE Part 2 not downloaded (tools/download_sice_part2.py)")
class SICE2Tests(unittest.TestCase):
    def test_zero_dce_test_shots(self):
        ids = sice2_images()
        self.assertEqual((len(ids), len({i.split("/")[1] for i in ids})), (767, 229))
        self.assertEqual(ids[:3], ["sice2/1/1", "sice2/1/2", "sice2/1/3"])

    def test_shots_are_downscaled_like_their_reference(self):
        low, ref = load_pair(sice2_images()[-1])
        self.assertEqual(max(low.shape[:2]), SICE_LONG_SIDE)
        self.assertEqual(low.shape, ref.shape)

    def test_turned_references_line_up_with_their_shots(self):
        for sequence in SICE2_LABEL_TURN:
            shots = [i for i in sice2_images() if i.split("/")[1] == sequence]
            low, ref = load_pair(shots[-1])
            self.assertEqual(low.shape, ref.shape)
            aligned = float((thumb(low) * thumb(ref)).mean())
            reversed_ = float((thumb(low) * thumb(np.rot90(ref, 2))).mean())  # the other 90-degree turn
            self.assertGreater(aligned, 0.8, sequence)
            self.assertGreater(aligned, reversed_ + 0.4, sequence)


if __name__ == "__main__":
    unittest.main()
