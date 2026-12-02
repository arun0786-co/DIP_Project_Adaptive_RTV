"""LOL dataset access, the fixed image splits used in every experiment, the
LOL-v2 test sets used for the cross-dataset check, the clean LOL-v2 tune pairs
of the fifth amendment, and the SICE test shots."""

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
LOL_DIR = ROOT / "data" / "lol_dataset"
LOLV2_DIR = ROOT / "data" / "lolv2"   # LOL-v2 test folders (see Data in README.md)
LOLV2_SETS = {"v2real": "real", "v2syn": "synthetic"}
# fifth amendment: 40 LOL-v2 synthetic training pairs, the clean half of the mixed tune set
# (see Data in README.md)
LOLV2_TUNE = ("v2syntrain", "synthetic_train")
SICE_DIR = ROOT / "data" / "sice"     # SICE Part 1 test scenes (see Data in README.md)
SICE_LONG_SIDE = 600                  # SICE shots are up to 4000 x 3000; area-downscaled like LOL's size
SICE2_DIR = ROOT / "data" / "sice2"   # SICE Part 2, Zero-DCE's test shots (see Data in README.md)
# SICE Part 2 references stored rotated by 90 degrees relative to their shots, and the turn that aligns
# them (each unambiguous; tests/test_data.py checks the alignment)
SICE2_LABEL_TURN = {"127": Image.Transpose.ROTATE_90, "169": Image.Transpose.ROTATE_90,
                    "193": Image.Transpose.ROTATE_90, "194": Image.Transpose.ROTATE_90,
                    "195": Image.Transpose.ROTATE_90, "208": Image.Transpose.ROTATE_90,
                    "212": Image.Transpose.ROTATE_270}

# 91 of the 100 LOL-v2 real test pairs share their normal-light image with a LOL-v1 pair
# (40 are the same pair). These nine share it with an image of our tune split, so the
# cross-dataset check leaves them out (tests/test_data.py checks the list).
LOLV2_REAL_TUNE_SCENES = {"00694": "our485/694", "00695": "our485/694", "00702": "our485/702",
                          "00703": "our485/702", "00704": "our485/702", "00731": "our485/731",
                          "00732": "our485/731", "00741": "our485/741", "00742": "our485/741"}

# the ten images in tables 3 to 5 of Sun et al. (2022), in table order
PAPER_IMAGES = ["our485/6", "our485/26", "our485/40", "our485/44", "our485/59",
                "our485/80", "our485/101", "our485/106", "our485/112", "our485/123"]

SPLIT_SEED = 2026
N_TUNE = 40
N_HOLDOUT = 100


def read_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"))


def write_rgb(path, img):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(img, dtype=np.uint8)).save(path)


def image_ids(split):
    """ids like 'eval15/1' for 'eval15' or 'our485', sorted numerically."""
    files = (LOL_DIR / split / "low").glob("*.png")
    return [f"{split}/{f.stem}" for f in sorted(files, key=lambda f: int(f.stem))]


def _sice_image(path, turn=None):
    img = Image.open(path).convert("RGB")
    if turn is not None:
        img = img.transpose(turn)
    scale = SICE_LONG_SIDE / max(img.size)
    size = (round(img.size[0] * scale), round(img.size[1] * scale))
    return np.asarray(img.resize(size, Image.Resampling.BOX))


def load_pair(image_id):
    """(low, reference) as uint8 RGB. ids: 'our485/6', 'eval15/1', 'v2real/00690',
    'v2syn/r00816405t', 'sice/sample_4/low1'."""
    if image_id.startswith("sice/"):
        _, scene, shot = image_id.split("/")
        return _sice_image(SICE_DIR / scene / f"{shot}.jpg"), _sice_image(SICE_DIR / scene / "label.jpg")
    if image_id.startswith("sice2/"):
        _, sequence, shot = image_id.split("/")
        label = next((SICE2_DIR / "Label").glob(f"{sequence}.*"))  # .JPG, .jpg or .PNG
        return _sice_image(SICE2_DIR / sequence / f"{shot}.JPG"), _sice_image(label, SICE2_LABEL_TURN.get(sequence))
    split, stem = image_id.split("/")
    if split in LOLV2_SETS or split == LOLV2_TUNE[0]:
        folder = LOLV2_DIR / LOLV2_SETS.get(split, LOLV2_TUNE[1])
        return read_rgb(folder / "low" / f"{stem}.png"), read_rgb(folder / "normal" / f"{stem}.png")
    low = read_rgb(LOL_DIR / split / "low" / f"{stem}.png")
    high = read_rgb(LOL_DIR / split / "high" / f"{stem}.png")
    return low, high


def splits():
    """fixed, disjoint image sets.

    paper10 : the ten images Sun et al. report (reproduction check only)
    tune    : our485 images used to choose lambda, sigma and variant settings
    eval15  : the official LOL test split (primary test set)
    holdout : further our485 images for statistical power, never tuned on
    """
    rest = [i for i in image_ids("our485") if i not in PAPER_IMAGES]
    order = np.random.default_rng(SPLIT_SEED).permutation(len(rest))
    tune = sorted((rest[k] for k in order[:N_TUNE]), key=_numeric)
    holdout = sorted((rest[k] for k in order[N_TUNE:N_TUNE + N_HOLDOUT]), key=_numeric)
    return {"paper10": list(PAPER_IMAGES), "tune": tune,
            "eval15": image_ids("eval15"), "holdout": holdout}


def lolv2_sets():
    """LOL-v2 test sets (Yang et al. 2021), never used for tuning.

    v2real : real test pairs, without the nine whose scene is in our tune split (91)
    v2syn  : synthetic test pairs (100)"""
    out = {}
    for name, folder in LOLV2_SETS.items():
        stems = sorted(f.stem for f in (LOLV2_DIR / folder / "low").glob("*.png"))
        out[name] = [f"{name}/{s}" for s in stems if s not in LOLV2_REAL_TUNE_SCENES or name != "v2real"]
    return out


def lolv2_tune():
    """the 40 clean LOL-v2 synthetic training pairs added to the tune set in the fifth amendment."""
    name, folder = LOLV2_TUNE
    return [f"{name}/{f.stem}" for f in sorted((LOLV2_DIR / folder / "low").glob("*.png"))]


def mixed_tune():
    """the fifth amendment's tune set: the 40 LOL tune images and the 40 clean LOL-v2 pairs."""
    return splits()["tune"] + lolv2_tune()


def sice_images():
    """every SICE test shot (low*.jpg), by scene and shot number. The numbers do not order the
    exposures reliably; experiments.sice keeps the under-exposed shots by brightness."""
    scenes = sorted((p for p in SICE_DIR.iterdir() if p.is_dir()), key=lambda p: int(p.name.split("_")[1]))
    return [f"sice/{s.name}/{f.stem}" for s in scenes
            for f in sorted(s.glob("low*.jpg"), key=lambda f: int(f.stem[3:]))]


def sice2_images():
    """the SICE Part 2 shots Zero-DCE was tested on, by sequence and shot number (1 is the darkest)."""
    sequences = sorted((p for p in SICE2_DIR.iterdir() if p.is_dir() and p.name != "Label"),
                       key=lambda p: int(p.name))
    return [f"sice2/{s.name}/{f.stem}" for s in sequences for f in sorted(s.glob("*.JPG"), key=lambda f: int(f.stem))]


def _numeric(image_id):
    split, stem = image_id.split("/")
    return split, int(stem)
