"""LOL dataset access and the fixed image splits used in every experiment."""

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
LOL_DIR = ROOT / "data" / "lol_dataset"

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


def load_pair(image_id):
    split, stem = image_id.split("/")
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


def _numeric(image_id):
    split, stem = image_id.split("/")
    return split, int(stem)
