"""SD, IE and AG exactly as Sun et al. (2022) computed them.

The equations in the paper are the textbook ones, but its numbers come from
these conventions (recovered by matching all ten "Original Image" rows of
tables 3 to 5 to LOL our485 images to 4 decimals; tests/test_paper_metrics.py checks it):
SD over all RGB values pooled (N-1), IE on rgb2gray, AG per channel with
central differences divided by (H-1)(W-1)."""

import numpy as np

from lowlight.color import rgb2gray


def sd(img):
    return float(np.std(np.asarray(img, dtype=np.float64), ddof=1))


def ie(img):
    gray = rgb2gray(img) if np.ndim(img) == 3 else np.asarray(img, dtype=np.uint8)
    hist = np.bincount(gray.ravel(), minlength=256)
    p = hist[hist > 0] / gray.size
    return float(-(p * np.log2(p)).sum())


def ag(img):
    x = np.asarray(img, dtype=np.float64)
    if x.ndim == 2:
        x = x[..., None]
    h, w = x.shape[:2]
    per_channel = []
    for c in range(x.shape[2]):
        gy, gx = np.gradient(x[..., c])
        per_channel.append(np.sqrt((gx * gx + gy * gy) / 2.0).sum() / ((h - 1) * (w - 1)))
    return float(np.mean(per_channel))


def paper_metrics(img):
    return {"SD": sd(img), "IE": ie(img), "AG": ag(img)}


def fitness(img):
    """the fusion objective of eq. 28."""
    return (sd(img) + ie(img) + ag(img)) / 3.0
