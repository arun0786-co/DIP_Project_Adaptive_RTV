"""Colour and type helpers shared by every stage."""

import numpy as np

# MATLAB rgb2gray coefficients (BT.601 luma)
GRAY_WEIGHTS = (0.298936021293775, 0.587043074451121, 0.114020904255103)


def round_half_up(x):
    """MATLAB rounding (half away from zero) for non-negative arrays."""
    return np.floor(np.asarray(x, dtype=np.float64) + 0.5)


def to_uint8(x):
    """clip to [0, 255] and round the way MATLAB's uint8() does."""
    return round_half_up(np.clip(x, 0.0, 255.0)).astype(np.uint8)


def rgb2gray(img):
    """MATLAB rgb2gray on a uint8 image: weighted sum, rounded to uint8."""
    x = np.asarray(img, dtype=np.float64)
    r, g, b = GRAY_WEIGHTS
    return to_uint8(r * x[..., 0] + g * x[..., 1] + b * x[..., 2])


def max_channel(img):
    """per-pixel max over RGB (the V of HSV, the usual Retinex lightness)."""
    return np.asarray(img).max(axis=2)
