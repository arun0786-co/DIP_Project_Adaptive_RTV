"""The last step of MSRCR made tunable, and a smooth version of msrcr-auto's switch
(docs/improvements_protocol.md).

MSRCR (lowlight.retinex) stretches each channel to [0, 255] and then clips it to
its 1% and 99% levels without stretching again, so its output uses only part of
the range and looks washed out. finish() redoes that last step with adjustable
clipping, an optional re-stretch and a colour-strength factor; with
(0.01, 0.99, False, 1.0) it is the current MSRCR exactly."""

import numpy as np

from lowlight.color import GRAY_WEIGHTS, to_uint8
from lowlight.retinex import msrcr, simplest_color_balance

CURRENT = {"p_lo": 0.01, "p_hi": 0.99, "restretch": False, "sat": 1.0}


def msrcr_raw(img):
    """MSRCR of a uint8 image before its colour balance (no clipping)."""
    return msrcr(img, low_clip=0.0, high_clip=1.0)


def finish(raw, p_lo=0.01, p_hi=0.99, restretch=False, sat=1.0):
    """the last step of MSRCR on msrcr_raw's output: clip each channel to its p_lo and p_hi levels,
    optionally stretch the clipped range back to [0, 255], then scale the colour by sat around the luma."""
    out = simplest_color_balance(np.asarray(raw, dtype=np.uint8), p_lo, p_hi)
    if not restretch and sat == 1.0:
        return out
    x = out.astype(np.float64)
    if restretch:
        lo = x.min(axis=(0, 1), keepdims=True)
        hi = x.max(axis=(0, 1), keepdims=True)
        x = (x - lo) * (255.0 / np.maximum(hi - lo, 1.0))
    if sat != 1.0:
        y = (x @ np.asarray(GRAY_WEIGHTS))[..., None]
        x = y + sat * (x - y)
    return to_uint8(x)


def ramp_weight(s, tau_lo, tau_hi):
    """share of MSRCR of the input (the unsmoothed branch) for noise level s: 1 below tau_lo, 0 above
    tau_hi, linear in ln s between, rounded to the 0.05 grid; 0 (keep RTV) when s is undefined.
    tau_lo == tau_hi is the hard switch of msrcr-auto (s < tau: 1, otherwise 0)."""
    if not np.isfinite(s):
        return 0.0
    if tau_hi <= tau_lo:
        return 1.0 if s < tau_lo else 0.0
    w = (np.log(tau_hi) - np.log(max(s, 1e-12))) / (np.log(tau_hi) - np.log(tau_lo))
    return round(round(float(np.clip(w, 0.0, 1.0)) / 0.05) * 0.05, 2)


def blend(unsmoothed, smoothed, w):
    """w unsmoothed + (1 - w) smoothed, as uint8."""
    if w <= 0.0:
        return np.asarray(smoothed, dtype=np.uint8)
    if w >= 1.0:
        return np.asarray(unsmoothed, dtype=np.uint8)
    return to_uint8(w * np.asarray(unsmoothed, np.float64) + (1.0 - w) * np.asarray(smoothed, np.float64))


def colourfulness(img):
    """Hasler and Suesstrunk (2003): spread and mean of the opponent channels rg and yb."""
    x = np.asarray(img, dtype=np.float64)
    rg = x[..., 0] - x[..., 1]
    yb = 0.5 * (x[..., 0] + x[..., 1]) - x[..., 2]
    return float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))


def luma_std(img):
    """contrast: standard deviation of the BT.601 luma."""
    return float((np.asarray(img, dtype=np.float64) @ np.asarray(GRAY_WEIGHTS)).std())
