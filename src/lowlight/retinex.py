"""SSR, MSR and MSRCR as in the dongb5/Retinex Python code, whose defaults
(sigmas 15, 80, 250, alpha 125, beta 46) are the settings Sun et al. report,
plus the MSRCR variant whose illumination comes from RTV.

dongb5 steps: work on img + 1 in float, log10, Gaussian surround from
cv2.GaussianBlur (reflect-101 borders, radius 4 sigma), colour restoration
beta (log10(alpha I) - log10(sum_c I)), G (R C + b), per-channel min-max to
[0, 255], truncation to uint8, then clip each channel to its 1% and 99%
levels ("simplest colour balance", no re-stretch)."""

import numpy as np

from lowlight.filters import gaussian_blur, opencv_gaussian_radius


def gaussian_surround(img, sigma):
    return gaussian_blur(img, sigma, radius=opencv_gaussian_radius(sigma), border="reflect101")


def ssr_log(img_f, sigma):
    return np.log10(img_f) - np.log10(gaussian_surround(img_f, sigma))


def msr_log(img_f, sigmas):
    return sum(ssr_log(img_f, s) for s in sigmas) / len(sigmas)


def color_restoration(img_f, alpha, beta):
    return beta * (np.log10(alpha * img_f) - np.log10(img_f.sum(axis=2, keepdims=True)))


def simplest_color_balance(img, low_clip, high_clip):
    """clip each channel to the last level whose preceding cumulative share is
    below low_clip / high_clip (dongb5's loop, vectorised)."""
    out = img.copy()
    total = img.shape[0] * img.shape[1]
    for c in range(img.shape[2]):
        levels, counts = np.unique(img[..., c], return_counts=True)
        before = (np.cumsum(counts) - counts) / total
        low = levels[max(np.flatnonzero(before < low_clip).size - 1, 0)]
        high = levels[np.flatnonzero(before < high_clip)[-1]]
        out[..., c] = np.clip(img[..., c], low, high)
    return out


def msrcr_from_log(img, retinex, gain=5.0, offset=25.0, alpha=125.0, beta=46.0,
                   low_clip=0.01, high_clip=0.99):
    """finish MSRCR from a log-domain reflectance retinex (h x w x 3)."""
    img_f = np.asarray(img, dtype=np.float64) + 1.0
    out = gain * (retinex * color_restoration(img_f, alpha, beta) + offset)
    lo = out.min(axis=(0, 1), keepdims=True)
    hi = out.max(axis=(0, 1), keepdims=True)
    out = (out - lo) / np.maximum(hi - lo, 1e-12) * 255.0
    out = np.clip(out, 0, 255).astype(np.uint8)  # np.uint8 truncates, as in dongb5
    return simplest_color_balance(out, low_clip, high_clip)


def msrcr(img, sigmas=(15, 80, 250), **kwargs):
    """classic MSRCR with Gaussian surrounds."""
    img_f = np.asarray(img, dtype=np.float64) + 1.0
    return msrcr_from_log(img, msr_log(img_f, sigmas), **kwargs)


def msrcr_rtv(img, illumination, shared=False, **kwargs):
    """MSRCR with the surround replaced by an RTV structure image of the input
    (values in [0, 1], same shape as img). One illumination map stands in for
    every Gaussian scale, so the scale average is a single term. shared=True
    uses one map for the three channels, the channel mean of the structure
    image, so the reflectance keeps the colour of the input; this is what the
    figures of Sun et al. show (docs/reproduction_decisions.md)."""
    img_f = np.asarray(img, dtype=np.float64) + 1.0
    illumination = np.asarray(illumination, dtype=np.float64)
    if shared:
        illumination = illumination.mean(axis=2, keepdims=True)
    surround = 255.0 * illumination + 1.0
    retinex = np.log10(img_f) - np.log10(np.maximum(surround, 1e-6))
    return msrcr_from_log(img, retinex, **kwargs)
