"""Histogram equalization, bilateral filter and the bilateral gamma correction.

HE and the bilateral filter follow OpenCV's definitions (equalizeHist and
bilateralFilter), the versions a Python implementation of Sun et al. would
most likely call. The gamma correction is eq. 24 of Sun et al. as printed."""

import numpy as np

from lowlight.color import to_uint8


def equalize_channel(channel):
    """8-bit histogram equalization: s = round(255 (cdf - cdf_min) / (N - cdf_min))."""
    channel = np.asarray(channel, dtype=np.uint8)
    hist = np.bincount(channel.ravel(), minlength=256)
    first = int(np.flatnonzero(hist)[0])
    total = channel.size
    if hist[first] == total:
        return np.full_like(channel, first)
    cdf = np.cumsum(hist)
    lut = np.rint((cdf - hist[first]) * (255.0 / (total - hist[first])))
    lut[:first] = 0
    return np.clip(lut, 0, 255).astype(np.uint8)[channel]


def equalize_rgb(img):
    """HE applied to each RGB channel separately."""
    return np.stack([equalize_channel(img[..., c]) for c in range(img.shape[2])], axis=2)


def bilateral_filter(img, d=9, sigma_color=75.0, sigma_space=75.0):
    """OpenCV-style bilateral filter of a uint8 colour image: circular window
    of radius d // 2, range weight on the L1 colour distance, reflect-101 borders."""
    x = np.asarray(img, dtype=np.float64)
    h, w = x.shape[:2]
    radius = max(d // 2, 1)
    pad = np.pad(x, ((radius, radius), (radius, radius), (0, 0)), mode="reflect")
    space_coeff = -0.5 / (sigma_space * sigma_space)
    color_coeff = -0.5 / (sigma_color * sigma_color)
    num = np.zeros_like(x)
    den = np.zeros((h, w))
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            r2 = dy * dy + dx * dx
            if np.sqrt(r2) > radius:
                continue
            nb = pad[radius + dy:radius + dy + h, radius + dx:radius + dx + w]
            dist = np.abs(nb - x).sum(axis=2)
            wgt = np.exp(r2 * space_coeff + dist * dist * color_coeff)
            num += wgt[..., None] * nb
            den += wgt
    return np.clip(np.rint(num / den[..., None]), 0, 255).astype(np.uint8)


def bilateral_gamma(img, sign=1.0):
    """eq. 24 of Sun et al.: g = 0.5 ** (sign * (I - m) / m) with m the image
    mean, O = F**g where I <= 128 and 1 - (1 - F)**g elsewhere, F = I / 255.
    sign = 1 is the formula as printed; sign = -1 flips the exponent."""
    I = np.asarray(img, dtype=np.float64)
    F = I / 255.0
    m = I.mean()
    g = 0.5 ** (sign * (I - m) / m)
    out = np.where(I <= 128, F ** g, 1.0 - (1.0 - F) ** g)
    return to_uint8(255.0 * out)
