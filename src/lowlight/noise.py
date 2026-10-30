"""Noise level of an image, for the noise-aware RTV variant (N) and the
noise-aware fusion ratio.

The 3 x 3 kernel of Immerkaer (1996) cancels locally linear image content, so
its response is mostly noise: for i.i.d. noise of standard deviation s the
response has standard deviation 6 s. Immerkaer averages the absolute response,
which edges and texture inflate; we take the median absolute deviation instead
(scaled by 1.4826, consistent for Gaussian noise), which ignores the minority
of pixels on structure."""

import numpy as np

from lowlight.color import GRAY_WEIGHTS

KERNEL = np.array([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]])


def kernel_response(gray):
    """valid-mode correlation of a 2-d image with the Immerkaer kernel."""
    g = np.asarray(gray, dtype=np.float64)
    h, w = g.shape
    return sum(KERNEL[a, b] * g[a:h - 2 + a, b:w - 2 + b] for a in range(3) for b in range(3))


def noise_std(img):
    """robust noise standard deviation of a 2-d image or of the luminance of an
    h x w x 3 image, in the image's own units."""
    x = np.asarray(img, dtype=np.float64)
    if x.ndim == 3:
        x = x @ np.asarray(GRAY_WEIGHTS)
    r = kernel_response(x)
    return float(1.4826 * np.median(np.abs(r - np.median(r))) / 6.0)
