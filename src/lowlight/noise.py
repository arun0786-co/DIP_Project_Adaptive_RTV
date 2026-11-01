"""Noise level of an image, for the noise-aware RTV variant (N) and the
noise-aware fusion ratio.

The 3 x 3 kernel of Immerkaer (1996) cancels locally linear image content, so
its response is mostly noise: for i.i.d. noise of standard deviation s the
response has standard deviation 6 s. Immerkaer averages the absolute response,
which edges and texture inflate; we take the median absolute deviation instead
(scaled by 1.4826, consistent for Gaussian noise), which ignores the minority
of pixels on structure.

A window whose nine pixels are all black or all white is clipped and carries no
information about noise; when most of an image is black, such windows would
make the median zero. They can be left out (clipped_windows), and if fewer than
1% of the responses remain the estimate is undefined (nan)."""

import numpy as np

from lowlight.color import GRAY_WEIGHTS

KERNEL = np.array([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]])
MIN_SHARE = 0.01  # fewer usable responses than this share of the image: no estimate


def kernel_response(gray):
    """valid-mode correlation of a 2-d image with the Immerkaer kernel."""
    g = np.asarray(gray, dtype=np.float64)
    h, w = g.shape
    return sum(KERNEL[a, b] * g[a:h - 2 + a, b:w - 2 + b] for a in range(3) for b in range(3))


def _all_in_window(mask):
    """valid-mode 3 x 3 'all': True where every pixel of the window is True."""
    h, w = mask.shape
    return np.logical_and.reduce([mask[a:h - 2 + a, b:w - 2 + b] for a in range(3) for b in range(3)])


def clipped_windows(img):
    """mask of the 3 x 3 windows (valid mode, like kernel_response) whose nine pixels
    are all black (max(R, G, B) = 0) or all white (min(R, G, B) = 1); img is
    h x w x 3 in [0, 1]."""
    x = np.asarray(img, dtype=np.float64)
    return _all_in_window(x.max(axis=2) <= 0.0) | _all_in_window(x.min(axis=2) >= 1.0)


def noise_std(img, exclude=None):
    """robust noise standard deviation of a 2-d image or of the luminance of an
    h x w x 3 image, in the image's own units. Responses where exclude (a mask
    of the response's shape) is True are left out; nan if fewer than 1% remain."""
    x = np.asarray(img, dtype=np.float64)
    if x.ndim == 3:
        x = x @ np.asarray(GRAY_WEIGHTS)
    r = kernel_response(x)
    if exclude is not None:
        if np.count_nonzero(~exclude) < MIN_SHARE * r.size:
            return float("nan")
        r = r[~exclude]
    return float(1.4826 * np.median(np.abs(r - np.median(r))) / 6.0)
