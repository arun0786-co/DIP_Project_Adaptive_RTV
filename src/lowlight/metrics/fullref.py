"""PSNR and SSIM against the normal-light reference, on uint8 RGB images.

SSIM follows Wang, Bovik, Sheikh, Simoncelli (2004): 11 x 11 Gaussian window
with sigma 1.5, K1 = 0.01, K2 = 0.03, L = 255, mean over the region where the
window fits ('valid'), computed per RGB channel and averaged."""

import numpy as np

from lowlight.filters import gaussian_kernel1d, separable_filter

_WINDOW = gaussian_kernel1d(1.5, 5)
_C1 = (0.01 * 255) ** 2
_C2 = (0.03 * 255) ** 2


def psnr(reference, image):
    diff = np.asarray(reference, dtype=np.float64) - np.asarray(image, dtype=np.float64)
    mse = np.mean(diff * diff)
    return float("inf") if mse == 0 else float(10.0 * np.log10(255.0 ** 2 / mse))


def _ssim_channel(x, y):
    f = lambda a: separable_filter(a, _WINDOW, border="symmetric")[5:-5, 5:-5]
    mx, my = f(x), f(y)
    vx = f(x * x) - mx * mx
    vy = f(y * y) - my * my
    cxy = f(x * y) - mx * my
    num = (2 * mx * my + _C1) * (2 * cxy + _C2)
    den = (mx * mx + my * my + _C1) * (vx + vy + _C2)
    return float(np.mean(num / den))


def ssim(reference, image):
    x = np.asarray(reference, dtype=np.float64)
    y = np.asarray(image, dtype=np.float64)
    if x.ndim == 2:
        return _ssim_channel(x, y)
    return float(np.mean([_ssim_channel(x[..., c], y[..., c]) for c in range(x.shape[2])]))
