"""Classical denoisers in the place of RTV (results in results/results_denoise/): non-local means and BM3D,
with their strength set from the project's noise estimate. Both come from libraries
(scikit-image, the bm3d package), unlike the rest of the project."""

import numpy as np

from lowlight.color import to_uint8
from lowlight.variants import exposure_scale, normalised_noise_std

DENOISERS = ("nlm", "bm3d")


def noise_sigma(img):
    """the input's noise standard deviation in its own units ([0, 1]); nan when undefined."""
    return normalised_noise_std(img) * exposure_scale(img)


def denoise(low, kind, k=1.0):
    """denoised copy of a uint8 RGB image as uint8; strength k times the measured noise level."""
    x = np.asarray(low, dtype=np.float64) / 255.0
    s = noise_sigma(x)
    if not np.isfinite(s) or s <= 0.0:
        return np.asarray(low, dtype=np.uint8)
    if kind == "nlm":
        from skimage.restoration import denoise_nl_means
        y = denoise_nl_means(x, h=k * s, sigma=s, patch_size=5, patch_distance=6, fast_mode=True,
                             channel_axis=-1)
    elif kind == "bm3d":
        import bm3d
        y = bm3d.bm3d_rgb(x, sigma_psd=k * s)
    else:
        raise ValueError(f"unknown denoiser {kind!r}")
    return to_uint8(255.0 * np.clip(y, 0.0, 1.0))
