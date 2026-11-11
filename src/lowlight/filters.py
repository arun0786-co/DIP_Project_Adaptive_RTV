"""Linear filtering primitives written with numpy: 1-d correlation with border
handling, separable Gaussian blur, and box means through integral images."""

import numpy as np

# border names used across the project -> numpy pad modes.
# reflect101 is OpenCV's default (no edge repeat), symmetric is MATLAB's
# 'symmetric', replicate repeats the edge value, zero pads with zeros.
_PAD_MODE = {"reflect101": "reflect", "symmetric": "symmetric",
             "replicate": "edge", "zero": "constant"}

# kernels longer than this are applied through the FFT
_DIRECT_MAX_TAPS = 64


def gaussian_kernel1d(sigma, radius):
    """normalised samples of exp(-x^2 / (2 sigma^2)) for x = -radius..radius."""
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-x * x / (2.0 * sigma * sigma))
    return k / k.sum()


def opencv_gaussian_radius(sigma):
    """radius cv2.GaussianBlur picks for float images when ksize=(0, 0):
    ksize = round(8 sigma + 1) | 1."""
    return (int(np.floor(sigma * 8 + 1 + 0.5)) | 1) // 2


def correlate1d(x, kernel, axis, border="reflect101"):
    """correlate x with an odd-length kernel along one axis, output the same
    size as x. Long kernels go through the FFT; the result is the same."""
    x = np.asarray(x, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)
    taps = kernel.size
    if taps % 2 != 1:
        raise ValueError("kernel length must be odd")
    r = taps // 2
    n = x.shape[axis]
    pad = [(0, 0)] * x.ndim
    pad[axis] = (r, r)
    xp = np.pad(x, pad, mode=_PAD_MODE[border])
    xp = np.moveaxis(xp, axis, -1)
    if taps <= _DIRECT_MAX_TAPS:
        out = np.zeros(xp.shape[:-1] + (n,))
        for k in range(taps):
            out += kernel[k] * xp[..., k:k + n]
    else:
        m = xp.shape[-1] + taps - 1
        nfft = 1 << (m - 1).bit_length()
        # correlation = convolution with the reversed kernel
        spec = np.fft.rfft(xp, nfft, axis=-1) * np.fft.rfft(kernel[::-1], nfft)
        full = np.fft.irfft(spec, nfft, axis=-1)
        out = full[..., taps - 1:taps - 1 + n]
    return np.moveaxis(out, -1, axis)


def separable_filter(img, kernel, border="reflect101"):
    """apply the same 1-d kernel along rows and columns (channels untouched)."""
    out = correlate1d(img, kernel, axis=0, border=border)
    return correlate1d(out, kernel, axis=1, border=border)


def gaussian_blur(img, sigma, radius=None, border="reflect101"):
    """separable Gaussian blur; radius defaults to ceil(3 sigma)."""
    if radius is None:
        radius = int(np.ceil(3.0 * sigma))
    return separable_filter(img, gaussian_kernel1d(sigma, radius), border)


def _window_sum(x, r, axis):
    """sum of x over i - r .. i + r along one axis, the window clipped to the array."""
    n = x.shape[axis]
    cum = np.cumsum(x, axis=axis)
    idx = np.arange(n)
    upper = np.take(cum, np.minimum(idx + r, n - 1), axis=axis)
    lower = np.take(cum, np.maximum(idx - r - 1, 0), axis=axis)
    shape = [1] * x.ndim
    shape[axis] = n
    return upper - lower * (idx - r - 1 >= 0).reshape(shape)


def box_sum(img, r):
    """sum over the (2r+1)^2 window around every pixel, the window clipped to
    the image (He et al.'s boxfilter). Works on 2-d or h x w x c arrays of any
    size, also smaller than the window."""
    img = np.asarray(img, dtype=np.float64)
    return _window_sum(_window_sum(img, r, 0), r, 1)


def box_mean(img, r):
    """mean over the (2r+1)^2 window, normalised by the number of pixels that
    fall inside the image."""
    h, w = np.shape(img)[:2]
    count = box_sum(np.ones((h, w)), r)
    if np.ndim(img) == 3:
        count = count[..., None]
    return box_sum(img, r) / count


def forward_diff(img, axis):
    """forward difference with a zero in the last row/column (RTV convention)."""
    d = np.zeros_like(img, dtype=np.float64)
    if axis == 1:
        d[:, :-1] = img[:, 1:] - img[:, :-1]
    else:
        d[:-1] = img[1:] - img[:-1]
    return d
