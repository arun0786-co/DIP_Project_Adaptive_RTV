"""NIQE (Mittal, Soundararajan, Bovik 2013), ported from the official MATLAB
release (computequality.m, computefeature.m, estimateaggdparam.m) with the
released pristine model (data/niqe_pristine_params.npz, converted from
modelparameters.mat). The second scale uses a port of MATLAB's imresize
(bicubic, antialiased), which the release relies on. Lower is better."""

from pathlib import Path

import numpy as np
from scipy.special import gamma

from lowlight.color import rgb2gray
from lowlight.filters import gaussian_kernel1d, separable_filter

_PARAMS = Path(__file__).resolve().parent / "data" / "niqe_pristine_params.npz"
_GAM = 0.2 + 0.001 * np.arange(9801)  # MATLAB 0.2:0.001:10
_R_GAM = gamma(2.0 / _GAM) ** 2 / (gamma(1.0 / _GAM) * gamma(3.0 / _GAM))
_SHIFTS = ((0, 1), (1, 0), (1, 1), (1, -1))
_model = None


def _cubic(x):
    ax = np.abs(x)
    ax2, ax3 = ax * ax, ax * ax * ax
    return ((1.5 * ax3 - 2.5 * ax2 + 1.0) * (ax <= 1)
            + (-0.5 * ax3 + 2.5 * ax2 - 4.0 * ax + 2.0) * ((ax > 1) & (ax <= 2)))


def _contributions(in_len, out_len, scale):
    width = 4.0
    if scale < 1:  # antialiasing: stretch the kernel
        kernel = lambda t: scale * _cubic(scale * t)
        width /= scale
    else:
        kernel = _cubic
    u = np.arange(1, out_len + 1) / scale + 0.5 * (1.0 - 1.0 / scale)
    left = np.floor(u - width / 2.0)
    taps = int(np.ceil(width)) + 2
    ind = left[:, None] + np.arange(taps)[None, :]
    w = kernel(u[:, None] - ind)
    w /= w.sum(axis=1, keepdims=True)
    mirror = np.concatenate([np.arange(in_len), np.arange(in_len - 1, -1, -1)])
    ind = mirror[np.mod(ind - 1, 2 * in_len).astype(int)]
    keep = np.any(w != 0, axis=0)
    return w[:, keep], ind[:, keep]


def imresize(img, scale):
    """MATLAB imresize(img, scale) for a 2-d double image, bicubic."""
    out = np.asarray(img, dtype=np.float64)
    for axis in (0, 1):
        n = out.shape[axis]
        w, ind = _contributions(n, int(np.ceil(n * scale)), scale)
        moved = np.moveaxis(out, axis, 0)
        res = np.einsum("ok,ok...->o...", w, moved[ind])
        out = np.moveaxis(res, 0, axis)
    return out


def _aggd(vec):
    """estimateaggdparam.m"""
    left = vec[vec < 0]
    right = vec[vec > 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        lstd = np.sqrt(np.mean(left * left)) if left.size else np.nan
        rstd = np.sqrt(np.mean(right * right)) if right.size else np.nan
        ghat = lstd / rstd
        rhat = np.mean(np.abs(vec)) ** 2 / np.mean(vec * vec)
        rnorm = rhat * (ghat ** 3 + 1) * (ghat + 1) / (ghat ** 2 + 1) ** 2
    if not np.isfinite(rnorm):
        return np.nan, np.nan, np.nan
    alpha = _GAM[np.argmin((_R_GAM - rnorm) ** 2)]
    k = np.sqrt(gamma(1.0 / alpha) / gamma(3.0 / alpha))
    return alpha, lstd * k, rstd * k


def _block_features(block):
    """computefeature.m: 18 features of one block of MSCN coefficients."""
    alpha, bl, br = _aggd(block.ravel())
    feat = [alpha, (bl + br) / 2.0]
    for shift in _SHIFTS:
        pair = (block * np.roll(block, shift, axis=(0, 1))).ravel()
        alpha, bl, br = _aggd(pair)
        mean = (br - bl) * gamma(2.0 / alpha) / gamma(1.0 / alpha)
        feat += [alpha, mean, bl, br]
    return feat


def niqe_gray(gray, block=96):
    """NIQE of a 2-d image with values in [0, 255]."""
    global _model
    if _model is None:
        p = np.load(_PARAMS)
        _model = (p["mu"], p["cov"])
    mu_p, cov_p = _model
    im = np.asarray(gray, dtype=np.float64)
    nr, nc = im.shape[0] // block, im.shape[1] // block
    im = im[:nr * block, :nc * block]
    window = gaussian_kernel1d(7.0 / 6.0, 3)
    feats = []
    for scale in (1, 2):
        mu = separable_filter(im, window, border="replicate")
        sigma = np.sqrt(np.abs(separable_filter(im * im, window, border="replicate") - mu * mu))
        mscn = (im - mu) / (sigma + 1.0)
        b = block // scale
        # blkproc order: blocks down the columns first (column-major)
        feats.append([_block_features(mscn[i * b:(i + 1) * b, j * b:(j + 1) * b])
                      for j in range(nc) for i in range(nr)])
        im = imresize(im, 0.5)
    feat = np.hstack([np.asarray(f, dtype=np.float64) for f in feats])
    ok = ~np.isnan(feat).any(axis=1)
    mu_d = np.nanmean(feat, axis=0)
    cov_d = np.cov(feat[ok], rowvar=False)
    diff = mu_p - mu_d
    return float(np.sqrt(diff @ np.linalg.pinv((cov_p + cov_d) / 2.0) @ diff))


def niqe(img):
    """NIQE of a uint8 RGB image (rgb2gray first, as the release does)."""
    return niqe_gray(rgb2gray(img) if np.ndim(img) == 3 else img)
