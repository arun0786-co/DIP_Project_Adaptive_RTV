"""Guided image filter (He, Sun, Tang 2013) and weighted guided image filter
(Li, Zheng, Zhu, Yao, Wu 2015), O(N) with box means."""

import numpy as np

from lowlight.filters import box_mean, gaussian_blur


def edge_aware_weight(G, dynamic_range=1.0, smooth_sigma=1.0):
    """Gamma_G of eq. 5 in Li et al.: (var3(p) + eps) * mean(1 / (var3 + eps)),
    var3 the variance in the 3x3 window, eps = (0.001 L)^2. Li et al. smooth it
    with a Gaussian of unstated size; we use sigma = smooth_sigma (0 = off)."""
    eps = (0.001 * dynamic_range) ** 2
    var3 = np.maximum(box_mean(G * G, 1) - box_mean(G, 1) ** 2, 0.0)
    gamma = (var3 + eps) * np.mean(1.0 / (var3 + eps))
    if smooth_sigma > 0:
        gamma = gaussian_blur(gamma, smooth_sigma, border="symmetric")
    return gamma


def guided_filter(G, X, radius, lam, weight=None):
    """filter X (2-d) guided by G. With weight (Gamma_G) the ridge penalty
    becomes lam / Gamma_G, which is the WGIF."""
    mean_g = box_mean(G, radius)
    mean_x = box_mean(X, radius)
    cov_gx = box_mean(G * X, radius) - mean_g * mean_x
    var_g = box_mean(G * G, radius) - mean_g * mean_g
    penalty = lam if weight is None else lam / weight
    a = cov_gx / (var_g + penalty)
    b = mean_x - a * mean_g
    return box_mean(a, radius) * G + box_mean(b, radius)


def wgif(G, X, radius, lam, dynamic_range=1.0, smooth_sigma=1.0):
    return guided_filter(G, X, radius, lam, edge_aware_weight(G, dynamic_range, smooth_sigma))


def wgif_rgb(img, radius=16, lam=1.0 / 128, smooth_sigma=1.0):
    """self-guided WGIF on each channel of an image scaled to [0, 1]."""
    x = np.asarray(img, dtype=np.float64)
    return np.stack([wgif(x[..., c], x[..., c], radius, lam, 1.0, smooth_sigma)
                     for c in range(x.shape[2])], axis=2)
