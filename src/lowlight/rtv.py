"""Relative total variation smoothing (Xu, Yan, Xia, Jia 2012) with an
optional per-pixel lambda.

Each iteration rewrites the RTV penalty as a weighted quadratic in the image
gradients (iteratively reweighted least squares) and solves the sparse system
(1 + L) S = I, where L is a five-point Laplacian with edge weights
lambda(p) * u * w. The weights follow the authors' released code (tsmooth.m):
lambda is halved, u = 1 / max(|d(G_sigma * S)|, eps) and
w = 1 / max(|grad S|, eps_s), sigma is halved after every iteration down to
0.5, four iterations by default. The Gaussian here uses symmetric borders
where the released code pads with zeros."""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from lowlight.filters import forward_diff, gaussian_kernel1d, separable_filter

EPS = 1e-3        # eps of eq. 8, fixed in the paper and the code
SHARPNESS = 0.02  # eps_s of eq. 9, the code's default


def kernel_radius(sigma):
    """tsmooth.m uses a kernel of size bitor(round(5 sigma), 1)."""
    return (int(np.floor(5.0 * sigma + 0.5)) | 1) // 2


def blur(x, sigma):
    return separable_filter(x, gaussian_kernel1d(sigma, kernel_radius(sigma)), border="symmetric")


def texture_weights(S, sigma, sharpness=SHARPNESS, eps=EPS):
    """edge weights u * w for the x and y differences of an h x w x c image."""
    fx = forward_diff(S, 1)
    fy = forward_diff(S, 0)
    w = 1.0 / np.maximum(np.sqrt(fx * fx + fy * fy).mean(axis=2), sharpness)
    smooth = blur(S, sigma)
    ux = 1.0 / np.maximum(np.abs(forward_diff(smooth, 1)).mean(axis=2), eps)
    uy = 1.0 / np.maximum(np.abs(forward_diff(smooth, 0)).mean(axis=2), eps)
    wx = ux * w
    wy = uy * w
    wx[:, -1] = 0.0
    wy[-1, :] = 0.0
    return wx, wy


def variation_ratio(S, sigma, eps=EPS):
    """windowed total variation over windowed inherent variation (eqs. 2 and 4
    of the paper), summed over x and y, averaged over channels. Large in
    texture and noise, close to 1 at structural edges."""
    S = S if S.ndim == 3 else S[..., None]
    fx = forward_diff(S, 1)
    fy = forward_diff(S, 0)
    total = (blur(np.abs(fx), sigma) + blur(np.abs(fy), sigma)).mean(axis=2)
    inherent = (np.abs(blur(fx, sigma)) + np.abs(blur(fy, sigma))).mean(axis=2)
    return total / (inherent + eps)


def edge_average(m):
    """per-pixel map -> values on the horizontal and vertical pixel edges."""
    mx = np.zeros_like(m)
    my = np.zeros_like(m)
    mx[:, :-1] = 0.5 * (m[:, :-1] + m[:, 1:])
    my[:-1] = 0.5 * (m[:-1] + m[1:])
    return mx, my


def solve_system(I, ex, ey):
    """solve (1 + Cx' diag(ex) Cx + Cy' diag(ey) Cy) s = I for every channel.
    ex[i, j] weights the edge (i, j)-(i, j+1), ey[i, j] the edge (i, j)-(i+1, j);
    both are zero on the last column/row. One LU factorisation serves all channels."""
    h, w, c = I.shape
    ex = ex.ravel()
    ey = ey.ravel()
    # west and north neighbours: the rolled-in entries come from the zero last column/row
    diag = 1.0 + ex + np.roll(ex, 1) + ey + np.roll(ey, w)
    A = sp.diags([diag, -ex[:-1], -ex[:-1], -ey[:-w], -ey[:-w]], [0, 1, -1, w, -w], format="csc")
    lu = splu(A, permc_spec="MMD_AT_PLUS_A")
    out = np.empty_like(I)
    for k in range(c):
        out[..., k] = lu.solve(I[..., k].ravel()).reshape(h, w)
    return out


def rtv(img, lam=0.01, sigma=3.0, n_iter=4, sharpness=SHARPNESS, lam_map=None, eps=EPS):
    """structure image of img (h x w or h x w x c, values in [0, 1]).

    lam_map scales lambda per pixel: None (constant), an h x w array, or a
    function f(S, sigma_t) -> h x w array evaluated on the current estimate at
    every iteration.

    RTV is not invariant to the image's intensity scale: for c > 0,
    rtv(c I, c^2 lam, sharpness=c eps_s, eps=c eps) = c rtv(I, lam, eps_s, eps),
    so with fixed lam, eps_s and eps a darker copy of an image is smoothed
    more (tests/test_rtv.py checks the identity)."""
    I = np.asarray(img, dtype=np.float64)
    squeeze = I.ndim == 2
    if squeeze:
        I = I[..., None]
    S = I.copy()
    sig = float(sigma)
    for _ in range(n_iter):
        wx, wy = texture_weights(S, sig, sharpness, eps)
        if lam_map is None:
            mx = my = 1.0
        else:
            m = lam_map(S, sig) if callable(lam_map) else np.asarray(lam_map, dtype=np.float64)
            mx, my = edge_average(m)
        S = solve_system(I, 0.5 * lam * mx * wx, 0.5 * lam * my * wy)
        sig = max(sig / 2.0, 0.5)
    return S[..., 0] if squeeze else S
