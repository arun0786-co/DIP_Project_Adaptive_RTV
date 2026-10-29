"""LIME (Guo, Li, Ling 2017), a classical baseline.

The initial illumination is T_hat = max(R, G, B). It is refined by the
structure-aware smoothing of the paper's eq. 10, a weighted quadratic solved
once (no iterations):

    min_T |T_hat - T|^2 + alpha sum_d W_d (d T)^2 / (|d T_hat| + eps),
    W_d = 1 / (|G_sigma * d T_hat| + eps),  d in {horizontal, vertical},

which is the same sparse system as one RTV step (lowlight.rtv.solve_system),
with weights computed from T_hat instead of the current estimate. The result
is gamma-corrected and divided out: output = L / T^gamma. Settings from the
paper: alpha 0.15, sigma 2, gamma 0.8. The paper's optional BM3D denoising
step is not used; eps is not given in the paper (1e-3, as for RTV)."""

import numpy as np

from lowlight.color import to_uint8
from lowlight.filters import forward_diff
from lowlight.rtv import blur, solve_system


def illumination(low, alpha=0.15, sigma=2.0, eps=1e-3):
    """refined illumination map in [0, 1] of a uint8 image."""
    t_hat = np.asarray(low, dtype=np.float64).max(axis=2) / 255.0
    edges = []
    for axis in (1, 0):
        d = forward_diff(t_hat, axis)
        w = 1.0 / (np.abs(blur(d[..., None], sigma)[..., 0]) + eps) / (np.abs(d) + eps)
        edges.append(alpha * w)
    ex, ey = edges
    ex[:, -1] = 0.0
    ey[-1, :] = 0.0
    return solve_system(t_hat[..., None], ex, ey)[..., 0]


def lime(low, alpha=0.15, sigma=2.0, gamma=0.8, eps=1e-3):
    """enhanced uint8 image."""
    t = np.clip(illumination(low, alpha, sigma, eps), eps, 1.0) ** gamma
    return to_uint8(np.asarray(low, dtype=np.float64) / t[..., None])
