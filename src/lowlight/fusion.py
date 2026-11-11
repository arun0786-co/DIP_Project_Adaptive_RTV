"""Weighted fusion of the main feature layer M and the compensation layer C.

The fitness (eq. 28) is evaluated on uint8(w1 M + w2 C): with saturation the
fitness has an interior maximum, as in fig. 7 of Sun et al.; without it the
fitness would grow with the weights. The paper's "intensity correction" box
is not described, so the final output offers three readings."""

import numpy as np

from lowlight.color import GRAY_WEIGHTS, round_half_up, to_uint8

CORRECTIONS = ("clip", "normalize", "stretch")


class FusionObjective:
    """(SD + IE + AG) / 3 of the saturated fused image, with the same
    conventions as lowlight.metrics.paper. ABC calls this ~9000 times per
    image, so it works in place on float32 buffers. The pixel values are
    integers and the gradients half-integers, so float32 holds them exactly;
    only the final square roots and sums carry float32 rounding (~1e-6).
    ag_weight multiplies AG: 1 is eq. 28 with the tables' AG (mean over the
    channels); the paper's fig. 7 is matched only when AG weighs 3 to 4.2 times
    as much (summed over the channels, lowlight.pipeline.PAPER)."""

    def __init__(self, main, comp, ag_weight=1.0):
        self.ag_weight = float(ag_weight)
        self.M = np.asarray(main, dtype=np.float32)
        self.C = np.asarray(comp, dtype=np.float32)
        h, w, _ = self.M.shape
        self.n = self.M.size
        self.norm = 3.0 * (h - 1) * (w - 1)
        self.x = np.empty_like(self.M)
        self.tmp = np.empty_like(self.M)
        self.gx = np.empty_like(self.M)
        self.gy = np.empty_like(self.M)
        self.gray = np.empty((h, w), dtype=np.float32)

    def fused(self, weights):
        """the saturated fused image as float64 (same values as uint8)."""
        x = np.asarray(weights[0] * np.asarray(self.M, np.float64) + weights[1] * np.asarray(self.C, np.float64))
        return round_half_up(np.clip(x, 0.0, 255.0))

    def __call__(self, weights):
        x, tmp, gx, gy = self.x, self.tmp, self.gx, self.gy
        np.multiply(self.M, np.float32(weights[0]), out=x)
        np.multiply(self.C, np.float32(weights[1]), out=tmp)
        x += tmp
        np.clip(x, 0.0, 255.0, out=x)
        x += 0.5
        np.floor(x, out=x)

        # integer pixels: x^2 <= 65025 is exact in float32, the sums are float64
        s1 = x.sum(dtype=np.float64)
        np.multiply(x, x, out=tmp)
        s2 = tmp.sum(dtype=np.float64)
        sd = np.sqrt(max(s2 - s1 * s1 / self.n, 0.0) / (self.n - 1))

        # float32 gray can differ from float64 only for sums within ~1e-5 of
        # a .5 tie, a handful of pixels per image
        r, g, b = GRAY_WEIGHTS
        gray = self.gray
        np.multiply(x[..., 0], np.float32(r), out=gray)
        gray += np.float32(g) * x[..., 1]
        gray += np.float32(b) * x[..., 2]
        gray += 0.5
        np.floor(gray, out=gray)
        hist = np.bincount(gray.astype(np.intp).ravel(), minlength=256)
        p = hist[hist > 0] / gray.size
        ie = -(p * np.log2(p)).sum()

        np.subtract(x[:, 2:], x[:, :-2], out=gx[:, 1:-1])
        gx[:, 1:-1] *= 0.5
        np.subtract(x[:, 1], x[:, 0], out=gx[:, 0])
        np.subtract(x[:, -1], x[:, -2], out=gx[:, -1])
        np.subtract(x[2:], x[:-2], out=gy[1:-1])
        gy[1:-1] *= 0.5
        np.subtract(x[1], x[0], out=gy[0])
        np.subtract(x[-1], x[-2], out=gy[-1])
        np.multiply(gx, gx, out=gx)
        np.multiply(gy, gy, out=gy)
        gx += gy
        gx *= 0.5
        np.sqrt(gx, out=gx)
        ag = gx.sum(dtype=np.float64) / self.norm
        return float((sd + ie + self.ag_weight * ag) / 3.0)


def ratio_weights(t):
    """the point of the [0, 1]^2 weight box's edge with w1 / (w1 + w2) = t; with the
    "normalize" correction the output is then t M + (1 - t) C."""
    return (1.0, (1.0 - t) / t) if t >= 0.5 else (t / (1.0 - t), 1.0)


def noise_aware_ratio(noise, a, b, s_ref):
    """t = clip(a + b ln(noise / s_ref), 0, 1), rounded to the 0.05 grid it was fitted on
    (experiments.fusion_analysis): noisier inputs take more of the smoother compensation layer.
    An undefined noise level (nan) counts as s_ref."""
    noise = noise if np.isfinite(noise) else s_ref
    t = float(np.clip(a + b * np.log(max(noise, 1e-6) / s_ref), 0.0, 1.0))
    return round(round(t / 0.05) * 0.05, 2)


def fuse(main, comp, weights, correction="normalize"):
    """final output for weights (w1, w2).

    clip      : uint8(w1 M + w2 C), the image the fitness sees
    normalize : uint8((w1 M + w2 C) / (w1 + w2)), a convex blend
    stretch   : min-max stretch of w1 M + w2 C to [0, 255]"""
    w1, w2 = weights
    x = w1 * np.asarray(main, dtype=np.float64) + w2 * np.asarray(comp, dtype=np.float64)
    if correction == "clip":
        return to_uint8(x)
    if correction == "normalize":
        return to_uint8(x / max(w1 + w2, 1e-12))
    if correction == "stretch":
        lo, hi = x.min(), x.max()
        return to_uint8((x - lo) * (255.0 / max(hi - lo, 1e-12)))
    raise ValueError(f"unknown correction {correction!r}")
