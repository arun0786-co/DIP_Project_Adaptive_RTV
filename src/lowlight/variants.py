"""The RTV variants of the proposal, each a drop-in replacement for the
fixed-parameter RTV step. A method is a dict ("spec") so it can be logged.

fixed : RTV with one (lambda, sigma) for every pixel (the paper; also the
        grid-tuned baseline)
A     : illumination-adaptive lambda(p): darker input regions (lower SNR)
        get more smoothing. lambda(p) = lambda * clip((b_g / b(p))^kappa, 1/c, c)
        with b the Gaussian-blurred max(R, G, B) of the input and b_g its
        geometric mean, so the log-average lambda stays lambda.
B     : texture-adaptive lambda(p) from RTV's own windowed variation ratio
        r = D / L of the current estimate (large in texture and noise, near 1 at
        structural edges): lambda(p) = lambda * clip((r(p) / r_g)^kappa, 1/c, c),
        recomputed at every iteration.
C     : multi-scale: RTV at (lambda / rho, sigma / rho), (lambda, sigma) and
        (lambda rho, sigma rho), fused per pixel in the log domain. The weights
        come from an edge confidence e in [0, 1] (normalised gradient magnitude
        of the blurred input times the structure ratio L / D): Bernstein weights
        (e^2, 2e(1-e), (1-e)^2) for (fine, middle, coarse), so confident edges
        take the fine scale and texture or flat noise the coarse one.
        weights="equal" is the plain geometric mean (ablation C0).
D     : C with the lambda map of A or B inside every scale.
E     : exposure-normalised RTV (added after the study above): the input is
        divided by c = mean(max(R, G, B)) / 0.5 before RTV and the result is
        multiplied by c. This equals RTV with (c^2 lambda, c eps_s, c eps), so
        every input is smoothed as if it were normally exposed and
        E(k I) = k E(I). With "spread", the equal-weight multi-scale fusion
        (C0) runs on the normalised input.
N     : noise-aware E (added after E failed on clean synthetic inputs): lambda
        is also scaled by (s / s_ref)^gamma, s the noise standard deviation of
        the normalised input (lowlight.noise; fully clipped windows left out) and
        s_ref its median over the tune
        set, clipped to [1/100, 4]. A darker real capture is noisier after
        normalisation and is smoothed more; a clean image is barely smoothed.
        N(k I) = k N(I) still holds.
none  : no RTV; the compensation layer is built from the input (ablation).

Every per-pixel lambda keeps the RTV system sparse and symmetric positive
definite, so A and B cost the same as fixed RTV; C and D cost three runs."""

import numpy as np

from lowlight.color import max_channel
from lowlight.filters import forward_diff
from lowlight.noise import clipped_windows, noise_std
from lowlight.rtv import blur, rtv, variation_ratio

CLIP = 4.0          # lambda(p) stays within [lambda / 4, 4 lambda]
FLOOR = 1.0 / 255   # brightness floor for variants A and E
LOG_EPS = 1.0 / 255
EXPOSURE_REF = 0.5  # mean max(R, G, B) that variant E maps every input to
NOISE_CLIP = (0.01, 4.0)  # variant N: lambda stays within [lambda / 100, 4 lambda]


def _geometric_mean(x):
    return float(np.exp(np.mean(np.log(x))))


def illumination_lambda_map(img, sigma, kappa, clip=CLIP):
    """variant A multiplier from the input image (h x w x 3 in [0, 1])."""
    b = np.maximum(blur(max_channel(img)[..., None], sigma)[..., 0], FLOOR)
    return np.clip((_geometric_mean(b) / b) ** kappa, 1.0 / clip, clip)


def texture_lambda_map(kappa, clip=CLIP):
    """variant B multiplier, evaluated on the current RTV estimate."""
    def lam_map(S, sigma):
        r = np.maximum(variation_ratio(S, sigma), 1e-6)
        return np.clip((r / _geometric_mean(r)) ** kappa, 1.0 / clip, clip)
    return lam_map


def edge_confidence(img, sigma):
    """1 on clear structural edges, 0 in flat or textured regions."""
    v = max_channel(img)[..., None]
    smooth = blur(v, sigma)[..., 0]
    grad = np.hypot(forward_diff(smooth, 1), forward_diff(smooth, 0))
    strength = np.clip(grad / max(np.percentile(grad, 95), 1e-8), 0.0, 1.0)
    structure = np.clip(1.0 / np.maximum(variation_ratio(v, sigma), 1.0), 0.0, 1.0)
    return blur((strength * structure)[..., None], 1.0)[..., 0]


def _lambda_map(spec, img, sigma):
    base = spec.get("base")
    if base == "A":
        return illumination_lambda_map(img, sigma, spec["kappa"])
    if base == "B":
        return texture_lambda_map(spec["kappa"])
    return None


def multiscale(img, lam, sigma, spread, weights="confidence", lam_map_for=None):
    """fuse RTV at three scales; lam_map_for(sigma) gives each scale's lambda map."""
    scales = (1.0 / spread, 1.0, spread)
    logs = []
    for s in scales:
        lam_map = lam_map_for(sigma * s) if lam_map_for else None
        logs.append(np.log(rtv(img, lam * s, sigma * s, lam_map=lam_map) + LOG_EPS))
    if weights == "equal":
        fused = sum(logs) / 3.0
    elif weights == "confidence":
        e = edge_confidence(img, sigma)[..., None]
        fused = e * e * logs[0] + 2.0 * e * (1.0 - e) * logs[1] + (1.0 - e) ** 2 * logs[2]
    else:
        raise ValueError(f"unknown weights {weights!r}")
    return np.exp(fused) - LOG_EPS


def exposure_scale(img, stat="mean", ref=EXPOSURE_REF):
    """c such that stat(max(R, G, B) / c) = ref."""
    level = {"mean": np.mean, "median": np.median}[stat](max_channel(img))
    return max(float(level), FLOOR) / ref


def exposure_normalised(img, lam, sigma, spread=None, stat="mean", ref=EXPOSURE_REF):
    """variant E on an h x w x 3 image in [0, 1]."""
    c = exposure_scale(img, stat, ref)
    if spread:
        return c * multiscale(img / c, lam, sigma, spread, "equal")
    return c * rtv(img / c, lam, sigma)


def normalised_noise_std(img, exclude_clipped=True):
    """noise standard deviation of an h x w x 3 image in [0, 1] after exposure
    normalisation: the level variant N and the noise-aware fusion ratio use. Fully
    clipped 3 x 3 windows are left out (fourth amendment; exclude_clipped=False
    gives the estimate used before it); nan if almost the whole image is clipped."""
    exclude = clipped_windows(img) if exclude_clipped else None
    return noise_std(img / exposure_scale(img), exclude)


def noise_lambda_scale(s, sigma_ref, gamma=2.0, clip=NOISE_CLIP):
    """variant N's multiplier of lambda for a noise level s; 1 (variant E) when s is
    undefined."""
    if not np.isfinite(s):
        return 1.0
    return float(np.clip((max(s, 1e-6) / sigma_ref) ** gamma, *clip))


def skips_rtv(s, tau):
    """the switch of the fifth amendment: True when the noise level s is below tau, so the
    input is clean enough to skip RTV; an undefined level (nan) keeps RTV."""
    return bool(np.isfinite(s) and s < tau)


def noise_normalised(img, lam, sigma, sigma_ref, gamma=2.0, spread=None, exclude_clipped=True):
    """variant N on an h x w x 3 image in [0, 1]."""
    c = exposure_scale(img)
    x = img / c
    lam = lam * noise_lambda_scale(normalised_noise_std(img, exclude_clipped), sigma_ref, gamma)
    if spread:
        return c * multiscale(x, lam, sigma, spread, "equal")
    return c * rtv(x, lam, sigma)


def multiscale_pair(low, lam, sigma, spread):
    """C and its equal-weight ablation C0 from one set of three RTV runs."""
    img = np.asarray(low, dtype=np.float64) / 255.0
    logs = [np.log(rtv(img, lam * s, sigma * s) + LOG_EPS) for s in (1.0 / spread, 1.0, spread)]
    e = edge_confidence(img, sigma)[..., None]
    conf = e * e * logs[0] + 2.0 * e * (1.0 - e) * logs[1] + (1.0 - e) ** 2 * logs[2]
    return np.exp(conf) - LOG_EPS, np.exp(sum(logs) / 3.0) - LOG_EPS


def structure(low, spec):
    """RTV output (h x w x 3 in [0, 1]) of a uint8 image for a method spec."""
    img = np.asarray(low, dtype=np.float64) / 255.0
    kind, lam, sigma = spec["kind"], spec["lam"], spec["sigma"]
    if kind == "none":  # RTV switched off: the compensation layer sees the input itself
        return img
    if kind == "fixed":
        return rtv(img, lam, sigma)
    if kind == "A":
        return rtv(img, lam, sigma, lam_map=illumination_lambda_map(img, sigma, spec["kappa"]))
    if kind == "B":
        return rtv(img, lam, sigma, lam_map=texture_lambda_map(spec["kappa"]))
    if kind in ("C", "D"):
        lam_map_for = None
        if kind == "D":
            lam_map_for = lambda s: _lambda_map(spec, img, s)
        return multiscale(img, lam, sigma, spec["spread"], spec.get("weights", "confidence"), lam_map_for)
    if kind == "E":
        return exposure_normalised(img, lam, sigma, spec.get("spread"), spec.get("stat", "mean"),
                                   spec.get("ref", EXPOSURE_REF))
    if kind == "N":
        return noise_normalised(img, lam, sigma, spec["sigma_ref"], spec.get("gamma", 2.0), spec.get("spread"),
                                spec.get("exclude_clipped", True))
    raise ValueError(f"unknown method kind {kind!r}")


def label(spec):
    """short readable name for tables and figures."""
    kind = spec["kind"]
    if kind == "none":
        return "no RTV"
    core = f"lam={spec['lam']:g}, sigma={spec['sigma']:g}"
    if kind == "fixed":
        return f"fixed({core})"
    if kind in ("A", "B"):
        return f"{kind}({core}, kappa={spec['kappa']:g})"
    if kind == "E":
        return f"E({core}" + (f", spread={spec['spread']:g}, equal)" if spec.get("spread") else ")")
    if kind == "N":
        extra = f", spread={spec['spread']:g}, equal" if spec.get("spread") else ""
        if spec.get("exclude_clipped", True) is False:
            extra += ", clipped windows kept"
        return f"N({core}, gamma={spec.get('gamma', 2.0):g}, s_ref={spec['sigma_ref']:.4f}{extra})"
    extra = f", spread={spec['spread']:g}"
    if kind == "C":
        return f"C({core}{extra}, {spec.get('weights', 'confidence')})"
    return f"D({core}{extra}, {spec['base']} kappa={spec['kappa']:g})"
