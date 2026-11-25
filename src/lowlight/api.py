"""Every method of the project behind one call, for Python and for the command
line (lowlight.cli).

    from lowlight.api import enhance
    out = enhance(low)                     # h x w x 3 uint8 RGB in and out (msrcr-blend)
    out = enhance(low, method="sun2022")   # the paper's pipeline as reproduced

The settings are in lowlight.presets. They were selected on 600 x 400 LOL
images, and RTV's window is in pixels, so large photos are best downscaled to
about that size first (the command line does this by default). The methods
that run the ABC search take about 25 s for a 600 x 400 image; the others take
a few seconds."""

import numpy as np

from lowlight import presets
from lowlight.color import to_uint8
from lowlight.enhance_ops import equalize_rgb
from lowlight.finishing import blend, finish, msrcr_raw, ramp_weight
from lowlight.fusion import fuse, noise_aware_ratio, ratio_weights
from lowlight.lime import lime
from lowlight.pipeline import PAPER, SunConfig, compensation_layer, main_layer, optimise_weights
from lowlight.retinex import msrcr
from lowlight.variants import normalised_noise_std, skips_rtv, structure

CFG = SunConfig()


def _abc_pipeline(spec, cfg=CFG):
    def run(low, seed):
        main = main_layer(low, cfg)
        comp = compensation_layer(low, structure(low, spec), cfg)
        weights, _, _ = optimise_weights(main, comp, cfg, seed)
        return fuse(main, comp, weights, cfg.correction)
    return run


def _noise_pipeline(low, seed):
    main = main_layer(low, CFG)
    comp = compensation_layer(low, structure(low, presets.N_RTV), CFG)
    t = noise_aware_ratio(normalised_noise_std(low / 255.0), **presets.N_RATIO)
    return fuse(main, comp, ratio_weights(t), CFG.correction)


def _first_stage(low, seed):
    return msrcr(to_uint8(255.0 * structure(low, presets.N_RTV)))


def _switch(low, seed):
    if skips_rtv(normalised_noise_std(low / 255.0), presets.SWITCH_TAU):
        return msrcr(low)
    return _first_stage(low, seed)


def _blend(low, seed):
    """msrcr-blend: both MSRCR branches with the new last step, mixed by the noise level; a branch whose
    weight is zero is not computed."""
    w = ramp_weight(normalised_noise_std(low / 255.0), presets.BLEND_TAU_LO, presets.BLEND_TAU_HI)
    plain = finish(msrcr_raw(low), **presets.BLEND_FINISH) if w > 0.0 else None
    smoothed = (finish(msrcr_raw(to_uint8(255.0 * structure(low, presets.N_RTV))), **presets.BLEND_FINISH)
                if w < 1.0 else None)
    return blend(plain, smoothed, w)


def _zero_dce(low, seed):
    from lowlight.zero_dce import zero_dce  # needs torch and the authors' weights
    return zero_dce(low)


# name: (function of (low, seed), description)
METHODS = {
    "msrcr-blend": (_blend, "MSRCR of the input and msrcr-n blended by the noise level, with a fuller "
                            "contrast range (docs/improvements_protocol.md)"),
    "msrcr-auto": (_switch, "MSRCR of the input when it is clean (noise below the tuned threshold), "
                            "otherwise msrcr-n"),
    "msrcr-n": (_first_stage, "MSRCR of the noise-aware RTV structure image (the pipeline's first stage)"),
    "pipeline-n": (_noise_pipeline, "the full pipeline with noise-aware RTV; fusion ratio from the noise "
                                    "level instead of ABC"),
    "sun2022": (_abc_pipeline(presets.PAPER_RTV), "Sun et al. (2022), the study's baseline: MSRCR of the RTV output "
                                                  "(lambda 0.01, sigma 3), fusion weights by ABC"),
    "sun2022-figures": (_abc_pipeline(presets.PAPER_RTV, PAPER), "Sun et al. (2022) in the setting its figures support: "
                                                                 "RTV as the illumination inside MSRCR"),
    "sun2022-tuned": (_abc_pipeline(presets.TUNED_RTV), "the same with RTV lambda 0.001, sigma 0.5 (grid-tuned)"),
    "he": (lambda low, seed: equalize_rgb(low), "histogram equalization of each channel"),
    "msrcr": (lambda low, seed: msrcr(low), "MSRCR (Jobson et al. 1997) of the input"),
    "lime": (lambda low, seed: lime(low), "LIME (Guo et al. 2017) without denoising"),
    "zero-dce": (_zero_dce, "Zero-DCE (Guo et al. 2020); needs torch and the authors' weights"),
}
DEFAULT = presets.DEFAULT_METHOD


def enhance(low, method=DEFAULT, seed=0):
    """enhanced copy of an h x w x 3 uint8 RGB image; seed is the ABC seed of the
    sun2022 methods."""
    low = np.asarray(low)
    if low.dtype != np.uint8 or low.ndim != 3 or low.shape[2] != 3:
        raise ValueError(f"expected an h x w x 3 uint8 RGB image, got {low.dtype} {low.shape}")
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {', '.join(METHODS)}")
    return METHODS[method][0](low, seed)
