"""The enhancement pipeline of Sun et al. (2022), fig. 2.

main feature layer   : HE -> WGIF
compensation layer   : RTV -> MSRCR -> HE -> bilateral gamma -> bilateral filter
fusion               : w1 * main + w2 * compensation, (w1, w2) by ABC, then the
                       intensity correction

Fig. 2 draws the compensation layer as a chain, so by default MSRCR (with its
Gaussian surrounds) runs on RTV's structure image ("chain"). The text can also
be read as RTV replacing the MSRCR surround of the original image
("surround"). On the paper's ten images the chain reading reproduces the
reported SD/IE/AG far better (results/reproduce_paper10), and tables 1-2 of
the paper evaluate RTV's output itself as the "irradiation component".

The RTV output is passed in, so any RTV variant can be plugged in without
touching the rest. Values the paper leaves open are in SunConfig and are
explained in docs/reproduction_decisions.md."""

from dataclasses import dataclass

import numpy as np

from lowlight.abc import abc_maximize
from lowlight.color import to_uint8
from lowlight.enhance_ops import bilateral_filter, bilateral_gamma, equalize_rgb
from lowlight.fusion import FusionObjective, fuse
from lowlight.guided import wgif_rgb
from lowlight.retinex import msrcr, msrcr_rtv
from lowlight.rtv import rtv


@dataclass(frozen=True)
class SunConfig:
    rtv_lambda: float = 0.01      # official RTV default; the paper gives no value
    rtv_sigma: float = 3.0        # official RTV default; the paper gives no value
    wgif_radius: int = 16         # Li et al. (2015) single-image setting
    wgif_lambda: float = 1 / 128  # Li et al. (2015) single-image setting
    wgif_smooth: float = 1.0      # Gaussian on the edge-aware weight (size unstated)
    gamma_sign: float = 1.0       # eq. 24 as printed; -1 flips the exponent, 0 skips the step
    bf_d: int = 9                 # bilateral filter, OpenCV example values
    bf_sigma_color: float = 75.0
    bf_sigma_space: float = 75.0
    abc_pop: int = 45             # paper: n-pop 45
    abc_iter: int = 100           # paper: max-iter 100
    abc_limit: int = 90           # paper: honey source mining limit 90
    abc_accel: float = 1.0        # paper: acceleration coefficient 1
    correction: str = "normalize"
    reading: str = "chain"        # "chain": MSRCR(RTV(I)); "surround": RTV as MSRCR surround of I, per
                                  # channel; "shared": the same with one illumination map for all channels
    fitness_ag: float = 1.0       # weight of AG in the fitness (FusionObjective)


# The study's experiments use SunConfig() as it stands (the chain reading). PAPER is the setting the
# paper's own figures support (experiments.reproduce_figures, docs/reproduction_decisions.md): RTV as one
# shared illumination map inside MSRCR of the input, no visible gamma step, a stronger bilateral filter,
# and a fitness whose AG is the gradient magnitude summed over the channels (3 sqrt(2) times the tables' AG).
PAPER = SunConfig(reading="shared", gamma_sign=0.0, bf_sigma_color=200.0, bf_sigma_space=200.0,
                  fitness_ag=3.0 * 2.0 ** 0.5)


def default_structure(low, cfg=SunConfig()):
    """the fixed-parameter RTV of the paper (official defaults)."""
    return rtv(np.asarray(low) / 255.0, cfg.rtv_lambda, cfg.rtv_sigma)


def main_layer(low, cfg=SunConfig()):
    he = equalize_rgb(low)
    return to_uint8(255.0 * wgif_rgb(he / 255.0, cfg.wgif_radius, cfg.wgif_lambda, cfg.wgif_smooth))


def first_stage(low, structure, cfg=SunConfig()):
    """the Retinex image the compensation layer starts from; structure: RTV output of low / 255 in [0, 1]."""
    if cfg.reading == "chain":
        return msrcr(to_uint8(255.0 * np.asarray(structure)))
    if cfg.reading in ("surround", "shared"):
        return msrcr_rtv(low, structure, shared=cfg.reading == "shared")
    raise ValueError(f"unknown reading {cfg.reading!r}")


def compensation_layer(low, structure, cfg=SunConfig()):
    """structure: RTV output of low / 255, h x w x 3 in [0, 1]."""
    reflectance = first_stage(low, structure, cfg)
    corrected = equalize_rgb(reflectance)
    if cfg.gamma_sign:
        corrected = bilateral_gamma(corrected, cfg.gamma_sign)
    return bilateral_filter(corrected, cfg.bf_d, cfg.bf_sigma_color, cfg.bf_sigma_space)


def optimise_weights(main, comp, cfg=SunConfig(), seed=0):
    objective = FusionObjective(main, comp, cfg.fitness_ag)
    w, best, info = abc_maximize(objective, [0.0, 0.0], [1.0, 1.0], cfg.abc_pop, cfg.abc_iter,
                                 cfg.abc_limit, cfg.abc_accel, seed)
    return w, best, info


def enhance(low, structure=None, cfg=SunConfig(), seed=0, weights=None, main=None):
    """run the pipeline on a uint8 low-light image. structure is the RTV output
    (default: fixed-parameter RTV). Pass weights to skip ABC (the frozen-weights
    setting) and main to reuse a main layer computed earlier (it does not
    depend on RTV)."""
    if structure is None:
        structure = default_structure(low, cfg)
    if main is None:
        main = main_layer(low, cfg)
    comp = compensation_layer(low, structure, cfg)
    info = {}
    if weights is None:
        weights, fitness, info = optimise_weights(main, comp, cfg, seed)
    else:
        fitness = FusionObjective(main, comp, cfg.fitness_ag)(weights)
    output = fuse(main, comp, weights, cfg.correction)
    return {"output": output, "weights": np.asarray(weights, dtype=np.float64),
            "fitness": fitness, "main": main, "comp": comp, "abc": info}
