"""Settings of the methods in lowlight.api. Everything except the paper's RTV
values was selected on the 40 LOL tune images (docs/variants_and_protocol.md);
tests/test_presets.py checks these constants against the files the selection
wrote under results/."""

# RTV specs for lowlight.variants.structure
PAPER_RTV = {"kind": "fixed", "lam": 0.01, "sigma": 3.0}   # official RTV defaults; the paper gives no value
TUNED_RTV = {"kind": "fixed", "lam": 0.001, "sigma": 0.5}  # results/grid/selected.json
N_RTV = {"kind": "N", "lam": 0.003, "sigma": 3.0, "gamma": 2.0,
         "sigma_ref": 0.030815204552064518}                # results/tune_noise/selected.json

# fusion ratio t = clip(a + b ln(s / s_ref), 0, 1) for N's layers, s the noise of the normalised input
# (lowlight.fusion.noise_aware_ratio; results/fusion_analysis/noise_rule.json)
N_RATIO = {"a": 0.1, "b": -0.15, "s_ref": 0.030815204552064518}

# the higher tune SSIM of the two methods built on N (results/final/selected.json)
DEFAULT_METHOD = "msrcr-n"
