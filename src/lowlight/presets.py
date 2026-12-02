"""Settings of the methods in lowlight.api. Everything except the paper's RTV
values was selected on the 40 LOL tune images (dip_report.pdf, Section 3);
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

# msrcr-auto skips RTV when the noise of the normalised input is below this (lowlight.variants.skips_rtv);
# chosen on the mixed tune set of the fifth amendment (results/switch/selected.json)
SWITCH_TAU = 0.015407602276032259

# msrcr-blend (dip_report.pdf, Section 4.6; results/results_improve/tune_ramp/selected.json): MSRCR's last step with
# less clipping and a re-stretch, and a smooth blend of MSRCR of the input and msrcr-n by the noise level,
# chosen by mean SSIM - mean LPIPS on the mixed tune set
BLEND_FINISH = {"p_lo": 0.005, "p_hi": 1.0, "restretch": True, "sat": 1.0}
BLEND_TAU_LO = 0.00229035378147371
BLEND_TAU_HI = 0.061630409104129036

# the default of the command: msrcr-blend since the improvements of 2026-11 (dip_report.pdf, Section 4.6).
# Before that msrcr-auto, the highest mean SSIM on the mixed tune set among msrcr-n, pipeline-n and msrcr-auto
# (results/switch/selected.json), and before the fifth amendment msrcr-n (results/final/selected.json)
DEFAULT_METHOD = "msrcr-blend"
