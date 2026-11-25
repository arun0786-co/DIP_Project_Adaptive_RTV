# a real denoiser in place of RTV: protocol

Written on 2026-11-26, before any of the runs below, on the branch `try-denoisers` (tag
`before-denoisers` marks the version before it). Code: `src/lowlight/denoise.py`,
`src/experiments/denoise.py`; results in `results_denoise/`. The command's default (`msrcr-blend`) is
not changed by this experiment.

## question

In `msrcr-blend` (`docs/improvements_protocol.md`) RTV only removes grain before MSRCR, which amplifies
it. RTV was designed to separate texture from structure, not to denoise. Does a denoiser built for that
job do better in the same place?

## methods

Every method is `msrcr-blend` with one step changed: the noise-aware RTV (N) that smooths the input
before MSRCR. The finishing step, the smooth switch and its thresholds stay as selected for `msrcr-blend`.

- `nlm`: non-local means (Buades et al. 2005), `skimage.restoration.denoise_nl_means`, patch 5,
  search distance 6, fast mode, on the RGB input in [0, 1]; sigma = the input's noise level, h = k sigma.
- `bm3d`: BM3D (Dabov et al. 2007), the `bm3d` package (`bm3d_rgb`, opponent colour space),
  sigma_psd = k sigma.

sigma is the project's noise estimate converted back to the input's units: `normalised_noise_std(x) *
exposure_scale(x)` (Immerkaer kernel, robust MAD, clipped windows left out). When it is undefined the
input is used unchanged. These two are the first algorithms of the project taken from libraries rather
than written here.

## selection (tune images only)

The 80 images of the mixed tune set, the same criterion as `msrcr-blend`: the largest mean SSIM minus mean
LPIPS. One parameter per denoiser, k in {0.5, 0.75, 1, 1.5, 2, 3, 4}; ties go to the first in grid
order. `msrcr-blend` itself is scored on the same images for reference.

## test

LOL-v1 test (115), LOL-v2 real (91), LOL-v2 synthetic (100), SICE Part 1 (115), SICE Part 2 (767). All have
been seen before, so the test is a check, not a blind confirmation. Each denoiser against `msrcr-blend`
(its rows in `results_improve/test/per_image.csv`, method "+ both"): paired Wilcoxon, Holm over the five
sets per metric; SSIM, LPIPS, LOE, PSNR, NIQE. Also the time of each denoiser on one image.

A denoiser replaces RTV in the command only if it beats `msrcr-blend` on LPIPS and SSIM on most sets; that
decision is left to the authors.

## results (added after the runs)

Selected on the tune set (`results_denoise/tune/selected.json`): NLM k = 1.5, BM3D k = 2.0, both inside
the grid. Tune SSIM / LPIPS: `msrcr-blend` 0.8050 / 0.2477, NLM 0.8057 / 0.2389, BM3D 0.8163 / 0.2150.

Test means, SSIM / LPIPS (`results_denoise/test/means.csv`):

| set | msrcr-blend (RTV) | NLM | BM3D |
|---|---|---|---|
| LOL-v1 test (115) | 0.7416 / 0.3059 | 0.7501 / 0.2814 | 0.7719 / 0.2388 |
| LOL-v2 real (91) | 0.7365 / 0.2914 | 0.7661 / 0.2351 | 0.7823 / 0.2052 |
| LOL-v2 synthetic (100) | 0.8199 / 0.2372 | 0.8270 / 0.2299 | 0.8311 / 0.2262 |
| SICE Part 1 (115) | 0.7312 / 0.2620 | 0.7350 / 0.2569 | 0.7375 / 0.2534 |
| SICE Part 2 (767) | 0.6433 / 0.2848 | 0.6447 / 0.2755 | 0.6441 / 0.2724 |

BM3D against `msrcr-blend` (Holm over the five sets): LPIPS lower on every set (-0.067 LOL-v1, better on
112 of 115; -0.086 LOL-v2 real, 90 of 91; -0.008 to -0.012 on the clean sets), all Holm p < 1e-9; SSIM
higher on four sets (+0.006 to +0.046), and on SICE Part 2 +0.0008 with more shots worse than better
(354 / 384), so no SSIM gain there; LOE lower on every set (-4 to -43). NLM: LPIPS lower on every set
(-0.005 to -0.056), SSIM higher on four (not significant on LOL-v1). Most of the gain is on the noisy
real captures; on the clean sets the smooth switch uses mostly the unsmoothed branch, so the smoothing step
matters less. Time of the smoothing step on eval15/22 (one process): RTV (N) 3.2 s, NLM 0.25 s, BM3D 4.2 s.
The default was not changed.
