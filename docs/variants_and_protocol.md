# rtv variants and evaluation protocol

Written before the evaluation results came in, so the choices below were not tuned on them.
Code: `src/lowlight/variants.py`, `src/experiments/study.py`, `src/experiments/stats_tables.py`.

## what RTV does in the reproduced pipeline

In the reproduced pipeline (see `reproduction_decisions.md`) RTV smooths the low-light input,
the structure image goes through MSRCR, HE, bilateral gamma and the bilateral filter, and the
result (compensation layer) is fused with HE + WGIF of the input. MSRCR and HE amplify dark-region
noise strongly, so RTV is in effect the denoiser of the compensation layer. Its lambda sets how
much is smoothed and sigma the size of pattern treated as texture. The paper uses one value of
each for every pixel of every image.

## variants

All variants keep RTV's solver. A per-pixel lambda(p) only rescales the edge weights of the
sparse system, which stays symmetric positive definite.

| variant | lambda(p) | idea | parameter tuned |
|---|---|---|---|
| fixed (paper) | lambda | one value everywhere | none (lambda 0.01, sigma 3) |
| fixed (tuned) | lambda | grid over 9 lambdas x 6 sigmas | lambda, sigma |
| A illumination-adaptive | `lambda * clip((b_g / b(p))^kappa, 1/4, 4)`, b = Gaussian-blurred max(R, G, B) of the input, b_g its geometric mean | darker regions have lower SNR and are amplified most later, so smooth them more | base (lambda, sigma) in {tuned, paper}; kappa in {0.5, 1, 2} |
| B texture-adaptive | `lambda * clip((r(p) / r_g)^kappa, 1/4, 4)`, r = D/L of the current estimate (RTV's windowed total over inherent variation), recomputed each iteration | smooth texture and noise (r large) more, real edges (r near 1) less | base (lambda, sigma) in {tuned, paper}; kappa in {0.5, 1, 2} |
| C multi-scale | three RTV runs at (lambda/rho, sigma/rho), (lambda, sigma), (lambda rho, sigma rho), fused per pixel in the log domain with Bernstein weights (e^2, 2e(1-e), (1-e)^2) of an edge confidence e | keep the fine scale on confident edges (no halos), the coarse scale on texture and flat noise | base (lambda, sigma) in {tuned, paper}; rho in {1.5, 2, 3} |
| C0 (ablation) | as C with equal weights (geometric mean) | does the confidence weighting matter | none (rho of C) |
| D combined | C with the better of A and B inside every scale | do the two kinds of adaptivity add up | base (lambda, sigma) in {tuned, paper}; rho in {1.5, 2, 3} |

Edge confidence: `e = blur(clip(|grad G_sigma * V| / p95, 0, 1) * clip(L/D, 0, 1))`, V the max
channel, `L/D` the structure ratio of the input at scale sigma.

Normalising lambda(p) by a geometric mean keeps the average smoothing strength at lambda, so the
variants change where smoothing happens, not how much there is overall. The clip to [1/4, 4]
keeps the system well conditioned.

## data splits (`lowlight.data.splits`, seed 2026)

| set | images | use |
|---|---|---|
| paper10 | our485 6, 26, 40, 44, 59, 80, 101, 106, 112, 123 | reproduction check only |
| tune | 40 random our485 images, disjoint from paper10 | choose lambda, sigma and the variant parameters |
| eval15 | the official LOL test split | primary test set (the proposal's) |
| holdout | 100 further random our485 images | second test set, more statistical power |

No method is trained, but tuning is still fitting, so tuning and test images never overlap.

## tuning

- primary metric, fixed in advance: mean SSIM on the tune set.
- ABC weights are frozen while tuning (each image keeps the weights ABC found for the paper's
  default RTV), so tuning only sees the effect of RTV.
- fixed RTV: first sweep lambda in {0.003, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05} x sigma in
  {0.5, 1, 2, 3, 4, 6}.

### amended after the first sweep (tune set only; no test results had been computed)

The first sweep put the SSIM optimum in the corner of the grid (lambda 0.003, sigma 0.5): PSNR,
SSIM, LPIPS and LOE all improved monotonically as RTV smoothed less. Three changes followed:

1. the sweep was extended to lambda 0.0003 and 0.001 (sigma is not taken below 0.5, the floor
   RTV's own schedule uses), and "no RTV" (the compensation layer built from the input itself)
   was added as a reference. The tuned fixed baseline is the best RTV setting (lambda > 0).
2. a variant only redistributes smoothing around its base lambda, so placing every variant at a
   near-zero lambda would leave little to adapt. Each variant therefore chooses its base from two
   operating points, the tuned fixed setting and the paper's (0.01, 3), together with its own
   parameter: 6 settings for A, B and C, 6 for D (the better of A and B at each point, times
   three rho). The tuning tables also show whether adaptivity helps at the paper's setting.
3. "no RTV" is evaluated as an ablation alongside the methods.

The tuned fixed baseline now has 54 settings and each variant 6; reported as is.

## evaluation

- methods: default (paper), tuned fixed, no RTV (ablation), A, B, C, C0, D.
- setting (i), frozen: the per-image weights of the paper's pipeline. Isolates RTV.
- setting (ii), re-run: ABC per method, seeds 0 to 4 on eval15 and seed 0 on holdout. Metrics are
  averaged over seeds per image before testing.
- metrics: PSNR, SSIM, LPIPS (full reference); NIQE, LOE against the input (no reference); LOE
  against the reference; SD, IE, AG (paper's metrics).
- tests: per image paired differences against the default and against the tuned baseline;
  two-sided Wilcoxon signed-rank; Holm correction across the methods compared with the same
  reference (per metric, setting and split); mean difference with a 10000-sample bootstrap 95%
  interval; matched-pairs rank-biserial correlation; win/tie/loss counts; Friedman test across all
  seven methods.
- where variants help: Spearman correlation of the per-image gain over the tuned baseline with
  input brightness, an input noise estimate (Immerkaer 1996) and the reference's texture ratio.
- cost: single-process RTV time per method (`runtime` experiment).

## added after the study (exposure normalisation, LOL-v2, reference methods)

Planned after the results above. No setting below was chosen on a test image: E's parameters come
from the tune set, and the reference methods have none.
Code: `src/experiments/exposure.py`, `other_methods.py`, `fusion_analysis.py`, `ablation.py`,
`stats_extension.py`.

### variant E (exposure-normalised RTV)

RTV's edge weights scale like 1 / |gradient|^2, so `rtv(c I, c^2 lam, c eps, c eps_s) = c rtv(I,
lam, eps, eps_s)` (checked in `tests/test_rtv.py`). E divides the input by `c = mean(max(R, G, B))
/ 0.5` (floor 1/255), runs RTV and multiplies back, so it smooths every input as if it were
normally exposed and `E(k I) = k E(I)`.

| method | setting | tuned |
|---|---|---|
| E0 | official RTV defaults (0.01, 3) on the normalised input | no |
| E | lambda_0 x sigma_0 grid on the tune set, max mean SSIM | yes |
| EC0 | E inside the equal-weight multi-scale fusion (C0), rho in {1.5, 2, 3} | rho only |

E grid: lambda_0 in {0.003, 0.01, 0.03, 0.05, 0.1, 0.2} x sigma_0 in {0.5, 1, 3}.

### amended after the first E sweep (tune set only; no E test results had been computed)

The first sweep put E's SSIM optimum at its smallest lambda_0 (0.003, sigma_0 3; SSIM 0.4855).
As with fixed RTV, the sweep was extended to lambda_0 0.0003 and 0.001 before going further. The
optimum stayed at (0.003, 3) and is now inside the grid (0.001: 0.4839, 0.01: 0.4851). The rows of
the first sweep are kept in `results/tune_exposure/per_image.csv` (lambda_0 of 0.003 and above).

### further tests

- LOL-v2 test sets (Yang et al. 2021), never tuned on. 91 of the 100 real test pairs show a LOL-v1
  scene (40 are the same pair); the 9 that share a scene with the tune set are removed
  (`lowlight.data.LOLV2_REAL_TUNE_SCENES`), leaving 91 real and 100 synthetic pairs. Methods:
  default, tuned, no RTV, C0, E0, E, EC0, with ABC run per method (seed 0) and with the default's
  weights frozen.
- exposure sweep: the 115 LOL test inputs multiplied by 0.5, 0.71, 1.41 and 2 (rounded, clipped),
  frozen weights; default, tuned, C0, E0, E, EC0.
- reference methods with no tuning: HE, MSRCR of the input, LIME (no BM3D step), Zero-DCE (authors'
  weights).
- fusion: with the normalize correction the output is `t M + (1 - t) C` with `t = w1 / (w1 + w2)`;
  one t per method is chosen on the tune set (max mean SSIM) and compared with ABC and with the
  per-image best t (oracle).
- stage ablation: metrics after every stage of the compensation layer and of the main layer.
- statistics as before (paired Wilcoxon, Holm over the comparisons of one metric, setting and
  split; bootstrap intervals; win/tie/loss).

## added after the LOL-v2 results (noise-aware RTV, noise-aware fusion ratio, SICE)

Planned after E's results on LOL-v2 synthetic, where every RTV smoothing hurt, and after the fusion
analysis had shown that the best fusion ratio per image follows the input's noise level. The design
of N and of the noise-aware ratio was therefore motivated by test results; their parameters were
chosen on the tune set only. SICE was added as a test set no setting has seen.
Code: `src/lowlight/noise.py`, `src/experiments/noise.py`, `sice.py`, `fusion_analysis.py`
(`run_noise_rule`), `final.py`.

### noise estimate

`lowlight.noise.noise_std`: the response of Immerkaer's (1996) 3 x 3 kernel on the luminance, whose
standard deviation is 6 s for i.i.d. noise of standard deviation s, estimated robustly as
1.4826 x MAD / 6 so that edges and texture do not inflate it. It is measured on the
exposure-normalised input (`variants.normalised_noise_std`), so it is the noise relative to the
signal. Medians: tune 0.0308, eval15 0.0318, holdout 0.0345, LOL-v2 real 0.0417, LOL-v2 synthetic
0.0055, SICE 0.0067.

### variant N (noise-aware E)

E with lambda_0 multiplied by `clip((s / s_ref)^gamma, 1/100, 4)`, s the noise estimate above and
s_ref its median over the tune images (0.0308). lambda_0 and sigma_0 stay at E's tuned (0.003, 3);
gamma in {1, 2} was chosen by max mean SSIM on the tune set with frozen weights (gamma 2). N(k I) =
k N(I) still holds. NC0: N inside the equal-weight multi-scale fusion with E+C0's rho (3), nothing
re-tuned. Test sets and settings as for E: eval15 and holdout (frozen and re-run), LOL-v2 (ABC per
method and the default's weights frozen).

### noise-aware fusion ratio

`t = clip(a + b ln(s / s_ref), 0, 1)`, rounded to the 0.05 grid of the t sweeps. Per method, a in
{0, 0.05, ..., 1} and b in {0, -0.05, ..., -0.6} maximise the mean SSIM on the tune set, read from
the tune images' SSIM(t) curves. It is compared with ABC, the fixed t and the per-image oracle on
every test set.

### SICE

Part 1 test scenes of SICE (Cai et al. 2018) from the Hugging Face copy okhater/SICE, revision pinned
in `tools/download_sice_test.py` (47 scenes, every file's SHA-256 checked). Shots are area-downscaled
to a 600 px long side. File names do not order the exposures reliably and some "low" shots are
over-exposed, so the keep rule was fixed after looking only at the shots' brightness, before any
method was run: a shot is kept when its mean max(R, G, B) is below half that of the scene's
reference. This keeps 115 shots in 47 scenes (44 scenes with at least two). Methods: default,
tuned, E and N in the pipeline (ABC per method, seed 0), the MSRCR stage of each, HE, MSRCR, LIME and
Zero-DCE. Tests: paired comparisons against the tuned fixed RTV (Wilcoxon, Holm), and a
within-scene exposure test, for each scene the metric on its darkest kept shot minus that on its
brightest, compared between each method and the tuned fixed RTV. Added after seeing the SICE means:
the same within-scene test for the reference methods against the first stage with N (a second Holm
family). Noticed after the run: Zero-DCE was trained on SICE Part 1 (Guo et al. 2020), from which these
scenes come, so its SICE results are not held out.

### default method of the `lowlight` command

Candidates: the full pipeline with N and the noise-aware ratio (`pipeline-n`), and its first stage,
MSRCR of N's structure image (`msrcr-n`). Rule: max mean SSIM on the tune set. This rule was set
after the stage ablation had shown on the test sets that the first stage scores well, so the choice
is not blind to test results. The selected method is run through `lowlight.api` on every test set
and checked against the experiment rows (`results/final`).

## fourth amendment: clipped windows in the noise estimate, and SICE Part 2

Written on 2026-11-01, before SICE Part 2 was downloaded and before any result with the changed
estimate existed.

### the noise estimate ignores fully clipped windows

The median-based estimate is zero when more than half of the kernel responses are exactly zero, which
happens when most of an image is black (SICE Part 1, sample_46). A 3 x 3 window whose nine pixels are
all black (max(R, G, B) = 0) or all white (min(R, G, B) = 1) carries no information about noise, so its
response is left out of the median. If fewer than 1% of the responses remain, the estimate is
undefined; N then uses lambda_0 unchanged (as for a typical image, i.e. E) and the noise-aware ratio
uses t at s_ref. No parameter is involved and nothing is tuned. Measured before the change, the
estimate moves by more than 1% for 1 tune image (our485/508, 0.0372 to 0.0394, above the median, so
s_ref is unchanged), 1 LOL test image, no LOL-v2 real image, 32 LOL-v2 synthetic images and 35 SICE Part
1 shots. Every stage that depends on N is re-run with the changed estimate (tune_noise selection,
evaluate_noise, sice, stage ablation, exposure sweep, fusion analysis, noise rule, final), and the
results before the change are kept in results/noise_fix/ for a before/after comparison.

### SICE Part 2: the held-out multi-exposure test

Zero-DCE was trained on SICE Part 1, so its Part 1 results are not held out. Its authors tested on Part
2 (229 sequences, Guo et al. 2020): "the first three (resp. four) low-light images if there are seven
(resp. nine) images in a multi-exposure sequence", 767 images, each with its sequence's reference. Added
after listing the archive, before running anything on it: the copy we use has sequences of 5, 6, 7, 8
and 9 images, and the stated rule alone gives 727 shots. Taking the images darker than a sequence's
middle exposure, the first floor((n - 1) / 2) of n, keeps the stated rule for 7 and 9 and gives exactly
767, so we use that. The shots are area-downscaled to a 600 px long side like every other set here.
In seven sequences (127, 169, 193, 194, 195, 208, 212; 27 shots) the reference is stored turned by 90
degrees relative to the shots; we turn it back (counter-clockwise, clockwise for 212). Each direction
was unambiguous: correlation of log-luminance thumbnails 0.85 to 0.95 against at most 0.27 for the other
direction (`lowlight.data.SICE2_LABEL_TURN`, checked in tests/test_data.py). Nothing is tuned on Part 2;
every method runs with the settings selected on the LOL tune images. Methods: the eight methods of the
lowlight command (sun2022 and sun2022-tuned with ABC seed 0, pipeline-n, msrcr-n, he, msrcr, lime,
zero-dce), the pipeline with E and with N (ABC seed 0), the first stage with the tuned fixed RTV and
with E, and the first stage with N computed with the estimate before the change.
Tests (Wilcoxon, Holm within each family, per metric):
1. msrcr-n against zero-dce, msrcr, lime and he (the command's default against the references);
2. N against the tuned fixed RTV and against E (pipelines with ABC);
3. msrcr-n with the changed estimate against the same with the previous estimate;
4. the within-sequence exposure test of SICE Part 1 (darkest against brightest selected shot).

## fifth amendment: whether to smooth at all, with a tune set that includes clean images

Written on 2026-11-05, before the clean tune images were downloaded and before the switch below had
been run on any image.

### why, and what it is not

The idea comes from test results that are already reported (`results.md` section 23): MSRCR of the
input beats the default `msrcr-n` on the clean test sets (LOL-v2 synthetic, SICE Part 1, SICE Part 2
by LPIPS), and `msrcr-n` beats MSRCR by far on the noisy real captures (LOL-v1, LOL-v2 real). N lowers
lambda on clean inputs but never below lambda_0 / 100, so it always smooths a little. Every test set
below was seen when the idea came up, so the test checks a post-hoc idea; it does not confirm it on
new data. The write-ups say so.

### the switch (`msrcr-auto`)

s = the noise of the exposure-normalised input (`variants.normalised_noise_std`, the estimate N
uses). If s < tau, the output is MSRCR of the input (`retinex.msrcr`); otherwise, and when s is
undefined, it is `msrcr-n`. Nothing else changes: N's settings, s_ref and MSRCR's settings stay.

### the tune set with clean images

Only 1 of the 40 LOL tune images has s below 0.015 (minimum 0.0050, median 0.0308), so tau cannot be
chosen there. We add 40 pairs from the LOL-v2 synthetic training folder (900 pairs, never used so
far): the sorted names of `Synthetic/Train/Low`, permuted with `numpy.random.default_rng(2026)`, first
40. They are read from the same archive as the LOL-v2 test folders with range requests
(`tools/download_lolv2_test.py --tune`, about 20 MB), and their SHA-256 values are recorded. None of
the 900 training names occurs among the 100 synthetic test names; `tests/test_data.py` also checks that
no chosen reference matches a synthetic test reference (correlation of 8 x 8 block thumbnails below
0.95). The mixed tune set is the 40 LOL tune images plus these 40.

### selection

- tau from the grid {0} and s_ref x 2^(k/4), k = -16, ..., 4 (s_ref / 16 to 2 s_ref, s_ref = 0.0308).
  tau = 0 never switches, so it is `msrcr-n`. The tau with the highest mean SSIM over the 80 mixed
  tune images is chosen; when several grid values tie, the middle one of the tied values (the lower
  of the two middle ones for an even count).
- Default method of the `lowlight` command: the highest mean SSIM on the 80 mixed tune images among
  `msrcr-n`, `pipeline-n` and `msrcr-auto` (the rule of the third amendment, on the new tune set).
  Because tau = 0 is in the grid, `msrcr-auto` cannot score below `msrcr-n` there.
- Nothing else is refitted. The noise-aware fusion ratio of `pipeline-n` keeps its (a, b), fitted on
  the 40 LOL tune images.

### test

Test sets: LOL-v1 test (eval15 and holdout, 115), LOL-v2 real (91), LOL-v2 synthetic (100), SICE
Part 1 (115) and SICE Part 2 (767), at the sizes used so far. `msrcr-auto` is run through
`lowlight.api` on every image; each output must equal the stored output of `msrcr-n` or of MSRCR for
that image, so its SSIM is checked against the stored rows.
Tests (Wilcoxon signed-rank, Holm over the five sets within each family, per metric; SSIM and LPIPS,
LOE reported):
1. `msrcr-auto` against `msrcr-n`;
2. `msrcr-auto` against MSRCR of the input.
Also reported: the share of each set's images routed to MSRCR, and the means next to LIME and
Zero-DCE (descriptive only).

## note added in the audit (2026-11): scenes shared between the LOL splits

The tune and holdout sets are image-level draws from `our485`, and LOL has several images per scene.
With the thumbnail correlation of `tests/test_data.py` (0.95 or more between references): 8 of the 100
holdout images show a scene of the tune set (2 with the identical reference), 5 of the 15 eval15 images
show a scene of the tune or holdout set, and 34 holdout images share a scene with another holdout
image. Nothing was changed; the paired tests treat images as independent, so their p-values are
optimistic. The LOL-v2 real overlap was handled earlier (second amendment).

