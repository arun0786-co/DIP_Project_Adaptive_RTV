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
