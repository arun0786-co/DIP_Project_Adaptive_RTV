# results

All numbers are read from the files under `results/` named in each section. Each stage also writes
a log (`log*.txt`) and sometimes a text summary into its folder when it runs; those are not kept in
git, and every number below is in a .csv or .json file or printed again by rerunning the stage named.
The LaTeX tables named below (`report/tables/*.tex`) are written by the `report_tables` and
`report_figures` stages and are not in git either; `report/report.pdf` shows them.
Commands are in the README. Methods and protocol: `variants_and_protocol.md`. Reproduction choices:
`reproduction_decisions.md`.

## 1. reproduction of Sun et al. (2022)

`results/reproduce_paper10/per_image.csv` and the stage's printed summary, figure
`results/figures/reproduction_vs_paper.png`.

- The paper's metric conventions and its ten table images (LOL our485 6, 26, 40, 44, 59, 80,
  101, 106, 112, 123) are recovered exactly: 29 of the 30 "Original Image" entries match to 4
  decimals, and the 30th is printed as 12.355 where the image gives 12.7355 (a dropped digit).
- SSR, MSR and MSRCR reproduce the paper's columns to 1e-3 in 85 of 90 entries; four of the
  other five are digit typos in the paper's tables.
- The RTV output with lambda 0.01, sigma 3 reproduces the paper's tables 1-2 within 0.02-0.04 (IE)
  and 0.08-0.17 (SD).
- End to end, on the ten images: SD 68.99 vs 65.70, IE 7.833 vs 7.785, AG 6.61 vs 7.52 (ours vs
  paper, means). Per image, our AG falls into two groups (3.6 to 4.5 and 7.5 to 11) depending on
  which edge of the weight box ABC's optimum lands on; the paper's per-image AG lies between.
- Pipeline stages on the paper's vase image: `results/figures/pipeline_stages.png`.

## 2. the reproduced pipeline on LOL

`results/baseline/per_image.csv` and `input_metrics.csv` (default RTV lambda 0.01, sigma 3; ABC seed 0).

| set | n | PSNR in -> out | SSIM in -> out | LPIPS in -> out | NIQE in -> out | LOE |
|---|---|---|---|---|---|---|
| tune | 40 | 7.43 -> 16.17 | 0.178 -> 0.482 | 0.573 -> 0.498 | 7.24 -> 7.93 | 321.9 |
| eval15 | 15 | 7.77 -> 14.70 | 0.195 -> 0.496 | 0.560 -> 0.448 | 6.75 -> 7.59 | 330.8 |
| holdout | 100 | 7.28 -> 15.89 | 0.165 -> 0.495 | 0.601 -> 0.505 | 7.47 -> 8.06 | 297.0 |

The pipeline more than doubles PSNR and SSIM over the dark input, but NIQE gets worse: the
output carries amplified noise and the posterised compensation layer, which NIQE reads as
unnatural.

ABC: all 155 optima lie on an edge of the [0, 1]^2 weight box, never inside it (w1 = 1 for 111
images, w2 = 1 for 44). The fitness (SD + IE + AG)/3 always wants one layer at full weight. One
ABC run took 80 to 88 s with 11 processes sharing the machine
(`results/figures/abc_landscape_convergence.png` shows the fitness over the weight box for one image and three seeds converging
to the same value by iteration ~20).

## 3. sensitivity of lambda and sigma (tuned fixed baseline)

`results/grid/summary.csv` (54 RTV settings plus "no RTV", mean over the 40 tune images, frozen
ABC weights), figures `results/figures/sensitivity_heatmaps.png` and
`results/figures/sensitivity_lines.png`.

| lambda | sigma | note | PSNR | SSIM | LPIPS | NIQE | LOE | SD | IE | AG |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | no RTV | 16.166 | 0.4513 | 0.4864 | 8.077 | 287.4 | 71.58 | 7.812 | 12.47 |
| 0.0003 | 0.5 |  | 16.237 | 0.4865 | 0.4530 | 7.801 | 299.3 | 71.96 | 7.828 | 10.57 |
| 0.001 | 0.5 | tuned (max SSIM) | 16.248 | 0.4873 | 0.4705 | 7.861 | 304.2 | 71.90 | 7.829 | 10.06 |
| 0.003 | 0.5 |  | 16.237 | 0.4858 | 0.4843 | 7.935 | 309.5 | 71.75 | 7.832 | 9.70 |
| 0.01 | 3 | paper default | 16.167 | 0.4821 | 0.4983 | 7.927 | 321.9 | 71.36 | 7.834 | 9.38 |
| 0.05 | 6 | strongest | 16.040 | 0.4784 | 0.5096 | 7.853 | 357.4 | 70.37 | 7.838 | 9.23 |

- Some RTV is needed: without it SSIM drops from 0.487 to 0.451 and AG rises to 12.5 (noise
  goes straight into the compensation layer).
- Beyond a little smoothing, more hurts: PSNR, SSIM, LPIPS and LOE all get worse as lambda grows,
  at every sigma. The best SSIM is at lambda 0.001, ten times below the paper's 0.01. sigma
  matters much less than lambda here (at lambda 0.001, SSIM moves 0.0012 across sigma 0.5 to 6).
- The effects are small in absolute terms: over all 54 settings SSIM spans 0.478 to 0.487 and
  PSNR 16.04 to 16.26 dB. RTV only shapes the compensation layer, which MSRCR, HE, the gamma and
  the bilateral filter process further, and which is often fused with a weight below one.
- The paper's metrics barely react (SD 70.4 to 72.0, IE 7.81 to 7.84) and AG prefers no RTV at
  all, since it rewards noise. They cannot tell these settings apart in a useful way.

Why the best lambda is so small on LOL: RTV's weights scale like 1 / |gradient|^2 (until the
eps floors), so the same lambda smooths a dark image far more than a normally exposed one. On
eval15/1 (mean intensity 0.10) the median edge weight at lambda 0.01 is 234 and RTV keeps 8% of
the horizontal variation; the same image scaled x5 (mean 0.49, like the reference) gets a
median weight of 19 and keeps 23%. The paper's lambda comes from RTV's defaults for normally
exposed images. It is not scale invariant, and on low-light input it over-smooths.

## 4. tuning the variants (tune set, frozen weights)

`results/tune_variants/summary.csv`. Each variant builds on either the tuned fixed setting
(0.001, 0.5) or the paper's (0.01, 3); the "fixed" rows are the plain RTV at that setting.
Selected by mean SSIM: A kappa 0.5, B kappa 0.5, C rho 3, D rho 3 with B (kappa 0.5) inside,
all at (0.001, 0.5); C0 uses C's setting with equal weights.

| base (lambda, sigma) | method | PSNR | SSIM | LPIPS | NIQE | LOE |
|---|---|---|---|---|---|---|
| 0.001,0.5 | fixed | 16.248 | 0.4873 | 0.4705 | 7.861 | 304.2 |
| 0.001,0.5 | A 0.5 | 16.242 | 0.4864 | 0.4708 | 7.842 | 304.4 |
| 0.001,0.5 | A 1 | 16.238 | 0.4856 | 0.4713 | 7.817 | 305.2 |
| 0.001,0.5 | A 2 | 16.233 | 0.4842 | 0.4720 | 7.767 | 306.5 |
| 0.001,0.5 | B 0.5 | 16.249 | 0.4870 | 0.4757 | 7.878 | 305.2 |
| 0.001,0.5 | B 1 | 16.248 | 0.4865 | 0.4802 | 7.893 | 306.1 |
| 0.001,0.5 | B 2 | 16.241 | 0.4855 | 0.4857 | 7.897 | 307.6 |
| 0.001,0.5 | C 1.5 | 16.247 | 0.4874 | 0.4705 | 7.865 | 303.5 |
| 0.001,0.5 | C 2 | 16.247 | 0.4874 | 0.4700 | 7.888 | 302.6 |
| 0.001,0.5 | C 3 | 16.245 | 0.4875 | 0.4690 | 7.891 | 300.5 |
| 0.001,0.5 | C0 1.5 | 16.249 | 0.4874 | 0.4696 | 7.864 | 303.5 |
| 0.001,0.5 | C0 2 | 16.251 | 0.4876 | 0.4683 | 7.847 | 302.4 |
| 0.001,0.5 | C0 3 | 16.252 | 0.4879 | 0.4659 | 7.838 | 299.9 |
| 0.001,0.5 | D 1.5 | 16.248 | 0.4870 | 0.4755 | 7.905 | 304.4 |
| 0.001,0.5 | D 2 | 16.248 | 0.4871 | 0.4745 | 7.907 | 303.1 |
| 0.001,0.5 | D 3 | 16.246 | 0.4871 | 0.4727 | 7.917 | 300.6 |
| 0.01,3 | fixed | 16.167 | 0.4821 | 0.4983 | 7.927 | 321.9 |
| 0.01,3 | A 0.5 | 16.169 | 0.4819 | 0.4984 | 7.921 | 322.3 |
| 0.01,3 | A 1 | 16.164 | 0.4816 | 0.4988 | 7.898 | 324.1 |
| 0.01,3 | A 2 | 16.157 | 0.4810 | 0.4997 | 7.871 | 326.7 |
| 0.01,3 | B 0.5 | 16.145 | 0.4814 | 0.5002 | 7.922 | 327.6 |
| 0.01,3 | B 1 | 16.120 | 0.4806 | 0.5019 | 7.903 | 334.6 |
| 0.01,3 | B 2 | 16.087 | 0.4793 | 0.5046 | 7.948 | 345.6 |
| 0.01,3 | C 1.5 | 16.153 | 0.4815 | 0.4986 | 7.893 | 324.7 |
| 0.01,3 | C 2 | 16.148 | 0.4805 | 0.4986 | 7.869 | 326.3 |
| 0.01,3 | C 3 | 16.136 | 0.4782 | 0.4986 | 7.850 | 328.6 |
| 0.01,3 | C0 1.5 | 16.176 | 0.4825 | 0.4970 | 7.924 | 319.5 |
| 0.01,3 | C0 2 | 16.191 | 0.4831 | 0.4953 | 7.928 | 315.4 |
| 0.01,3 | C0 3 | 16.215 | 0.4842 | 0.4921 | 7.898 | 307.6 |
| 0.01,3 | D 1.5 | 16.155 | 0.4816 | 0.4985 | 7.905 | 325.0 |
| 0.01,3 | D 2 | 16.148 | 0.4808 | 0.4985 | 7.859 | 326.2 |
| 0.01,3 | D 3 | 16.141 | 0.4788 | 0.4988 | 7.808 | 328.2 |

- A (more smoothing in dark regions) lowers SSIM and PSNR at both operating points, more so as
  kappa grows, while it improves NIQE (7.86 to 7.77 at kappa 2). That fits the scale bias in
  section 3: RTV already smooths dark regions hardest, and A adds to it.
- B (texture-adaptive) is slightly below fixed RTV at the tuned setting and further below at the
  paper's (SSIM 0.4793 and LOE 345.6 at kappa 2), probably because in a dark image most
  low-contrast regions have a large D/L and so get more smoothing.
- C changes little at the tuned setting (+0.0002 SSIM at best) and hurts at the paper's.
  C0, the plain geometric mean of the same three scales, matches or beats C on SSIM at every
  setting: the edge-confidence weighting does not help. At the paper's setting C0 with rho 3 gains 0.002 SSIM,
  0.05 dB and 14 LOE over fixed RTV, mostly because its finest scale (lambda 0.0033) smooths less.
- D inherits B's losses.
- All differences on the tune set are small (|delta SSIM| <= 0.004). Section 5 tests the
  selected methods on images not used here.

## 5. comparison on the test sets

`results/stats/means.csv`, `results/stats/comparisons.csv`; figures
`results/figures/paired_differences_frozen.png` and `results/figures/paired_differences_rerun.png`.
Methods (selected on the tune set): default = paper (0.01, 3); tuned = fixed (0.001, 0.5);
no RTV; A kappa 0.5, B kappa 0.5, C and C0 rho 3, D rho 3 with B inside, all on (0.001, 0.5).
Setting "frozen" keeps each image's ABC weights from the paper's pipeline; "re-run" runs ABC
for every method (eval15: mean over 5 seeds; holdout: seed 0).

### mean per method
**frozen weights, eval15 (n = 15)**

| method | PSNR | SSIM | LPIPS | NIQE | LOE |
|---|---|---|---|---|---|
| default | 14.703 | 0.4956 | 0.4482 | 7.592 | 330.8 |
| tuned | 14.754 | 0.5014 | 0.4091 | 7.643 | 311.5 |
| no RTV | 14.731 | 0.4627 | 0.4245 | 7.891 | 296.0 |
| A | 14.754 | 0.5007 | 0.4101 | 7.627 | 311.0 |
| B | 14.751 | 0.5010 | 0.4150 | 7.618 | 312.1 |
| C | 14.759 | 0.5026 | 0.4078 | 7.690 | 306.8 |
| C0 | 14.759 | 0.5026 | 0.4045 | 7.574 | 306.9 |
| D | 14.758 | 0.5025 | 0.4119 | 7.661 | 306.6 |

**frozen weights, holdout (n = 100)**

| method | PSNR | SSIM | LPIPS | NIQE | LOE |
|---|---|---|---|---|---|
| default | 15.895 | 0.4950 | 0.5047 | 8.062 | 297.0 |
| tuned | 15.894 | 0.4979 | 0.4714 | 7.984 | 276.5 |
| no RTV | 15.773 | 0.4575 | 0.4987 | 8.149 | 262.1 |
| A | 15.894 | 0.4975 | 0.4720 | 7.955 | 277.0 |
| B | 15.900 | 0.4979 | 0.4768 | 8.005 | 277.2 |
| C | 15.902 | 0.4982 | 0.4708 | 8.025 | 273.7 |
| C0 | 15.898 | 0.4982 | 0.4682 | 7.963 | 272.7 |
| D | 15.908 | 0.4982 | 0.4748 | 8.031 | 273.7 |

**rerun weights, eval15 (n = 15)**

| method | PSNR | SSIM | LPIPS | NIQE | LOE |
|---|---|---|---|---|---|
| default | 14.703 | 0.4955 | 0.4482 | 7.592 | 330.7 |
| tuned | 14.805 | 0.5168 | 0.3985 | 7.504 | 330.2 |
| no RTV | 14.917 | 0.4804 | 0.4070 | 7.805 | 332.4 |
| A | 14.804 | 0.5163 | 0.3992 | 7.496 | 330.2 |
| B | 14.802 | 0.5163 | 0.4050 | 7.469 | 330.9 |
| C | 14.814 | 0.5185 | 0.3965 | 7.525 | 324.6 |
| C0 | 14.818 | 0.5187 | 0.3924 | 7.433 | 325.0 |
| D | 14.812 | 0.5175 | 0.4016 | 7.555 | 323.9 |

**rerun weights, holdout (n = 100)**

| method | PSNR | SSIM | LPIPS | NIQE | LOE |
|---|---|---|---|---|---|
| default | 15.895 | 0.4950 | 0.5047 | 8.062 | 297.0 |
| tuned | 15.892 | 0.5107 | 0.4656 | 7.874 | 298.1 |
| no RTV | 15.906 | 0.4776 | 0.4795 | 7.946 | 314.4 |
| A | 15.889 | 0.5098 | 0.4666 | 7.854 | 298.0 |
| B | 15.898 | 0.5097 | 0.4716 | 7.908 | 296.9 |
| C | 15.896 | 0.5101 | 0.4637 | 7.943 | 290.9 |
| C0 | 15.915 | 0.5125 | 0.4606 | 7.838 | 294.2 |
| D | 15.902 | 0.5087 | 0.4687 | 7.954 | 289.2 |

### paired comparisons against the tuned fixed baseline

Cells: mean difference (method minus tuned), Holm-adjusted Wilcoxon p, images better/worse.
Bold: Holm p < 0.05. For LPIPS, NIQE and LOE a negative difference is an improvement.


**SSIM**

| method | frozen, eval15 | frozen, holdout | re-run, eval15 | re-run, holdout |
|---|---|---|---|---|
| no RTV | **-0.0387 (p 0.00037, 0/15)** | **-0.0404 (p 5.9e-17, 5/95)** | **-0.0364 (p 0.0081, 2/13)** | **-0.0331 (p 1.2e-10, 19/81)** |
| A | -0.0007 (p 0.34, 6/9) | **-0.0004 (p 0.027, 37/63)** | -0.0004 (p 0.83, 7/8) | **-0.0009 (p 8e-05, 30/70)** |
| B | -0.0004 (p 0.64, 10/5) | -0.0000 (p 0.58, 60/40) | -0.0005 (p 0.89, 8/7) | **-0.0010 (p 0.013, 42/58)** |
| C | **+0.0012 (p 0.042, 11/4)** | +0.0003 (p 0.58, 49/51) | **+0.0017 (p 0.0043, 13/2)** | -0.0007 (p 0.62, 52/48) |
| C0 | +0.0012 (p 0.054, 11/4) | +0.0003 (p 0.58, 51/49) | **+0.0019 (p 0.0018, 14/1)** | **+0.0017 (p 0.00012, 67/33)** |
| D | **+0.0011 (p 0.05, 10/5)** | +0.0003 (p 0.37, 56/44) | +0.0007 (p 0.83, 9/6) | **-0.0020 (p 0.038, 40/60)** |

**LPIPS**

| method | frozen, eval15 | frozen, holdout | re-run, eval15 | re-run, holdout |
|---|---|---|---|---|
| no RTV | +0.0154 (p 0.17, 5/10) | **+0.0272 (p 4.2e-10, 18/82)** | +0.0085 (p 0.84, 7/8) | **+0.0139 (p 0.00097, 32/68)** |
| A | +0.0010 (p 0.27, 6/9) | +0.0006 (p 0.07, 42/58) | +0.0007 (p 0.84, 6/9) | **+0.0011 (p 0.00097, 38/62)** |
| B | **+0.0059 (p 0.00037, 0/15)** | **+0.0053 (p 2.5e-17, 1/99)** | **+0.0065 (p 0.00037, 0/15)** | **+0.0060 (p 4.8e-16, 2/98)** |
| C | -0.0014 (p 0.42, 10/5) | -0.0007 (p 0.2, 53/47) | -0.0019 (p 0.56, 11/4) | **-0.0019 (p 0.035, 55/45)** |
| C0 | **-0.0046 (p 0.0015, 14/1)** | **-0.0032 (p 9.8e-14, 91/9)** | **-0.0060 (p 0.00037, 15/0)** | **-0.0050 (p 3.9e-15, 89/11)** |
| D | **+0.0028 (p 0.021, 2/13)** | **+0.0034 (p 1.1e-10, 17/83)** | +0.0031 (p 0.22, 5/10) | **+0.0031 (p 6.8e-08, 20/80)** |

**PSNR**

| method | frozen, eval15 | frozen, holdout | re-run, eval15 | re-run, holdout |
|---|---|---|---|---|
| no RTV | -0.023 (p 1, 4/11) | **-0.121 (p 1.9e-07, 23/77)** | +0.112 (p 0.5, 11/4) | +0.014 (p 0.98, 49/51) |
| A | +0.000 (p 1, 10/5) | +0.000 (p 0.84, 54/46) | -0.001 (p 1, 9/6) | -0.003 (p 0.63, 47/53) |
| B | -0.003 (p 1, 8/7) | **+0.006 (p 2.8e-05, 68/32)** | -0.003 (p 1, 8/7) | +0.006 (p 0.084, 60/40) |
| C | +0.005 (p 1, 6/9) | +0.008 (p 0.097, 55/45) | +0.009 (p 1, 8/7) | +0.004 (p 0.19, 58/42) |
| C0 | +0.005 (p 1, 5/10) | +0.004 (p 0.19, 35/65) | +0.014 (p 0.5, 9/6) | **+0.022 (p 0.047, 52/48)** |
| D | +0.004 (p 1, 9/6) | **+0.014 (p 0.00068, 71/29)** | +0.007 (p 1, 9/6) | **+0.010 (p 0.047, 63/37)** |

**NIQE**

| method | frozen, eval15 | frozen, holdout | re-run, eval15 | re-run, holdout |
|---|---|---|---|---|
| no RTV | **+0.248 (p 0.013, 2/13)** | **+0.165 (p 0.00039, 34/66)** | +0.301 (p 0.075, 3/12) | +0.072 (p 0.28, 46/54) |
| A | -0.016 (p 0.99, 8/7) | **-0.030 (p 0.00096, 68/32)** | -0.008 (p 0.64, 7/8) | -0.020 (p 0.071, 56/44) |
| B | -0.025 (p 0.99, 7/8) | **+0.021 (p 0.03, 41/59)** | -0.036 (p 0.32, 10/5) | **+0.034 (p 0.0052, 38/62)** |
| C | **+0.047 (p 0.01, 1/14)** | **+0.041 (p 0.00099, 38/62)** | +0.020 (p 0.55, 4/11) | **+0.069 (p 1.6e-05, 29/71)** |
| C0 | **-0.069 (p 0.00037, 15/0)** | **-0.021 (p 0.012, 63/37)** | **-0.071 (p 0.032, 13/2)** | **-0.036 (p 0.0052, 68/32)** |
| D | +0.017 (p 0.99, 5/10) | **+0.047 (p 0.00099, 33/67)** | +0.051 (p 0.14, 2/13) | **+0.080 (p 1.2e-06, 24/76)** |

**LOE**

| method | frozen, eval15 | frozen, holdout | re-run, eval15 | re-run, holdout |
|---|---|---|---|---|
| no RTV | **-15.5 (p 0.01, 13/2)** | **-14.4 (p 3.4e-12, 89/11)** | +2.2 (p 0.76, 10/5) | **+16.3 (p 0.008, 43/57)** |
| A | -0.5 (p 0.68, 8/7) | **+0.5 (p 0.0033, 36/64)** | -0.0 (p 0.89, 8/7) | -0.1 (p 0.56, 50/50) |
| B | +0.6 (p 0.46, 5/10) | **+0.6 (p 0.00018, 31/69)** | +0.7 (p 0.76, 6/9) | -1.2 (p 0.43, 41/59) |
| C | **-4.7 (p 0.0015, 14/1)** | **-2.9 (p 1.7e-08, 75/25)** | **-5.6 (p 0.0026, 14/1)** | **-7.3 (p 5.2e-10, 78/22)** |
| C0 | **-4.6 (p 0.00073, 14/1)** | **-3.9 (p 3.1e-17, 98/2)** | **-5.2 (p 0.0043, 13/2)** | **-3.9 (p 3.2e-12, 91/9)** |
| D | -4.9 (p 0.12, 10/5) | **-2.8 (p 0.0016, 57/43)** | **-6.4 (p 0.017, 13/2)** | **-9.0 (p 2.1e-07, 69/31)** |

### tuned fixed baseline against the paper's default

| metric | frozen, eval15 | frozen, holdout | re-run, eval15 | re-run, holdout |
|---|---|---|---|---|
| PSNR | +0.051 (p 1, 8/7) | -0.001 (p 1, 48/52) | +0.102 (p 0.43, 10/5) | -0.002 (p 0.4, 57/43) |
| SSIM | +0.0058 (p 1, 9/6) | +0.0029 (p 0.67, 49/51) | **+0.0212 (p 0.00092, 14/1)** | **+0.0157 (p 1.1e-11, 83/17)** |
| LPIPS | **-0.0391 (p 0.00043, 15/0)** | **-0.0332 (p 2.8e-17, 98/2)** | **-0.0498 (p 0.00043, 15/0)** | **-0.0391 (p 9.4e-17, 96/4)** |
| NIQE | +0.051 (p 1, 7/8) | **-0.077 (p 0.0089, 65/35)** | -0.087 (p 0.84, 10/5) | **-0.188 (p 1.1e-07, 78/22)** |
| LOE | -19.3 (p 0.06, 13/2) | **-20.4 (p 2.1e-12, 85/15)** | -0.5 (p 1, 11/4) | +1.2 (p 0.084, 67/33) |

The Friedman test rejects "all methods equal" for SSIM, LPIPS, NIQE and LOE in every setting
and split (p < 1e-5 on eval15 with frozen weights; printed by the `stats` stage).

What the tables say:

- Tuning the global lambda is the large effect. Against the paper's default, the tuned fixed
  RTV improves LPIPS on 96 to 100% of test images (-0.033 to -0.050) and LOE (by about 20 with
  frozen weights). With ABC re-run it also raises SSIM by 0.016 to 0.021 on 83 to 93% of images.
  With frozen weights the SSIM gain is a skewed mean (+0.003 to +0.006, about half the images
  better), not a consistent shift.
- Removing RTV is worse (SSIM -0.033 to -0.040, worse on 81 to 100% of images): RTV is needed as
  a pre-smoother, with far less smoothing than the paper uses.
- C0, the equal-weight multi-scale fusion, is the only variant that improves on the tuned
  baseline in every setting: LPIPS better on 89 to 100% of images (Holm p < 0.002 everywhere),
  LOE better by 3.9 to 5.2, NIQE better, and SSIM +0.0017 to +0.0019 with ABC re-run (p < 0.002).
  The gains are about a tenth of the tuning effect.
- C (confidence-weighted fusion) is not better than C0: similar SSIM with frozen weights,
  worse NIQE, and no SSIM gain on holdout with re-run. The edge-confidence weighting does not help.
- A (illumination-adaptive) does not help: SSIM slightly lower (significant on holdout), LPIPS
  slightly worse, NIQE slightly better (frozen holdout -0.030).
- B (texture-adaptive) is consistently worse on LPIPS (worse on 98 to 100% of images) and on
  SSIM with re-run on holdout; its only significant gain is +0.006 dB PSNR (frozen weights, holdout). D combines C with B and keeps
  B's LPIPS loss.
- The paper's own metrics barely separate the methods (all SD 69.2 to 71.8, IE 7.76 to 7.84), and
  AG ranks "no RTV" first because it rewards noise.

## 6. ABC: frozen weights against re-running, and seeds

`results/stats/seed_variability.csv`, `results/evaluate/rerun_*.csv`.

- Seed noise is negligible: over 5 seeds on eval15 the per-image standard deviation of SSIM is at
  most 1.2e-4 (paper default; 1.1e-4 for C) and at most 1.4e-6 for tuned, A, B, C0 and D. ABC converges to the same
  edge of the weight box from every seed. Optimizer randomness cannot explain any difference above.
- Re-running ABC changes the size of effects, not their direction. With a less smoothed
  compensation layer, ABC gives that layer full weight more often (w2 = 1 on 38 of 100 holdout
  images for tuned and 39 for C0, against 27 for the default), which is why tuning gains more
  SSIM with re-run than with frozen weights.
- A few images flip from one edge of the weight box to the other when the compensation layer
  changes; they are the outliers in `paired_differences_rerun.png`.

## 7. cost

`results/runtime/runtime.csv` and `stages.csv` (one process, one BLAS thread, mean over 5
eval15 images; `results/figures/runtime.png`, `report/figures/runtime.pdf`). Re-run at the end of the
project with E, N and every method of the `lowlight` command added; the earlier runs gave the same RTV
times and ABC 23.6 to 24.0 s.

| method | RTV step, s per 400 x 600 image |
|---|---|
| default, tuned, A, E0, E, N | 1.8 |
| B | 1.9 |
| C, C0 | 5.3 |
| EC0, NC0 | 5.4 |
| D | 5.7 |

Other stages for one image: main layer 0.12 s, MSRCR of the RTV output 0.35 s, compensation layer
after RTV 0.58 s, ABC 23.6 s (9048 fitness evaluations), all metrics 1.0 s. A, B, E and N cost the same
as fixed RTV because a per-pixel lambda, an exposure scale or a noise factor only changes the edge
weights or the input of the same sparse system; C, C0, D, EC0 and NC0 need three RTV solves. The whole
pipeline is dominated by ABC (23.6 of 26 s end to end), so C0's extra 3.5 s adds about 13%.

End to end through `lowlight enhance` (one image): msrcr-n 2.17 s, pipeline-n 2.47 s, sun2022 25.9 s,
sun2022-tuned 26.1 s, he < 0.01 s, msrcr 0.40 s, lime 0.43 s, zero-dce 0.36 s (including loading the
weights).

## 8. where the variants help or fail

`results/stats/gain_vs_descriptors.csv` (Spearman correlation of the per-image difference to the
tuned baseline with input brightness, an input noise estimate and the reference's texture ratio;
frozen weights, eval15 + holdout, n = 115) and `results/figures/qualitative_crops.png`.

- C0's SSIM gain grows with input brightness (rho +0.32, p 0.0006) and shrinks with noise
  (-0.20) and texture (-0.24); its LPIPS gain is also larger on brighter images (rho -0.30 for the
  LPIPS difference, p 0.001). Averaging three scales helps most where there is signal to keep.
- A does relatively better on darker, noisier, more textured images (SSIM difference vs
  brightness -0.21, noise +0.23, texture +0.28) and worse on bright, clean ones: extra smoothing
  in the dark only pays off when the dark regions are mostly noise.
- B's SSIM difference rises with noise (+0.29) and texture (+0.31), and its LPIPS penalty is
  smallest on the noisiest images (rho -0.40): smoothing where D/L is large is most useful when
  that ratio flags noise.
- The crops show the main visual effect: at lambda 0.01, RTV turns the dark input into a blur, and
  the default output is hazy with smeared edges (eval15/1, eval15/22); the tuned RTV keeps the
  structure. Without RTV the noise goes straight through. The variants are hard to tell apart by
  eye, in line with their small metric differences.

## 9. post-hoc: variant A in the opposite direction

`results/explore_reverse_A/` (tune_summary.csv, test_frozen.csv). Not part of the planned comparison. Section 3 showed RTV
already smooths dark regions hardest, so we also tried A with kappa < 0 (less smoothing in dark
regions), tuned the same way (kappa in {-0.5, -1, -2} at both operating points).

- On the tune set kappa = -2 at (0.001, 0.5) had the best SSIM of every setting tried (0.4884
  against 0.4873 for the tuned fixed RTV).
- On the 115 test images it is worse than the tuned baseline: PSNR -0.013 (p 0.006), LPIPS
  +0.0026 (worse on 76 of 115 images, p 9e-6), LOE +4.5 (p 1e-11), SSIM -0.0007 (p 0.33).
- A tune-set lead of 0.001 SSIM did not survive on new images. C0's lead of 0.0006 did, because
  it came with consistent per-image LPIPS and LOE gains. Small tune-set differences need a
  held-out check, which is why the protocol keeps one.

## 10. answers to the proposal's objectives

1. Reproduction. The pipeline is reproduced from scratch and documented
   (`reproduction_decisions.md`). Every fully specified component matches the paper exactly; the
   end-to-end SD/IE/AG are within 5, 1 and 12% of the paper on its own ten images.
2. Variants. A, B, C and D are implemented as drop-in replacements of the RTV step, plus C0
   (fusion ablation) and "no RTV".
3. Comparison. All methods were compared on 115 held-out LOL images with PSNR, SSIM, LPIPS,
   NIQE, LOE and SD/IE/AG, paired Wilcoxon tests with Holm correction, bootstrap intervals and
   Friedman tests, with ABC frozen and re-run over seeds.
4. Which variant helps, at what cost, for which images. The meaningful improvement is
   choosing the global lambda for low-light data: 0.001 instead of the paper's 0.01. RTV's
   smoothing strength depends on image contrast, so a lambda chosen for normally exposed images
   over-smooths dark ones. On top of that, only multi-scale fusion with equal weights (C0) gives a
   consistent but small further gain, at three times the RTV cost (about 13% more pipeline time), mostly
   on brighter images. Illumination-adaptive and texture-adaptive lambda maps (A, B) and
   confidence-weighted fusion (C) do not improve on a well-chosen fixed lambda; B makes LPIPS
   consistently worse.

Limitations: one dataset (LOL, mostly indoor, 400 x 600); the pipeline's unreported settings
(WGIF, bilateral filter, the "intensity correction") are our choices; tuning used frozen ABC
weights; the variant parameters were tuned on 40 images, and the protocol was amended once after
the first lambda sweep (documented in `variants_and_protocol.md`).

# added after the proposal's study

Plan and amendments: `variants_and_protocol.md` (section "added after the study"). Report:
`report/report.pdf`.

## 11. RTV's exposure dependence

`src/lowlight/rtv.py` (docstring), `tests/test_rtv.py` (ScaleTests), `results/rtv_exposure/`,
figure `report/figures/rtv_exposure.pdf`.

- Exact scaling law of the released IRLS scheme: `rtv(c I, c^2 lam, sigma, c eps, c eps_s) =
  c rtv(I, lam, sigma, eps, eps_s)`; the test checks it to 1e-9 for c in {0.1, 0.37, 4}. With fixed
  (lam, eps, eps_s) a darker copy is smoothed as if lam were divided by c^2 (by c where gradients are
  below eps_s = 0.02).
- RTV alone on the 40 tune images scaled by 1/8 ... 8 (float, no clipping), median fraction of the
  input's total variation kept: paper's (0.01, 3) 4.5% at LOL's exposure (median mean max(R,G,B)
  0.070) and 14.7% at gain 8 (0.56, a normal exposure); tuned (0.001, 0.5) 14.4% at LOL's exposure
  and 44% at gain 8. So the tuned lambda roughly restores, at LOL's exposure, what the paper's
  setting does to a normally exposed image.
- Exposure of the low-light inputs (median of mean max(R,G,B)): LOL-v1 tune 0.070, eval15 0.069,
  holdout 0.062, LOL-v2 real 0.061, LOL-v2 synthetic 0.207; normal-light references 0.41 to 0.58.

## 12. variant E on the tune set

`results/tune_exposure/summary.csv`, `selected.json`.

| setting | PSNR | SSIM | LPIPS | NIQE | LOE |
|---|---|---|---|---|---|
| tuned fixed (0.001, 0.5), for reference | 16.248 | 0.4873 | 0.4705 | 7.861 | 304.2 |
| E0: E with (0.01, 3), untuned | 16.223 | 0.4851 | 0.4688 | 7.914 | 310.4 |
| E (0.001, 3) | 16.209 | 0.4839 | 0.4462 | 7.796 | 298.9 |
| **E (0.003, 3), selected** | 16.222 | 0.4855 | 0.4544 | 7.893 | 303.9 |
| E (0.01, 0.5) | 16.211 | 0.4851 | 0.4569 | 8.013 | 305.4 |
| E + C0, rho 3 (selected for EC0) | 16.223 | 0.4863 | 0.4545 | 7.820 | 298.4 |

- The SSIM optimum of E is inside the extended grid (0.001: 0.4839, 0.003: 0.4855, 0.01: 0.4851).
- On the tune set E trades about 0.002 SSIM against the tuned fixed RTV for 0.016 LPIPS. For E + C0,
  rho 3 is selected over rho 2 by 1.4e-5 SSIM, a margin far below anything the test sets can
  resolve; it has the better NIQE of the two (7.820 against 7.855).
- Invariance check: E's output is unchanged to machine precision under input gains 1/4 to 8 on all
  40 images; at gain 1/8 three images fall below the brightness floor 1/255 and change.

## 13. variant E on the LOL test sets

`results/evaluate_exposure/` (frozen and re-run, same protocol as section 5), tables
`report/tables/lol_means_*.tex` and `lol_paired_*.tex` (Holm over the ten methods compared with the
tuned fixed RTV).

ABC re-run (eval15: 5 seeds; holdout: seed 0), mean difference (images better/worse):

| comparison | SSIM eval15 | SSIM holdout | LPIPS eval15 | LPIPS holdout | LOE holdout |
|---|---|---|---|---|---|
| tuned - paper's default | +0.0212 (14/1) | +0.0157 (83/17) | -0.0498 (15/0) | -0.0391 (96/4) | +1.2 |
| E0 - paper's default | +0.0180 (13/2) | +0.0162 (79/21) | -0.0468 (15/0) | -0.0434 (94/6) | +9.8 |
| E0 - tuned | -0.0033 (4/11) | +0.0004 (27/73) | +0.0030 (6/9) | -0.0043 (61/39) | +8.7 (20/80) |
| E - tuned | +0.0039 (6/9) | +0.0053 (50/50) | -0.0201 (15/0) | -0.0242 (91/9) | +13.6 (27/73) |
| EC0 - tuned | +0.0058 (8/7) | +0.0054 (54/46) | -0.0235 (15/0) | -0.0245 (95/5) | +4.9 (59/41) |

- E0, with RTV's default parameters on the normalised input and no tuning on LOL, gets almost all of
  the tuning gain over the paper's setting.
- E and EC0 improve LPIPS over the tuned fixed RTV by another 0.020 to 0.025, on 15/15 and 91 to 95
  of 100 images; SSIM is higher on average but not consistently (not significant). EC0 has the best
  mean SSIM, LPIPS and NIQE of all pipeline variants on both sets. LOE is worse for E on holdout.
- Frozen weights: E's LPIPS gain stays (-0.014 eval15, 15/0; -0.017 holdout, 93/7) but SSIM is
  -0.003 (4/11, 25/75), because the frozen weights were chosen for the paper's compensation layer.

## 14. exposure sweep

`results/exposure_sweep/` (115 test inputs times 0.5, 0.71, 1.41, 2, rounded and clipped; frozen
weights), figure `report/figures/exposure_sweep.pdf`, table `report/tables/sweep.tex`.

- SSIM moves little with the gain and peaks at gain 1 for every method (frozen weights fit the
  original inputs; darkening discards grey levels).
- From gain 2 to 0.5, LPIPS worsens by 0.044 (paper), 0.048 (tuned) and 0.044 (C0), but by 0.022
  (E0), 0.020 (E) and 0.023 (EC0).
- E - tuned, LPIPS: -0.004 at gain 2 (80/35), -0.017 at 1 (108/7), -0.031 at 0.5 (112/3). E0 -
  paper: -0.027 to -0.049 at every gain. E - tuned, SSIM: -0.001 to -0.003 at every gain (frozen).

## 15. reference methods and per-stage ablation

`results/other_methods/`, `results/stage_ablation/` (test sets, and `tune_per_image.csv` for the tune set),
table `report/tables/ablation.tex`. Means over the 115 LOL test images:

| image | PSNR | SSIM | LPIPS | NIQE | LOE |
|---|---|---|---|---|---|
| HE of the input | 15.12 | 0.383 | 0.555 | 8.68 | 165 |
| MSRCR of the input | 15.42 | 0.569 | 0.461 | 7.94 | 509 |
| LIME (no BM3D) | 15.86 | 0.402 | 0.490 | 8.82 | 287 |
| Zero-DCE (authors' weights) | 13.61 | 0.508 | 0.418 | 8.27 | 151 |
| MSRCR of the tuned RTV output | 16.04 | 0.711 | 0.396 | 6.77 | 555 |
| ... + HE | 14.59 | 0.610 | 0.433 | 6.37 | 568 |
| ... + bilateral gamma | 14.65 | 0.569 | 0.433 | 6.42 | 568 |
| ... + bilateral filter (C) | 14.71 | 0.605 | 0.469 | 8.43 | 574 |
| main layer M | 15.22 | 0.412 | 0.546 | 8.55 | 185 |
| MSRCR of E's RTV output | 16.25 | 0.764 | 0.320 | 6.40 | 551 |

- External check: Li et al. (2022, TPAMI, LLIE survey) table 5 reports PSNR 7.773 / LPIPS 0.560 for
  the LOL test inputs and 14.861 / 0.335 for Zero-DCE; ours are 7.773 / 0.560 and 14.861 / 0.335.
  Their SSIM differs (0.181 and 0.589 against our 0.195 and 0.559): a different SSIM convention.
- MSRCR of the input already beats the full pipeline on SSIM (0.569 against 0.511, tuned, re-run),
  and Zero-DCE on LPIPS.
- The best image in the pipeline is its first: MSRCR of the RTV output. Every later stage lowers
  SSIM (HE about -0.10, gamma -0.04, bilateral filter +0.04, fusion with M down to about 0.51) while
  SD doubles (36 to 75). Same ranking on the tune set (MSRCR of E's output 0.759 against 0.625
  after the bilateral filter), so the choice "stop after MSRCR" can be made without test data; we
  saw it on the test sets first (post hoc).
- LOL-v2 real: MSRCR of E's RTV output SSIM 0.749, LPIPS 0.303; Zero-DCE 0.577, 0.309.
- Paired tests (`results/stats_extension/short_pipeline_comparisons.csv`), MSRCR of E's output minus
  Zero-DCE: SSIM +0.17 (eval15, 13/2), +0.27 (holdout, 94/6), +0.17 (LOL-v2 real, 76/15), all Holm
  p < 0.002; LPIPS -0.031 (eval15, p 0.3, tie), -0.108 (holdout, 72/28, p 8e-8), -0.006 (LOL-v2 real,
  p 0.55, tie). Against the full pipeline (E + C0, ABC re-run): SSIM +0.21 to +0.26, LPIPS -0.07 to
  -0.12 on every real set. On LOL-v2 synthetic it loses to everything.
- LOL-v2 synthetic (brighter, cleaner inputs): RTV smoothing hurts; MSRCR of the input 0.799 beats
  MSRCR of either RTV output (0.684 tuned, 0.648 E), and the main layer (0.757) is the pipeline's
  best image.
- Weaknesses: MSRCR-based outputs have LOE 500 to 650 on the real sets, against about 150 to 180 for
  Zero-DCE; and the first-stage image looks washed out (pale colours, flat contrast;
  `report/figures/photos/first_eval15_669_*.jpg`). It is closest to the reference by SSIM and
  LPIPS, not necessarily the better-looking image; the later stages restore contrast and colour
  and overshoot.

## 16. is the ABC search needed?

`results/fusion_analysis/` (curves.csv: SSIM, PSNR and fitness for t = 0, 0.05, ..., 1; per_image.csv:
all metrics for ABC, the fixed t and the per-image oracle t), figure `report/figures/fusion.pdf`, table
`report/tables/fusion.tex`.

- With the "normalize" correction the output is `t M + (1 - t) C`, t = w1 / (w1 + w2); ABC's optima are
  on the edge of the box, where each t is one point.
- t with the best mean SSIM on the tune set: 0.15 (paper's RTV), 0.10 (tuned, C0), 0.05 (E, EC0), so
  mostly the compensation layer. ABC's mean t on the test sets: 0.50 to 0.61.
- LOL test sets (ABC re-run seed 0 / fixed t / per-image oracle t):

| method | set | SSIM ABC | SSIM fixed | SSIM oracle | LPIPS ABC | LPIPS fixed | PSNR ABC | PSNR fixed | LOE ABC | LOE fixed |
|---|---|---|---|---|---|---|---|---|---|---|
| tuned | eval15 | 0.517 | 0.611 | 0.621 | 0.399 | 0.406 | 14.80 | 14.40 | 330 | 530 |
| tuned | holdout | 0.511 | 0.629 | 0.654 | 0.466 | 0.428 | 15.89 | 15.21 | 298 | 511 |
| E | eval15 | 0.521 | 0.617 | 0.627 | 0.378 | 0.384 | 14.84 | 14.22 | 338 | 569 |
| E | holdout | 0.516 | 0.641 | 0.662 | 0.441 | 0.401 | 15.88 | 14.99 | 312 | 538 |
| EC0 | eval15 | 0.523 | 0.629 | 0.636 | 0.375 | 0.363 | 14.86 | 14.32 | 330 | 551 |
| EC0 | holdout | 0.516 | 0.636 | 0.653 | 0.441 | 0.390 | 15.90 | 15.12 | 303 | 517 |

- The fixed t raises SSIM by 0.07 to 0.13 over ABC for every method and is within 0.01 to 0.03 of the
  oracle (0.04 for the paper's setting); it costs 0.4 to 0.9 dB PSNR and raises LOE to 500 to 570. It
  removes the ABC search, 23.6 of the 26 s per image (section 7).
- LOL-v2 real: the same fixed t (chosen on LOL-v1 tune) gives SSIM 0.09 to 0.12 above ABC (tuned:
  0.593 against 0.479). LOL-v2 synthetic: the best t is the opposite (oracle mean t about 0.77, SSIM
  0.78; the main layer works on clean inputs), the fixed t is 0.09 to 0.14 SSIM below ABC, and ABC
  (mean t 0.37 to 0.46) is 0.05 to 0.06 below the oracle. The right ratio follows the input's noise.

## 17. cross-dataset test on LOL-v2

`results/cross_dataset/` (every setting chosen on LOL-v1, nothing re-tuned; ABC run per method with
seed 0, and the default's weights frozen), tables `report/tables/v2_*.tex`, figure
`report/figures/cross_dataset.pdf`. LOL-v2 real: 91 pairs (9 sharing a scene with the tune set
removed); synthetic: 100 pairs.

ABC re-run, method minus tuned fixed RTV, mean difference (images better/worse):

| method | SSIM real | LPIPS real | LOE real | SSIM synthetic | LPIPS synthetic | LOE synthetic |
|---|---|---|---|---|---|---|
| paper's (0.01, 3) | -0.0104 (26/65) | +0.0244 (9/82) | +5.0 | +0.0008 (42/58) | +0.0014 (37/63) | -1.4 |
| no RTV | -0.0295 (12/79) | +0.0076 (32/59) | +24.3 | +0.0062 (57/43) | -0.0338 (87/13) | -25.3 |
| C0 | +0.0008 (39/52) | -0.0047 (81/10) | -3.7 | +0.0025 (86/14) | -0.0034 (79/21) | -2.3 |
| E0 | +0.0005 (35/56) | -0.0062 (56/35) | +6.5 | -0.0045 (33/67) | +0.0112 (26/74) | +15.5 |
| E | +0.0057 (38/53) | -0.0198 (69/22) | +14.4 | -0.0041 (28/72) | +0.0104 (23/77) | +6.6 |
| EC0 | +0.0080 (46/45) | -0.0213 (79/12) | +7.4 | +0.0025 (68/32) | -0.0032 (63/37) | -2.2 |

- E0 against the paper's setting: LOL-v2 real SSIM +0.0110 (64/27), LPIPS -0.0306 (82/9).
- Real: the LOL-v1 findings repeat. Synthetic (brighter, darkened clean photos): any RTV smoothing
  hurts (no RTV best on LPIPS and LOE), the paper's and the tuned setting give the same result, E and
  E0 are worse than tuned. Exposure normalisation assumes noise grows as exposure drops, which holds
  for real captures only.

## 18. variant N: noise-aware RTV

Added after section 17 (protocol: third amendment in `variants_and_protocol.md`). `results/tune_noise/`
(tuning), `results/evaluate_noise/` (LOL-v1, frozen and re-run), `results/cross_dataset_noise/`
(LOL-v2), table `report/tables/tune_n.tex`. All numbers use the noise estimate with fully clipped
windows left out (fourth amendment, section 21).

- Noise estimate (`lowlight.noise`): Immerkaer's kernel, 1.4826 MAD / 6, on the luminance of the
  exposure-normalised input, windows whose nine pixels are all black or all white left out. s_ref =
  median over the 40 tune images = 0.03082.
- Tune set (frozen weights): E (gamma 0) SSIM 0.4855, LPIPS 0.4544; N gamma 1 0.4858, 0.4531; N gamma 2
  (selected) 0.4859, 0.4523; N + C0 0.4867, 0.4516.

ABC re-run, method minus tuned fixed RTV, mean difference (images better/worse); eval15 averaged over
five seeds per image:

| set | N SSIM | N LPIPS | N LOE | N+C0 SSIM | N+C0 LPIPS | N+C0 LOE |
|---|---|---|---|---|---|---|
| eval15 | +0.0038 (7/8) | -0.0217 (15/0) | +7.8 | +0.0056 (7/8) | -0.0248 (15/0) | +0.3 |
| holdout | +0.0041 (43/57) | -0.0239 (98/2) | +9.6 | +0.0052 (53/47) | -0.0267 (99/1) | +3.2 |
| LOL-v2 real | +0.0054 (35/56) | -0.0148 (77/14) | +10.6 | +0.0060 (38/53) | -0.0214 (87/4) | +1.0 |
| LOL-v2 synthetic | +0.0055 (53/47) | -0.0177 (77/23) | -14.7 | +0.0076 (63/37) | -0.0193 (80/20) | -15.4 |

- On LOL N matches E (eval15 SSIM 0.5206 / LPIPS 0.3767 against E's 0.5207 / 0.3783; holdout 0.5148 /
  0.4417 against 0.5160 / 0.4414); N + C0 has the lowest LPIPS of every pipeline version (0.3736 eval15,
  0.4389 holdout). Exposure sweep: inputs four times darker (gain 2 to 0.5) worsen N's LPIPS by 0.021
  (E 0.020, tuned fixed RTV 0.048).
- LOL-v2 synthetic, where E was worse than tuned on 77 of 100 images (LPIPS 0.3619 against 0.3515), N
  is better than tuned on 77 (0.3338). No RTV is still best on LPIPS (0.3177); N closes about half of
  the tuned-to-no-RTV gap. SSIM: N 0.7275, N + C0 0.7296, no RTV 0.7282, tuned 0.7220, E 0.7178. With
  frozen weights N and N + C0 have the highest SSIM of all pipeline versions (0.7360, 0.7371).
- LOL-v2 real: N LPIPS 0.4285, N + C0 0.4219, E 0.4235, tuned 0.4433. N is slightly worse than E there
  (+0.0050, Holm p 0.008, E better on 57 of 91): LOL-v2 real is noisier than the tune set (median noise
  0.042), so N smooths more.

## 19. noise level and a noise-aware fusion ratio

`results/fusion_analysis/noise.csv`, `noise_rule.json`, `per_image.csv` (rule "noise");
`results/stats_extension/noise_levels.csv`, `noise_vs_oracle_t.csv`; figure
`report/figures/noise.pdf`, table `report/tables/fusion.tex`.

- Noise of the exposure-normalised input, median (quartiles): tune 0.0308 (0.024, 0.040), LOL-v1 test
  0.0338 (0.025, 0.043), LOL-v2 real 0.0417 (0.031, 0.050), LOL-v2 synthetic 0.0058 (0.003, 0.011),
  SICE Part 1 0.0073 (0.005, 0.010).
- Spearman rho of the per-image best t (max SSIM, N's layers) with the noise: all 461 images -0.76,
  tune -0.70, LOL-v1 test -0.54, LOL-v2 real -0.09 (p 0.41), LOL-v2 synthetic -0.23 (p 0.02), SICE
  Part 1 -0.21 (p 0.03). Much of the relation is between datasets.
- Rule `t = clip(a + b ln(noise / s_ref), 0, 1)` on the 0.05 grid, a and b by max mean SSIM on tune:
  N a = 0.10, b = -0.15 (tune SSIM 0.6444; fixed t 0.6384; oracle 0.6555); tuned a = 0.15, b = -0.20.
  The fixed t per method on tune: 0.15 paper's, 0.10 tuned and C0, 0.05 E, E + C0, N and N + C0.

N's layers, mean SSIM / LPIPS by rule (ABC re-run seed 0):

| set | ABC | fixed t | noise t | oracle |
|---|---|---|---|---|
| eval15 | 0.521 / 0.377 | 0.615 / 0.386 | 0.615 / 0.371 | 0.625 / 0.360 |
| holdout | 0.515 / 0.442 | 0.642 / 0.403 | 0.647 / 0.391 | 0.663 / 0.371 |
| LOL-v2 real | 0.485 / 0.429 | 0.587 / 0.465 | 0.582 / 0.460 | 0.627 / 0.408 |
| LOL-v2 synthetic | 0.727 / 0.334 | 0.642 / 0.407 | 0.712 / 0.345 | 0.774 / 0.280 |
| SICE Part 1 | 0.666 / 0.361 | 0.603 / 0.412 | 0.661 / 0.362 | 0.699 / 0.318 |

- On the real low-light sets the noise rule keeps the fixed t's SSIM gain over ABC (+0.09 to +0.13)
  and lowers LPIPS further on LOL. On the clean sets it predicts t about 0.3 and recovers 82 to 92% of
  the SSIM the fixed t loses against ABC, but stays 0.005 to 0.015 below ABC (oracle t there 0.6 to
  0.8; the tune noise only spans 0.005 to 0.085). For the tuned fixed RTV (steeper b) the rule beats
  ABC on both clean sets (SSIM 0.732 against 0.722 on LOL-v2 synthetic, 0.665 against 0.652 on SICE
  Part 1).

## 20. SICE Part 1: real exposures of the same scenes

`results/sice/` (per_image.csv, shots.json), statistics in
`results/stats_extension/sice_comparisons.csv` and `sice_exposure_drop.csv`, tables
`report/tables/sice.tex` and `sice_drop.tex`, figure `report/figures/sice.pdf`. Nothing tuned on SICE.

- 47 Part 1 test scenes (pinned Hugging Face copy, hashes checked), area-downscaled to a 600 px long
  side (factor 3 to 10, median 9). Keep rule fixed before any method ran: shot mean max(R,G,B) below
  half the reference's. 115 shots in 47 scenes, 44 scenes with two or more; brightness 0.019 to 0.300
  (median 0.140).
- The downscaled JPEG shots are clean: median noise 0.0073 (LOL tune 0.031, LOL-v2 synthetic 0.0058),
  so N's lambda factor has median 0.056 (3% of shots at the 1/100 floor).
- Zero-DCE is not held out here: its authors trained it on 2,422 of the 3,022 images of SICE Part 1
  (the rest for validation), and this copy's test scenes come from Part 1 (dataset card: "derived from
  the original SICE Dataset Part1"). Noticed after the run; every other method saw no SICE image.
  Section 22 repeats the comparison on Part 2.

Means (pipelines: ABC run per method, seed 0):

| output | method | PSNR | SSIM | LPIPS | NIQE | LOE |
|---|---|---|---|---|---|---|
| pipeline | paper's (0.01, 3) | 16.40 | 0.632 | 0.426 | 4.89 | 482 |
| pipeline | tuned | 16.54 | 0.652 | 0.400 | 5.04 | 490 |
| pipeline | E | 16.56 | 0.654 | 0.396 | 5.01 | 488 |
| pipeline | N | 16.67 | 0.666 | 0.361 | 5.02 | 483 |
| first stage | MSRCR of tuned RTV | 16.39 | 0.621 | 0.425 | 6.21 | 703 |
| first stage | MSRCR of E | 16.45 | 0.626 | 0.426 | 6.32 | 714 |
| first stage | MSRCR of N | 16.64 | 0.719 | 0.291 | 4.59 | 668 |
| reference | HE | 16.57 | 0.647 | 0.361 | 4.77 | 148 |
| reference | MSRCR | 16.48 | 0.735 | 0.271 | 4.44 | 645 |
| reference | LIME | 15.91 | 0.644 | 0.273 | 5.01 | 356 |
| reference | Zero-DCE | 15.15 | 0.644 | 0.245 | 4.50 | 213 |

- Paired (Holm over seven comparisons per metric): N - tuned SSIM +0.0140 (91/24), LPIPS -0.0394
  (106/9); N - E SSIM +0.0118 (87/28), LPIPS -0.0355 (106/9); E - tuned not significant (SSIM p 0.58,
  LPIPS p 0.19). First stage with N - pipeline N: SSIM +0.053 (90/25), LPIPS -0.070 (102/13), NIQE
  -0.43, LOE +185. First stage with N - MSRCR of the input: SSIM -0.016 (47/68), LPIPS +0.020 (45/70);
  - Zero-DCE: SSIM +0.074 (70/45), LPIPS +0.046 (32/83), LOE +455.
- Darkest quarter of the shots (median brightness 0.055, close to LOL): first stage with N has the
  lowest LPIPS of all methods (0.397; MSRCR 0.407, LIME 0.438, Zero-DCE 0.458), MSRCR the highest
  SSIM (0.623; first stage 0.617); Zero-DCE's SSIM drops to 0.364.
- Within a scene, brightest to darkest kept shot (44 scenes, median exposure ratio 1.74), SSIM lost:
  paper's 0.060, tuned 0.073, E 0.060, N 0.073, first stage with N 0.076, MSRCR 0.076, HE 0.117, LIME
  0.137, Zero-DCE 0.208. LPIPS gained: E 0.051, paper's 0.057, N 0.064, tuned 0.073, first stage 0.077,
  MSRCR 0.082, HE 0.106, LIME 0.105, Zero-DCE 0.143. E has a smaller drop than tuned in 41 of 44 scenes;
  Zero-DCE a larger one than the first stage with N in 43 of 44.

## 21. the noise estimate: leaving clipped windows out (fourth amendment)

`results/noise_fix/` (before_per_image.csv, after_per_image.csv, compare.csv), table
`report/tables/noise_fix.tex`. The estimate before the change took the median over all windows; the
results before the change are kept in `before_*` (and in git history before this amendment).

- The failure: in sice/sample_46/low1 and low2, 74% and 87% of the pixels are black, more than half of
  the kernel responses were exactly zero and the estimate was 0, so N did not smooth; sice/sample_60/low2
  got 0.00014. No LOL or LOL-v2 image had an estimate of 0.
- The change (decided before re-running): a 3 x 3 window whose nine pixels are all black or all white is
  left out; with fewer than 1% of the windows left the estimate is undefined (N then uses lambda_0, the
  ratio uses s_ref). Estimates moving by more than 1%: 1 tune image (above the median, so s_ref,
  gamma, the fitted ratio and the default method are unchanged), 1 LOL test image, no LOL-v2 real image,
  32 LOL-v2 synthetic images and 35 SICE Part 1 shots.
- N's outputs, after minus before on the images whose estimate moved (better/worse, Holm within a row's
  set and output):

| output | set | moved | SSIM | LPIPS |
|---|---|---|---|---|
| first stage N | LOL-v2 synthetic | 32 | -0.0039 (1/26) | +0.0043 (1/26) |
| first stage N | SICE Part 1 | 35 | +0.0030 (8/26) | -0.0013 (6/28) |
| pipeline N (ABC) | LOL-v2 synthetic | 32 | -0.0003 (10/17), n.s. | +0.0010 (2/25) |
| pipeline N (ABC) | SICE Part 1 | 35 | +0.0006 (13/21), n.s. | +0.0007 (8/26), n.s. |
| noise-aware t | LOL-v2 synthetic | 32 | -0.0024 (8/22) | +0.0033 (2/28) |
| noise-aware t | SICE Part 1 | 35 | +0.0190 (13/22), n.s. | -0.0106 (8/27), n.s. |

- On LOL and LOL-v2 real nothing changes at the precision of the report. The change repairs the failed
  shots (sample_60/low2 first stage SSIM 0.382 to 0.495, E's 0.540; sample_46/low1 0.505 to 0.525;
  sample_46/low2 0.535 to 0.498) but raises the estimate of the other partly black clean images, which
  N then smooths a little more: a small, consistent loss on LOL-v2 synthetic. It is a repair, not an
  improvement on average.


## 22. SICE Part 2: the held-out multi-exposure test (fourth amendment)

`results/sice2/` (per_image.csv, per_image_fast.csv, per_image_abc.csv, shots.json), statistics
in `results/stats_extension/sice2_comparisons.csv` and `sice2_exposure_drop.csv`, tables
`report/tables/sice2.tex` and `sice2_drop.tex`, figure `report/figures/sice2.pdf`. Planned before the
data were downloaded (`variants_and_protocol.md`, fourth amendment); nothing tuned on it.

- Data: the original Part 2 archive (Dataset_Part2.rar, 4.9 GB, SHA-256 107bc7a8...e729), from the
  PSENet authors' Google Drive copy (the original goo.gl and Baidu links no longer work);
  `tools/download_sice_part2.py`. Shots: Zero-DCE's test rule, the images darker than a sequence's
  middle exposure (first floor((n - 1) / 2) of n; 3 of 7 and 4 of 9 as its paper states; the archive
  also has sequences of 5, 6 and 8, and the rule gives the paper's 767). Seven references stored turned
  by 90 degrees are turned back (`lowlight.data.SICE2_LABEL_TURN`). Area-downscaled to 600 px.
- The shots are brighter than our Part 1 selection (median mean max(R,G,B) 0.211, p10 0.087, p90 0.410;
  Part 1 0.140) and clean (median noise 0.0083). Shot number orders the exposure in 228 of 229
  sequences.

- Run: a first run computed all thirteen outputs of a shot in one job and would have taken about 8 hours
  before writing anything, so we stopped it and split the outputs into two stages that write their own
  files: `sice2` (the nine outputs without ABC, 2148 s) and `sice2_abc` (the four with ABC, 16033 s),
  11 workers. Nothing from the stopped run was used.

Means (767 shots; ABC with seed 0):

| method | PSNR | SSIM | LPIPS | NIQE | LOE |
|---|---|---|---|---|---|
| sun2022 (pipeline, paper's RTV, ABC) | 14.76 | 0.550 | 0.387 | 4.41 | 326 |
| sun2022-tuned (pipeline, tuned fixed RTV, ABC) | 15.15 | 0.571 | 0.358 | 4.72 | 299 |
| pipeline E (ABC) | 15.19 | 0.572 | 0.367 | 4.62 | 306 |
| pipeline N (ABC) | 15.28 | 0.578 | 0.337 | 4.77 | 294 |
| pipeline-n (N, noise-aware t) | 15.30 | 0.569 | 0.360 | 4.95 | 322 |
| first stage, tuned fixed RTV | 15.89 | 0.557 | 0.412 | 5.90 | 445 |
| first stage, E | 16.09 | 0.557 | 0.439 | 6.01 | 460 |
| msrcr-n (default, first stage with N) | 14.87 | 0.605 | 0.339 | 4.70 | 438 |
| msrcr-n with the previous noise estimate | 14.86 | 0.605 | 0.338 | 4.69 | 438 |
| HE | 14.38 | 0.575 | 0.295 | 4.33 | 105 |
| MSRCR | 13.90 | 0.605 | 0.306 | 4.12 | 418 |
| LIME | 14.91 | 0.620 | 0.194 | 4.64 | 352 |
| Zero-DCE | 17.22 | 0.640 | 0.189 | 4.17 | 226 |

- Pre-registered test 1 (default against the references, Holm over four per metric): against Zero-DCE
  SSIM -0.035 (worse on 529 of 767), LPIPS +0.150 (worse on 755), LOE +212 (worse on 714), all Holm p <
  1e-35; against LIME SSIM -0.015 (402 worse), LPIPS +0.145 (743 worse); against MSRCR SSIM +0.0003
  (better on 497, worse on 270), LPIPS +0.033 (600 worse); against HE SSIM +0.030 (441 better), LPIPS
  +0.044 (541 worse), LOE +333. Zero-DCE is the best method on this held-out set.
- Pre-registered test 2 (pipelines with ABC, Holm over two per metric): N against the tuned fixed RTV
  SSIM +0.0063 (better on 477, Holm p 1e-12), LPIPS -0.0211 (better on 614, p 2e-62), LOE -4.8; N
  against E SSIM +0.0061 (455, p 3e-10), LPIPS -0.0307 (649, p 6e-86), LOE -12.2. NIQE is worse (+0.05
  and +0.15). N is the best of the four RTV settings on held-out data; the paper's setting is the worst.
- Pre-registered test 3 (the clipped-window rule): estimate moved by more than 1% on 122 shots; the
  default's LPIPS rises by 0.0005 (worse on 212 shots, better on 15, Holm p 8e-28), SSIM falls by less
  than 1e-4. A negligible, consistent cost, as on LOL-v2 synthetic.
- Not planned, unadjusted Wilcoxon: the first stage with N against the full pipeline with N and ABC,
  SSIM +0.027 (better on 414, p 7e-7) but LPIPS +0.002 (worse on 467, p 4e-6), NIQE -0.08, LOE +144.
  This is the only test set on which the full pipeline beats its first stage by LPIPS. The noise-aware
  ratio (median t 0.30 here) against ABC, both with N: SSIM -0.009 (worse on 527, p 3e-34), LPIPS
  +0.023 (worse on 574, p 2e-60).
- By exposure (quarters of the shots, SSIM / LPIPS): darkest quarter (median 0.095) LIME 0.771 / 0.157,
  MSRCR 0.750 / 0.227, Zero-DCE 0.748 / 0.152, default 0.731 / 0.269, pipeline N (ABC) 0.685 / 0.311;
  brightest quarter (median 0.387) Zero-DCE 0.523 / 0.235, default 0.491 / 0.412. Every method has a
  higher SSIM on the darker quarters, but the quarters differ in scene: within a sequence most methods
  score lower on the darker shot (next item).
- Pre-registered test 4, within a sequence, brightest to darkest selected shot (229 sequences, median
  exposure ratio 2.34), SSIM lost: Zero-DCE 0.076, HE 0.030, LIME 0.023, RTV pipelines 0.011 (E) to
  0.020 (paper's setting; tuned 0.019, N 0.017); MSRCR and the default gain 0.021 and 0.009. LPIPS lost:
  HE 0.043, tuned 0.038, Zero-DCE 0.036, N 0.027, paper's setting 0.024, LIME 0.020, E 0.015, default
  0.004; MSRCR gains 0.010. Against the tuned fixed RTV every pipeline loses less LPIPS (Holm p < 1e-6),
  E the least, as on Part 1.
- `report/tables/sice2_photos.tex`: the shot with the median SSIM difference between the default and
  Zero-DCE (sice2/204/1, -0.026).

## 23. the `lowlight` command

`results/final/` (selected.json, per_image.csv, agreement.csv), table
`report/tables/command.tex`.

- Default until the fifth amendment: msrcr-n (tune SSIM 0.7550 against 0.6444 for pipeline-n), chosen
  by the rule in `variants_and_protocol.md` ("default method of the `lowlight` command"), which was set
  after the stage ablation, so it is not blind to test results. "The default" in this section means
  msrcr-n; since section 24 the default is msrcr-auto.
- Agreement: the default run through `lowlight.api` on all 421 test images of LOL, LOL-v2 and SICE Part
  1 gives the experiments' SSIM exactly (largest difference 0); every other method was checked on five
  images of each set (two for sun2022 and sun2022-tuned, which run ABC), also with difference 0. On SICE
  Part 2 the methods were run through `lowlight.api` to begin with.
- Means (SSIM / LPIPS): LOL-v1 test, default 0.753 / 0.324, the best of the eight methods on both;
  LOL-v2 real 0.720 / 0.339 (best SSIM; Zero-DCE best LPIPS 0.309); LOL-v2 synthetic 0.754 / 0.287
  (Zero-DCE 0.816 / 0.168); SICE Part 1 0.719 / 0.291 (MSRCR 0.735 SSIM, Zero-DCE 0.245 LPIPS, trained
  on Part 1); SICE Part 2 0.605 / 0.339 (Zero-DCE 0.640 / 0.189). The default's LOE is 327 to 668,
  Zero-DCE's 150 to 226.
- Time per 400 x 600 image (section 7): msrcr-n 2.2 s, pipeline-n 2.5 s, sun2022 and sun2022-tuned 26 s,
  the reference methods under 0.5 s.

## 24. whether to smooth at all: the noise switch (fifth amendment)

`results/switch/` (selected.json, tune_grid.csv, tune_per_image.csv, per_image.csv, means.csv,
comparisons.csv, runtime.csv), table `report/tables/switch.tex`.
Protocol: fifth amendment in `variants_and_protocol.md`, committed before the clean tune images were
downloaded. The idea came from the test results of sections 20, 22 and 23 (plain MSRCR has a lower LPIPS
than msrcr-n on every clean set and a higher SSIM on two of them), so every test below is a post-hoc check on test sets already seen.

- msrcr-auto: MSRCR of the input when the noise of the exposure-normalised input is below tau,
  msrcr-n otherwise (and when the estimate is undefined).
- Mixed tune set: the 40 LOL tune images and 40 LOL-v2 synthetic training pairs (seed 2026 of the 900;
  `tools/download_lolv2_test.py --tune`, 17 MB). No training name occurs in the synthetic test set, and no
  chosen reference matches a test reference (thumbnail correlation below 0.95, `tests/test_data.py`).
  Noise of the clean pairs: median 0.0046, maximum 0.0172; of the LOL tune images: minimum 0.0050, only
  one below 0.015.
- Selection (grid {0} and s_ref 2^(k/4), k = -16..4): mean SSIM peaks at tau = s_ref / 2 = 0.01541 (0.7911,
  one grid value; msrcr-n 0.7839 at tau = 0; LPIPS 0.2701 against 0.2771). There 39 of the 40 clean pairs
  and 2 of the 40 LOL tune images skip RTV. Default rule on the mixed tune set: msrcr-auto 0.7911,
  msrcr-n 0.7839, pipeline-n 0.6962, so msrcr-auto is the default.
- Agreement: msrcr-auto run through `lowlight.api` on all 1,188 test images equals the stored output of
  the method each image was routed to (largest SSIM difference 0).

Means and the paired difference msrcr-auto - msrcr-n (images better/worse; Holm over the five sets):

| set | n | skipped | msrcr-n SSIM / LPIPS | msrcr-auto SSIM / LPIPS | MSRCR SSIM / LPIPS | SSIM diff | LPIPS diff |
|---|---|---|---|---|---|---|---|
| LOL-v1 test | 115 | 6 | 0.7530 / 0.3238 | 0.7507 / 0.3250 | 0.5691 / 0.4612 | -0.0023 (0/6), p 0.06 | +0.0013 (1/5), p 0.13 |
| LOL-v2 real | 91 | 4 | 0.7195 / 0.3386 | 0.7148 / 0.3415 | 0.5771 / 0.3799 | -0.0047 (0/4), p 0.13 | +0.0030 (0/4), p 0.13 |
| LOL-v2 synthetic | 100 | 85 | 0.7535 / 0.2867 | 0.7760 / 0.2662 | 0.7992 / 0.2426 | +0.0225 (75/10), p 6e-13 | -0.0205 (74/11), p 3e-12 |
| SICE Part 1 | 115 | 105 | 0.7187 / 0.2910 | 0.7269 / 0.2775 | 0.7346 / 0.2711 | +0.0082 (60/45), p 0.054 | -0.0135 (63/42), p 0.005 |
| SICE Part 2 | 767 | 609 | 0.6050 / 0.3388 | 0.6052 / 0.3258 | 0.6047 / 0.3059 | +0.0002 (228/381), p 0.005 | -0.0129 (445/164), p 7e-38 |

- Noisy sets: the 6 LOL-v1 and 4 LOL-v2 real images that skip RTV (noise 0.0023 to 0.0151) are all worse
  by SSIM than with RTV; the means fall by 0.002 and 0.005 SSIM, not significant after Holm.
- Clean sets: LPIPS falls by 0.021, 0.013 and 0.013. SSIM rises by 0.023 on synthetic LOL-v2; on SICE Part
  1 the gain (0.008) is not significant, and on Part 2 the mean is unchanged while more shots are worse
  (381 against 228; rank-biserial -0.15, so the significant Wilcoxon test points to a loss).
- Share of the msrcr-n to MSRCR gap closed: synthetic LOL-v2 49% (SSIM) and 47% (LPIPS), SICE Part 1 51%
  and 68%, SICE Part 2 39% (LPIPS; no SSIM gap). Against MSRCR of the input, msrcr-auto is worse on every
  clean image that keeps RTV by SSIM on synthetic LOL-v2 (15 of 15) and by LPIPS on SICE Part 2 (155 of
  158). Those images have noise 0.015 to 0.067, inside the range of the LOL images (0.002 to 0.091): the
  estimate separates the collections better than it separates images.
- Against the other methods on SICE Part 2: LIME 0.620 / 0.194, Zero-DCE 0.640 / 0.189, msrcr-auto
  0.605 / 0.326.
- Time (`switch_runtime`, one process, 600 x 400): 2.10 s on eval15/22 (keeps RTV), 0.34 s on eval15/1
  (skips RTV; its noise 0.0151 is just below tau).

## 25. the paper's pipeline in the setting its figures support (audit)

`results/reproduce_figures/` and `results/paper_pipeline/` (stages `reproduce_figures`, `paper_pipeline`).
Background and evidence: `reproduction_decisions.md`. Post hoc: added after every test set had been seen;
no setting of our methods was changed.

On the paper's ten images the figure-supported setting reproduces fig. 7 (rmse 0.20 on a 0 to 42 scale,
image our485/44, where the fitness optimum is 42.06 against the paper's 42.0534), puts the optimum on
the main edge for all ten images, and gives SD 67.17, IE 7.810, AG 10.12 against 65.70, 7.785, 7.52.

LOL test images (n = 115), ABC seed 0, means:

| method | PSNR | SSIM | LPIPS | NIQE | LOE |
|---|---|---|---|---|---|
| Sun et al., figure-supported | 15.68 | 0.447 | 0.495 | 8.08 | 323 |
| Sun et al., study baseline (chain) | 15.74 | 0.495 | 0.497 | 8.00 | 301 |
| msrcr-auto (the command's default) | 16.05 | 0.751 | 0.325 | 6.50 | 560 |
| msrcr-n | 16.10 | 0.753 | 0.324 | 6.46 | 561 |
| MSRCR | 15.42 | 0.569 | 0.461 | 7.94 | 509 |
| LIME | 15.86 | 0.401 | 0.490 | 8.82 | 287 |
| Zero-DCE | 13.61 | 0.508 | 0.418 | 8.27 | 151 |
| HE | 15.12 | 0.383 | 0.555 | 8.68 | 165 |

Paired against the figure-supported pipeline (Wilcoxon, Holm over 35 tests): msrcr-auto has a higher
SSIM on 110 images (+0.303), a lower LPIPS on 97 (-0.170) and a lower NIQE on 102 (-1.58), all with
p below 1e-13, and a higher LOE on 103 (+238). PSNR does not differ (+0.37, 57 against 58 images).
The chain baseline's SSIM is 0.048 higher than the figure-supported pipeline's (108 images); LPIPS,
PSNR and NIQE do not differ. The optimum is on the main edge for 104 of 115 images.

## 26. the proposal's study repeated on the figure-supported pipeline (audit)

`results_paper/` (stages baseline, grid, tune_variants, evaluate run with `LOWLIGHT_PIPELINE=paper
LOWLIGHT_RESULTS=results_paper`). Same tune set, grids, selection rule (mean SSIM, frozen weights) and
test images as sections 2 to 5. Post hoc: every test image had been seen before.

Selected on the tune set: lambda 0.05, sigma 6, the largest values of the grid, so the optimum may lie
beyond it (tune SSIM 0.4622 against 0.4449 for the paper's setting and 0.4013 without RTV). In this
pipeline RTV estimates the illumination, and a smoother estimate is better; in the study's baseline,
where RTV smooths the image before MSRCR, the smallest lambda won. Variants: A kappa 0.5, B kappa 2,
C and C0 spread 3, D = B inside C, all at (0.05, 6).

LOL test images (n = 115), frozen weights of the paper's setting, means:

| method | PSNR | SSIM | LPIPS | NIQE | LOE |
|---|---|---|---|---|---|
| paper's RTV (0.01, 3) | 15.68 | 0.4473 | 0.4946 | 8.08 | 323 |
| tuned fixed (0.05, 6) | 15.71 | 0.4625 | 0.4856 | 8.06 | 293 |
| no RTV | 15.70 | 0.4100 | 0.5486 | 8.38 | 330 |
| A | 15.70 | 0.4625 | 0.4858 | 8.06 | 295 |
| B | 15.74 | 0.4657 | 0.4854 | 8.08 | 287 |
| C | 15.76 | 0.4677 | 0.4851 | 8.07 | 267 |
| C0 | 15.75 | 0.4633 | 0.4851 | 8.06 | 282 |
| D | 15.77 | 0.4696 | 0.4858 | 8.10 | 264 |

Paired tests (Wilcoxon, Holm within each reference and metric): the tuned setting beats the paper's
by +0.0152 SSIM (105 of 115 images) and -0.0090 LPIPS (77). Against the tuned setting, B, C and D
raise SSIM by 0.0032, 0.0052 and 0.0071 (95, 105 and 103 images, p below 1e-12); A does not differ;
no variant lowers LPIPS (differences of 0.0005 or less). Removing RTV costs 0.0525 SSIM. So in the
figure-supported pipeline the adaptive variants help a little, which they did not in the baseline, but
the pipeline's SSIM stays near 0.46, far below the 0.751 of `msrcr-auto` (section 25).

With ABC re-run per method (`results_paper/stats/`; eval15 mean of 5 seeds, holdout seed 0) the small
gains of the variants disappear. SSIM / LPIPS means:

| method | eval15 (n = 15) | holdout (n = 100) |
|---|---|---|
| paper's RTV | 0.4509 / 0.4286 | 0.4468 / 0.5046 |
| tuned fixed | 0.4453 / 0.4389 | 0.4555 / 0.4999 |
| no RTV | 0.3958 / 0.4856 | 0.4074 / 0.5577 |
| A | 0.4455 / 0.4383 | 0.4557 / 0.4995 |
| B | 0.4441 / 0.4427 | 0.4558 / 0.5017 |
| C | 0.4424 / 0.4460 | 0.4557 / 0.5033 |
| C0 | 0.4455 / 0.4386 | 0.4566 / 0.4985 |
| D | 0.4419 / 0.4483 | 0.4555 / 0.5052 |

Against the tuned setting no variant has a higher SSIM after Holm's correction on either set
(differences within 0.0034), and B, C and D have a higher LPIPS on the holdout (+0.0018 to +0.0053,
worse on 84 to 93 of 100 images). The tuned setting beats the paper's on the holdout (+0.0087 SSIM,
64 images) but not on eval15 (-0.0055 SSIM, LPIPS 0.0103 higher on 12 of 15). Removing RTV costs
0.048 to 0.050 SSIM on both. Both pipelines answer the proposal's question the same way:
with the fusion re-optimised, adaptive RTV variants do not beat a tuned fixed setting.

Past the grid's edge (`results_paper/grid_extension/summary.csv`, stage `paper_grid_extension`, tune
set, frozen weights): the tune SSIM keeps rising slowly with lambda, 0.4622 at 0.05, 0.4670 at 0.1,
0.4702 at 0.2 and 0.4721 at 0.4 (sigma 6; sigma 9 differs by 0.0002 at most), while LPIPS stays at
0.479 to 0.481. Section 29 follows the grid further and tests its end point.


## 27. the extensions repeated on the figure-supported pipeline (audit)

`results_paper/` (stages tune_exposure, evaluate_exposure, cross_dataset, tune_noise, evaluate_noise,
exposure_sweep, sice, sice2_abc, stats_extension with `LOWLIGHT_PIPELINE=paper
LOWLIGHT_RESULTS=results_paper`, then `paper_sice2_baselines` and `paper_extension_summary`). Same tune
set, grids and selection rule as sections 12 to 22. Post hoc: every test image had been seen before, so
this is a check of the earlier conclusions, not a new test.

Selected on the tune set: E and EC0 lambda 0.2, sigma 3 (the largest lambda of E's grid; EC0 spread 3),
E0 lambda 0.01, sigma 3 by definition, N and NC0 lambda 0.2, sigma 3, gamma 1, s_ref 0.0308. Tune SSIM:
E 0.4568, EC0 0.4592, N 0.4531, NC0 0.4553, against 0.4622 for the tuned fixed RTV (section 26), so the
fixed setting already leads on the tune set.

Means with ABC re-run per method (eval15: 5 seeds; the rest: seed 0), SSIM / LPIPS:

| method | eval15 (15) | holdout (100) | LOL-v2 real (91) | LOL-v2 synthetic (100) |
|---|---|---|---|---|
| paper's RTV | 0.4509 / 0.4286 | 0.4468 / 0.5046 | 0.4232 / 0.4635 | 0.6663 / 0.3827 |
| tuned fixed | 0.4453 / 0.4389 | 0.4555 / 0.4999 | 0.4269 / 0.4645 | 0.7317 / 0.3335 |
| C0 | 0.4455 / 0.4386 | 0.4566 / 0.4985 | 0.4273 / 0.4641 | 0.7419 / 0.3236 |
| E0 | 0.4253 / 0.4741 | 0.4211 / 0.5585 | 0.4083 / 0.5025 | 0.6290 / 0.4068 |
| E | 0.4443 / 0.4416 | 0.4543 / 0.5047 | 0.4234 / 0.4694 | 0.7428 / 0.3184 |
| EC0 | 0.4440 / 0.4418 | 0.4552 / 0.5043 | 0.4242 / 0.4692 | 0.7515 / 0.3107 |
| N | 0.4499 / 0.4377 | 0.4493 / 0.5092 | 0.4230 / 0.4705 | 0.6810 / 0.3723 |
| NC0 | 0.4501 / 0.4373 | 0.4513 / 0.5084 | 0.4241 / 0.4697 | 0.7007 / 0.3548 |

Paired against the tuned fixed RTV (`results_paper/stats_extension/comparisons.csv`; Wilcoxon, Holm as
in sections 13 and 18; images better/worse):

- LOL holdout: E SSIM -0.0012 (40/60), LPIPS +0.0048 (21/79, p 1e-7); EC0 LPIPS +0.0044 (16/84); N SSIM
  -0.0062 (29/71), LPIPS +0.0093 (17/83); NC0 SSIM -0.0042, LPIPS +0.0085 (9/91). eval15: no difference
  after Holm for E, EC0, N or NC0.
- LOL-v2 real: E SSIM -0.0035 (32/59), LPIPS +0.0049 (22/69); EC0 -0.0028, +0.0047; N -0.0039 (32/59),
  +0.0060 (14/77); NC0 -0.0029, +0.0052; all Holm p below 3e-5. EC0 and NC0 lower LOE by 10 and 13.
- LOL-v2 synthetic: E SSIM +0.0111 (59/41, p 0.008), LPIPS -0.0151 (p 0.12); EC0 SSIM +0.0197 (64/36),
  LPIPS -0.0229 (64/36, p 4e-5), LOE -111 (92/8); C0 SSIM +0.0102 (76/24), LPIPS -0.0100 (79/21); N SSIM
  -0.0507 (7/93), LPIPS +0.0387 (13/87); NC0 -0.0310, +0.0213.
- E0 against the paper's setting: worse on every set (SSIM -0.015 to -0.037, LPIPS +0.024 to +0.054).
  In the baseline E0 had most of the tuning gain (section 13); here the paper's lambda on a normalised
  input smooths the illumination map less than the tuned setting does.
- Exposure sweep (frozen weights, gains 0.5 to 2): E - tuned SSIM -0.0061 at gain 0.5 to -0.0002 at
  gain 2, LPIPS +0.0087 to +0.0049, worse on 97 or more of 115 images at every gain. The tuned fixed
  RTV loses 0.016 SSIM from gain 1 to gain 0.5 (0.4625 to 0.4464), E 0.018 (0.4581 to 0.4403): E does
  not make this pipeline less sensitive to the input's exposure.

SICE Part 1 (115 shots, ABC seed 0; Holm over E, N and the paper's RTV against tuned), SSIM / LPIPS:
paper's RTV 0.6293 / 0.3983, tuned 0.6729 / 0.3660, E 0.6645 / 0.3689, N 0.6236 / 0.4122. E - tuned
SSIM -0.0085 (22/93), LPIPS +0.0029 (26/89), LOE -61 (82/33); N - tuned SSIM -0.0494 (9/106), LPIPS
+0.0462 (14/101), LOE +183. In the baseline N was the best pipeline here (section 20: SSIM +0.0140,
LPIPS -0.0394 against tuned).

SICE Part 2 (767 shots, ABC seed 0; same family), SSIM / LPIPS: paper's RTV 0.5526 / 0.3615, tuned
0.5905 / 0.3246, E 0.5856 / 0.3278, N 0.5573 / 0.3593. E - tuned SSIM -0.0050 (208/559), LPIPS +0.0032
(240/527), LOE -27 (480/287); N - tuned SSIM -0.0333 (81/686), LPIPS +0.0347 (134/633), LOE +168; tuned
against the paper's RTV SSIM +0.0379 (679/88), LPIPS -0.0368 (609/158). In the baseline N led the tuned
setting here (section 22: 0.578 / 0.337 against 0.571 / 0.358). The first sice2_abc run of this repeat
took the two fixed-RTV rows from the command, which runs the study's baseline; `experiments.sice2` now
builds them on the active setting and `paper_sice2_baselines` replaced those rows. Both SICE tables are
in `results_paper/extension_summary/`.

Reading. In the baseline RTV smooths the image that MSRCR then enhances, so smoothing less where the
input is clean (N) or scaling the smoothing to the exposure (E) changes the output directly, and both
helped. In the figure-supported pipeline RTV only gives the illumination map inside MSRCR of the
input, a smoother map is better on every set (sections 26 and 27), and a variant that smooths less
somewhere loses. The one gain that carries over is on LOL-v2 synthetic, where C0, E and EC0 beat the
tuned fixed RTV by 0.010 to 0.020 SSIM. The conclusions of sections 12 to 22 therefore hold for the
study's baseline only; on the figure-supported pipeline the tuned fixed RTV is the setting to use.

## 28. why the figure-supported output is sharper than table 5 (audit)

`results/reproduce_sharpness/` (stage `reproduce_sharpness`, the paper's ten images; needs the figures
extracted by `tools/extract_paper_figures.py`). Full account in `docs/reproduction_decisions.md`.

- Mean AG: normal-light reference 4.47, paper's table 5 7.52, our output 10.12; main layer 10.95,
  compensation layer 8.50, HE of the input 11.63. Share of the gradient in the flatter half of the
  scene: output 0.306, reference 0.122.
- Main-layer smoothing with the AG weight refitted to fig. 7 and weights from the fitness grid:

| WGIF radius, lambda | AG weight | fig. 7 rmse | AG (err) | SD err | share of main layer | fig. 10 tone |
|---|---|---|---|---|---|---|
| 16, 1/128 (PAPER) | 4.27 | 0.19 | 9.98 (32.5%) | 3.2% | 0.72 | 5.9 |
| 16, 1/32 | 4.65 | 0.33 | 9.34 (23.9%) | 3.0% | 0.59 | 8.7 |
| 16, 1/8 | 5.06 | 0.17 | 8.59 (13.9%) | 5.7% | 0.51 | 11.1 |
| 4, 1/4 | 4.10 | 0.22 | 7.93 (8.6%) | 4.0% | 0.51 | 11.0 |
| 4, 1/2 | 4.00 | 0.21 | 7.61 (7.2%) | 5.4% | 0.43 | 13.2 |

- Fig. 4, AG of the WGIF panel over the HE panel: paper 0.798; ours 0.927 (16, 1/128), 0.837 (16, 1/32),
  0.699 (16, 1/8).
- Fig. 10, AG relative to the MSRCR column (mean of ten rows): SSR panels 1.053, ours at panel size
  1.061, tables 1.058; output panels 2.262, ours at panel size 2.162, table 5 over table 4 1.331.

The paper's printed outputs are as sharp as ours; its table 5 is not consistent with them. A stronger
WGIF would match the table and fig. 7 but not fig. 10, so PAPER is unchanged.

## 29. past the edge of the lambda grids on the figure-supported pipeline (audit)

`results_paper/grid_edge/` (stage `paper_grid_edge`). Post hoc. In sections 26 and 27 the tune set chose
the largest lambda of the grid for the fixed RTV (0.05), E (0.2) and N (0.2). Here each grid is
continued to lambda 3.2 with its sigma kept (tune set, frozen weights), and the best setting of each
family is run on the 115 LOL test images with ABC (seed 0).

Tune SSIM / LPIPS by lambda:

| lambda | fixed (sigma 6) | E (sigma 3) | N (sigma 3) |
|---|---|---|---|
| 0.05 | 0.4622 / 0.4799 | | |
| 0.2 | 0.4702 / 0.4798 | 0.4568 / 0.4876 | 0.4531 / 0.4888 |
| 0.4 | 0.4721 / 0.4809 | 0.4649 / 0.4842 | 0.4607 / 0.4867 |
| 0.8 | 0.4732 / 0.4818 | 0.4699 / 0.4831 | 0.4665 / 0.4865 |
| 1.6 | 0.4737 / 0.4828 | 0.4726 / 0.4826 | 0.4699 / 0.4862 |
| 3.2 | 0.4740 / 0.4835 | 0.4739 / 0.4828 | 0.4723 / 0.4850 |

All three families level off near SSIM 0.474, and the rule (largest tune SSIM) picks 3.2 for each. On
the test images with ABC re-run, SSIM / LPIPS / LOE: tuned (0.05, 6) 0.4542 / 0.4919 / 256, fixed 3.2
0.4512 / 0.5060 / 198, E 3.2 0.4511 / 0.5055 / 200, N 3.2 0.4502 / 0.5073 / 210. Against the tuned
setting the fixed RTV at 3.2 is lower in SSIM by 0.0030 (worse on 91 of 115), higher in LPIPS by 0.0141
(worse on 108) and lower in LOE by 58 (better on 112). E and N at 3.2 do not differ from the fixed RTV
at 3.2 in SSIM (Holm p 0.47 and 0.8) and differ by 0.0013 or less in LPIPS.

So nothing is gained past the edge: the tune-set gain with frozen weights (0.012 SSIM) does not survive
the ABC re-run, and at a large lambda the three families give the same output. The tuned fixed RTV of
section 26 stays the setting to use on this pipeline.

## 30. stages, fusion ratio and the switch on the figure-supported pipeline (audit)

`results_paper/stage_ablation/`, `fusion_analysis/`, `first_stage/` and `stats_extension/` (stages
stage_ablation_tune, stage_ablation, fusion_analysis, fusion_noise_rule, paper_first_stage,
paper_first_stage_summary, stats_extension with the two environment switches). These repeat sections
15, 16, 19 and 24 on the figure-supported pipeline. Post hoc. The first stage is here MSRCR of the
input with RTV's shared illumination map (`lowlight.pipeline.first_stage`); the compensation layer is
its HE followed by the bilateral filter (there is no gamma step).

Stage by stage with the tuned fixed RTV, SSIM / LPIPS:

| image | eval15 | holdout | LOL-v2 real | LOL-v2 synthetic |
|---|---|---|---|---|
| MSRCR of the input | 0.5951 / 0.4047 | 0.5653 / 0.4696 | 0.5771 / 0.3799 | 0.7992 / 0.2426 |
| first stage | 0.5954 / 0.3982 | 0.5672 / 0.4685 | 0.5767 / 0.3766 | 0.7572 / 0.2800 |
| + HE | 0.2855 / 0.5646 | 0.2796 / 0.6570 | 0.2837 / 0.5840 | 0.5512 / 0.3998 |
| + bilateral filter (compensation layer) | 0.6310 / 0.3620 | 0.6270 / 0.4118 | 0.5998 / 0.4012 | 0.6480 / 0.4342 |
| main layer | 0.4024 / 0.4949 | 0.4133 / 0.5540 | 0.3843 / 0.5223 | 0.7566 / 0.2799 |
| pipeline, ABC | 0.4454 / 0.4388 | 0.4555 / 0.4999 | 0.4269 / 0.4645 | 0.7317 / 0.3335 |

- On the noisy real sets the compensation layer alone is the best image of the pipeline (SSIM 0.60 to
  0.63) and the main layer the worst (0.38 to 0.41); ABC gives the main layer about 0.8 of the weight,
  so the output lands near 0.45. On the clean synthetic set it is the other way round.
- The first stage does not differ from plain MSRCR on LOL (SSIM +0.0017, Holm p 0.055) or LOL-v2 real
  (-0.0004, p 0.87) and is worse on the clean sets: LOL-v2 synthetic -0.0419 (6/94), SICE Part 1
  -0.0252 (15/100), SICE Part 2 -0.0086 (185/582). Its LOE is 340 to 470 higher everywhere. In the
  baseline the first stage with N was the best classical output on the noisy sets (section 15); here
  RTV as an illumination map adds nothing to MSRCR. Among the RTV settings the tuned fixed one has the
  largest first-stage SSIM on the tune set (0.5891; paper's 0.5720, E 0.5697, N 0.5686).
- First stage against the whole pipeline (tuned, ABC): SSIM +0.1167 on LOL (99/16), +0.1498 on LOL-v2
  real (88/3), +0.0365 on SICE Part 1 (75/40), +0.0255 on LOL-v2 synthetic (p 0.075), +0.0055 on SICE
  Part 2 (311/456).
- The switch (first stage, or MSRCR when the noise estimate is below the study's threshold 0.0154,
  reused): sends 6 of 115 LOL, 4 of 91 LOL-v2 real, 85 of 100 LOL-v2 synthetic, 105 of 115 SICE Part 1
  and 609 of 767 SICE Part 2 images to MSRCR. SSIM: LOL 0.5717, LOL-v2 real 0.5775, LOL-v2 synthetic
  0.7929, SICE Part 1 0.7337, SICE Part 2 0.6027; against MSRCR alone +0.0026, +0.0005, -0.0062,
  -0.0009 and -0.0020. A switch has nothing to choose between here. The command's default, which uses
  the baseline's first stage with N, scores 0.751 on LOL (section 24).

Fusion ratio for the tuned fixed RTV, SSIM / LPIPS (t is the main layer's share):

| rule | eval15 | holdout | LOL-v2 real | LOL-v2 synthetic | SICE Part 1 | SICE Part 2 |
|---|---|---|---|---|---|---|
| ABC | 0.4454 / 0.4388 | 0.4555 / 0.4999 | 0.4269 / 0.4645 | 0.7317 / 0.3335 | 0.6729 / 0.3660 | 0.5905 / 0.3246 |
| fixed t = 0 (tune) | 0.6310 / 0.3620 | 0.6270 / 0.4118 | 0.5998 / 0.4012 | 0.6480 / 0.4342 | 0.6147 / 0.4446 | 0.5493 / 0.4204 |
| noise-aware t | 0.6291 / 0.3494 | 0.6332 / 0.3981 | 0.5997 / 0.3933 | 0.7554 / 0.3043 | 0.6904 / 0.3395 | 0.6036 / 0.3200 |
| oracle t (per image) | | | | | | 0.6154 / 0.3027 |

- The tune set picks t = 0 for every method: on LOL-like images the best fixed blend drops the main
  layer. That gains 0.17 to 0.19 SSIM over ABC on LOL and LOL-v2 real and loses 0.084 and 0.058 on
  LOL-v2 synthetic and SICE Part 1.
- The noise-aware ratio fitted on the tune set, t = clip(-0.40 ln(noise / 0.0308), 0, 1), is better
  than ABC on every set: SSIM +0.1837 (eval15, 15/0), +0.1777 (holdout, 99/1), +0.1728 (LOL-v2 real,
  91/0), +0.0237 (LOL-v2 synthetic, 60/40, Holm p 0.012), +0.0174 (SICE Part 1, 80/35); LPIPS -0.089,
  -0.102, -0.071, -0.029 (p 0.089) and -0.027.
- SICE Part 2 (767 shots, `results_paper/sice2_fusion/`, stage paper_sice2_fusion, rules reused from
  the tune set, never fitted on Part 2). Against ABC, SSIM for the paper's RTV / tuned / E / N: fixed
  t = 0 -0.0554 / -0.0412 / -0.0451 / -0.0540; noise-aware t +0.0340 (582/185) / +0.0130 (554/213) /
  +0.0081 (493/273) / +0.0328 (592/175); oracle +0.0524 / +0.0249 / +0.0223 / +0.0479. All SSIM
  Holm p below 1e-17. LPIPS with the noise-aware t: -0.056, -0.005 (p 0.24), +0.002 (p 0.54), -0.039.
  So the rule beats the search on SSIM here too and gets 65, 52, 36 and 68% of the gain of the best
  ratio per image; it helps most where ABC did worst (the paper's RTV and N). Mean t is 0.65, 0.51,
  0.51 and 0.61. This reverses the baseline, where the rule with N lost to ABC on Part 2 (SSIM -0.009, LPIPS
  +0.023, section 22): the rule was refitted on this pipeline's tune set and keeps more of the main
  layer (median t with N 0.65 here, 0.30 there).
- The best SICE Part 2 output of the pipeline (tuned, noise-aware t, 0.6036) is still below MSRCR with
  N alone (0.6050), LIME (0.6203) and Zero-DCE (0.6399), as with the baseline pipeline (section 22).
  The first stage with the tuned RTV gives 0.5961 and with E 0.5851 (fast phase, `results_paper/sice2/`).

Reading. Two conclusions of the study carry over to the figure-supported pipeline: the later stages
and the ABC fusion lose most of the quality on real low-light images, and a fusion ratio set from the
noise estimate replaces the search with a better result on every set. One does not: the first stage
with RTV is no better than MSRCR without it.

The sice stage run for section 27 stored MSRCR of the RTV output as its "MSRCR stage" rows; they were
not used in any text, `experiments.sice` now follows the active setting, and `paper_first_stage`
replaced them. The fast phase of sice2 was rerun on the figure-supported setting
(`results_paper/sice2/per_image_fast.csv`). Its rows for the command's own methods (msrcr-n, msrcr,
HE, LIME, Zero-DCE, pipeline-n) equal those in `results/sice2/` to the last digit, as they should. The
first-stage rows now use the shared illumination map, and the "msrcr-n, previous estimate" control
uses the N setting tuned on this pipeline (lambda 0.2, gamma 1.0 against 0.003 and 2.0), so both
differ from the baseline folder.
