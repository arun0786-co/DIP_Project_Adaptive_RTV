# results

All numbers are read from the files under `results/` named in each section. Commands are in the
README. Methods and protocol: `variants_and_protocol.md`. Reproduction choices:
`reproduction_decisions.md`.

## 1. reproduction of Sun et al. (2022)

`results/reproduce_paper10/summary.txt`, figure `results/figures/reproduction_vs_paper.png`.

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

`results/baseline/log.txt` (default RTV lambda 0.01, sigma 3; ABC seed 0).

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
(`results/figures/abc_landscape_convergence.png` shows one landscape and three seeds converging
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
- B (texture-adaptive) is slightly below fixed RTV at the tuned setting and clearly below at the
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

`results/stats/summary.txt`, `results/stats/means.csv`, `results/stats/comparisons.csv`; figures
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
and split (p < 1e-5 on eval15 with frozen weights; see `results/stats/summary.txt`).

What the tables say:

- **Tuning the global lambda is the large effect.** Against the paper's default, the tuned fixed
  RTV improves LPIPS on 96 to 100% of test images (-0.033 to -0.050) and LOE (by about 20 with
  frozen weights). With ABC re-run it also raises SSIM by 0.016 to 0.021 on 83 to 93% of images.
  With frozen weights the SSIM gain is a skewed mean (+0.003 to +0.006, about half the images
  better), not a consistent shift.
- **Removing RTV is clearly worse** (SSIM -0.033 to -0.040, worse on 81 to 100% of images): RTV
  is needed as a pre-smoother, just far less of it than the paper uses.
- **C0, the equal-weight multi-scale fusion, is the only variant that improves on the tuned
  baseline in every setting:** LPIPS better on 89 to 100% of images (Holm p < 0.002 everywhere),
  LOE better by 3.9 to 5.2, NIQE better, and SSIM +0.0017 to +0.0019 with ABC re-run (p < 0.002).
  The gains are about a tenth of the tuning effect.
- **C (confidence-weighted fusion) is not better than C0**: similar SSIM with frozen weights,
  worse NIQE, and no SSIM gain on holdout with re-run. The edge-confidence weighting does not help.
- **A (illumination-adaptive) does not help**: SSIM slightly lower (significant on holdout), LPIPS
  slightly worse, NIQE slightly better (frozen holdout -0.030).
- **B (texture-adaptive) is consistently worse on LPIPS** (worse on 98 to 100% of images) and on
  SSIM with re-run on holdout; its only significant gain is +0.006 dB PSNR (frozen weights, holdout). **D** combines C with B and keeps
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
times and ABC 23.6 and 24.0 s.

| method | RTV step, s per 400 x 600 image |
|---|---|
| default, tuned, A, E0, E, N | 1.8 |
| B | 1.9 |
| C, C0 | 5.3 |
| EC0, NC0 | 5.5 |
| D | 5.7 |

Other stages for one image: main layer 0.12 s, MSRCR of the RTV output 0.48 s, compensation layer
after RTV 0.68 s, ABC 23.8 s (9048 fitness evaluations), all metrics 1.1 s. A, B, E and N cost the same
as fixed RTV because a per-pixel lambda, an exposure scale or a noise factor only changes the edge
weights or the input of the same sparse system; C, C0, D, EC0 and NC0 need three RTV solves. The whole
pipeline is dominated by ABC (23.8 of 26.0 s end to end), so C0's extra 3.5 s adds about 13%.

End to end through `lowlight enhance` (one image): msrcr-n 2.15 s, pipeline-n 2.54 s, sun2022 26.0 s,
sun2022-tuned 25.9 s, he < 0.01 s, msrcr 0.40 s, lime 0.43 s, zero-dce 0.37 s (including loading the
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
  that ratio really flags noise.
- The crops show the main visual effect: at lambda 0.01, RTV turns the dark input into a blur, and
  the default output is hazy with smeared edges (eval15/1, eval15/22); the tuned RTV keeps the
  structure. Without RTV the noise goes straight through. The variants are hard to tell apart by
  eye, in line with their small metric differences.

## 9. post-hoc: variant A in the opposite direction

`results/explore_reverse_A/summary.txt`. Not part of the planned comparison. Section 3 showed RTV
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

1. **Reproduction.** The pipeline is reproduced from scratch and documented
   (`reproduction_decisions.md`). Every fully specified component matches the paper exactly; the
   end-to-end SD/IE/AG are within 5, 1 and 12% of the paper on its own ten images.
2. **Variants.** A, B, C and D are implemented as drop-in replacements of the RTV step, plus C0
   (fusion ablation) and "no RTV".
3. **Comparison.** All methods were compared on 115 held-out LOL images with PSNR, SSIM, LPIPS,
   NIQE, LOE and SD/IE/AG, paired Wilcoxon tests with Holm correction, bootstrap intervals and
   Friedman tests, with ABC frozen and re-run over seeds.
4. **Which variant helps, at what cost, for which images.** The meaningful improvement is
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

`results/other_methods/`, `results/stage_ablation/` (test sets, and `log_tune.txt` for the tune set),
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
  removes the ABC search, 23.8 of the 26.0 s per image (section 7).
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
(LOL-v2), table `report/tables/tune_n.tex`.

- Noise estimate (`lowlight.noise`): Immerkaer's kernel, 1.4826 MAD / 6, on the luminance of the
  exposure-normalised input. s_ref = median over the 40 tune images = 0.03082.
- Tune set (frozen weights): E (gamma 0) SSIM 0.4855, LPIPS 0.4544; N gamma 1 0.4858, 0.4531; N gamma 2
  (selected) 0.4859, 0.4523; N + C0 0.4867, 0.4515.

ABC re-run, method minus tuned fixed RTV, mean difference (images better/worse); eval15 averaged over
five seeds per image:

| set | N SSIM | N LPIPS | N LOE | N+C0 SSIM | N+C0 LPIPS | N+C0 LOE |
|---|---|---|---|---|---|---|
| eval15 | +0.0038 (7/8) | -0.0217 (15/0) | +7.8 | +0.0056 (7/8) | -0.0248 (15/0) | +0.3 |
| holdout | +0.0041 (43/57) | -0.0239 (98/2) | +9.6 | +0.0052 (53/47) | -0.0267 (99/1) | +3.2 |
| LOL-v2 real | +0.0054 (35/56) | -0.0148 (77/14) | +10.6 | +0.0060 (38/53) | -0.0214 (87/4) | +1.0 |
| LOL-v2 synthetic | +0.0056 (53/47) | -0.0180 (77/23) | -14.9 | +0.0078 (64/36) | -0.0196 (81/19) | -15.6 |

- On LOL N matches E (eval15 SSIM 0.5206 / LPIPS 0.3767 against E's 0.5207 / 0.3783; holdout 0.5148 /
  0.4416 against 0.5160 / 0.4414); N + C0 has the lowest LPIPS of every pipeline version (0.3736 eval15,
  0.4388 holdout).
- LOL-v2 synthetic, where E was worse than tuned on 77 of 100 images (LPIPS 0.3619 against 0.3515), N
  is better than tuned on 77 (0.3335). No RTV is still best on LPIPS (0.3177); N closes about half of
  the tuned-to-no-RTV gap. SSIM: N 0.7276, N + C0 0.7298, no RTV 0.7282, tuned 0.7220, E 0.7178. With
  frozen weights N and N + C0 have the highest SSIM of all pipeline versions (0.7361, 0.7371).
- LOL-v2 real: N LPIPS 0.4285, N + C0 0.4219, E 0.4235, tuned 0.4433. N is slightly worse than E there
  (+0.0050, Holm p 0.008, E better on 57 of 91): LOL-v2 real is noisier than the tune set (median noise
  0.042), so N smooths more.

## 19. noise level and a noise-aware fusion ratio

`results/fusion_analysis/noise.csv`, `noise_rule.json`, `per_image.csv` (rule "noise"),
`log_noise_rule.txt`; `results/stats_extension/noise_levels.csv`, `noise_vs_oracle_t.csv`; figure
`report/figures/noise.pdf`, table `report/tables/fusion.tex`.

- Noise of the exposure-normalised input, median (quartiles): tune 0.0308 (0.024, 0.040), LOL-v1 test
  0.0338 (0.025, 0.043), LOL-v2 real 0.0417 (0.031, 0.050), LOL-v2 synthetic 0.0055 (0.003, 0.011),
  SICE 0.0067 (0.005, 0.009).
- Spearman rho of the per-image best t (max SSIM, N's layers) with the noise: all 461 images -0.74,
  tune -0.70, LOL-v1 test -0.54, LOL-v2 real -0.09 (p 0.41), LOL-v2 synthetic -0.21 (p 0.03), SICE
  +0.03 (p 0.77). Much of the relation is between datasets.
- Rule `t = clip(a + b ln(noise / s_ref), 0, 1)` on the 0.05 grid, a and b by max mean SSIM on tune:
  N a = 0.10, b = -0.15 (tune SSIM 0.6445; fixed t 0.6384; oracle 0.6555); tuned a = 0.15, b = -0.20.
  The fixed t per method on tune is unchanged (N and NC0: 0.05).

N's layers, mean SSIM / LPIPS by rule (ABC re-run seed 0):

| set | ABC | fixed t | noise t | oracle |
|---|---|---|---|---|
| eval15 | 0.521 / 0.377 | 0.615 / 0.386 | 0.615 / 0.371 | 0.625 / 0.360 |
| holdout | 0.515 / 0.442 | 0.642 / 0.403 | 0.647 / 0.391 | 0.663 / 0.371 |
| LOL-v2 real | 0.485 / 0.429 | 0.587 / 0.465 | 0.582 / 0.460 | 0.627 / 0.408 |
| LOL-v2 synthetic | 0.728 / 0.334 | 0.642 / 0.406 | 0.713 / 0.344 | 0.774 / 0.279 |
| SICE | 0.666 / 0.361 | 0.602 / 0.413 | 0.655 / 0.365 | 0.697 / 0.321 |

- On the real low-light sets the noise rule keeps the fixed t's SSIM gain over ABC (+0.09 to +0.13)
  and lowers LPIPS further on LOL. On the clean sets it predicts t about 0.35 and recovers 83 to 84%
  of the SSIM the fixed t loses against ABC, but stays 0.010 to 0.015 below ABC (oracle t there 0.6
  to 0.8; the tune noise only spans 0.005 to 0.085). For the tuned fixed RTV (steeper b) the rule beats
  ABC on both clean sets (SSIM 0.733 against 0.722 on LOL-v2 synthetic, 0.659 against 0.652 on SICE).

## 20. SICE: real exposures of the same scenes

`results/sice/` (per_image.csv, shots.json, log.txt), statistics in
`results/stats_extension/sice_comparisons.csv` and `sice_exposure_drop.csv`, tables
`report/tables/sice.tex` and `sice_drop.tex`, figure `report/figures/sice.pdf`. Nothing tuned on SICE.

- 47 Part 1 test scenes (pinned Hugging Face copy, hashes checked), area-downscaled to a 600 px long
  side (factor 3 to 10, median 9). Keep rule fixed before any method ran: shot mean max(R,G,B) below
  half the reference's. 115 shots in 47 scenes, 44 scenes with two or more; brightness 0.019 to 0.300
  (median 0.140).
- The downscaled JPEG shots are clean: median noise 0.0067 (LOL tune 0.031, LOL-v2 synthetic 0.0055),
  so N's lambda factor has median 0.047 (10% of shots at the 1/100 floor).

Means (pipelines: ABC run per method, seed 0):

| output | method | PSNR | SSIM | LPIPS | NIQE | LOE |
|---|---|---|---|---|---|---|
| pipeline | paper's (0.01, 3) | 16.40 | 0.632 | 0.426 | 4.89 | 482 |
| pipeline | tuned | 16.54 | 0.652 | 0.400 | 5.04 | 490 |
| pipeline | E | 16.56 | 0.654 | 0.396 | 5.01 | 488 |
| pipeline | N | 16.67 | 0.666 | 0.361 | 5.03 | 482 |
| first stage | MSRCR of tuned RTV | 16.39 | 0.621 | 0.425 | 6.21 | 703 |
| first stage | MSRCR of E | 16.45 | 0.626 | 0.426 | 6.32 | 714 |
| first stage | MSRCR of N | 16.66 | 0.718 | 0.291 | 4.57 | 664 |
| reference | HE | 16.57 | 0.647 | 0.361 | 4.77 | 148 |
| reference | MSRCR | 16.48 | 0.735 | 0.271 | 4.44 | 645 |
| reference | LIME | 15.91 | 0.644 | 0.273 | 5.01 | 356 |
| reference | Zero-DCE | 15.15 | 0.645 | 0.245 | 4.50 | 213 |

- Zero-DCE is not held out on SICE: its authors trained it on 2,422 of the 3,022 images of SICE Part 1
  (the rest for validation), and this copy's test scenes come from Part 1 (dataset card: "derived from
  the original SICE Dataset Part1"). Noticed after the run; every other method saw no SICE image.
- Paired (Holm over seven comparisons per metric): N - tuned SSIM +0.0138 (88/27), LPIPS -0.0396
  (105/10); N - E SSIM +0.0116 (86/29), LPIPS -0.0357 (105/10); E - tuned not significant (SSIM p 0.58,
  LPIPS p 0.19). First stage with N - pipeline N: SSIM +0.052 (91/24), LPIPS -0.069 (103/12), NIQE
  -0.46, LOE +181. First stage with N - MSRCR of the input: SSIM -0.017 (46/67), LPIPS +0.020 (46/67);
  - Zero-DCE: SSIM +0.073 (70/45), LPIPS +0.046 (33/82), LOE +450.
- Darkest quarter of the shots (median brightness 0.055, close to LOL): first stage with N has the
  lowest LPIPS of all methods (0.402; MSRCR 0.407, LIME 0.438, Zero-DCE 0.458), MSRCR the highest
  SSIM (0.623; first stage 0.611); Zero-DCE's SSIM drops to 0.364.
- Within a scene, brightest to darkest kept shot (44 scenes, median exposure ratio 1.74), SSIM lost:
  paper's 0.060, tuned 0.073, E 0.060, N 0.073, first stage with N 0.079, MSRCR 0.076, HE 0.117, LIME
  0.137, Zero-DCE 0.208. LPIPS gained: E 0.051, paper's 0.057, N 0.064, tuned 0.073, first stage 0.078,
  MSRCR 0.082, HE 0.106, LIME 0.105, Zero-DCE 0.143.
- Failure of the noise estimate: in sice/sample_46/low1 and low2, 74% and 87% of the pixels are black, more
  than half of the kernel responses are exactly zero and the MAD is 0, so N does not smooth (its first
  stage equals MSRCR of the input). No LOL or LOL-v2 image has this problem (at most 44% zero
  responses, LOL-v2 synthetic); the median SICE shot has 9%. On sample_60/low2 (estimate 0.00014) the
  missing smoothing costs N's first stage 0.16 SSIM against E's. Every method fails on these shots
  (Zero-DCE SSIM 0.05 to 0.21).

## 21. the lowlight command

`pyproject.toml`, `src/lowlight/api.py`, `cli.py`, `presets.py`; `results/final/` (selected.json,
per_image.csv, log.txt); `results/runtime/stages.csv`; table `report/tables/command.tex`.

- Methods: sun2022 (paper's RTV, ABC seed 0), sun2022-tuned, pipeline-n (N + noise-aware t),
  msrcr-n (MSRCR of N's structure image), he, msrcr, lime, zero-dce. Inputs are area-downscaled to a
  600 px long side by default.
- Default, by the rule in the protocol (max mean tune SSIM of the two N-based methods): msrcr-n 0.7551
  against pipeline-n 0.6445. E's first stage scores 0.7591 on tune but was not a candidate.
- Through `lowlight.api` on all 421 test images, the default gives exactly the experiment rows (max
  |SSIM difference| 0). `sun2022` through the API also matched the study's eval15/1 row exactly
  (SSIM 0.6888259155341011, checked once by hand).
- Means of the default: LOL-v1 test SSIM 0.753, LPIPS 0.324, NIQE 6.46, LOE 561; LOL-v2 real 0.720,
  0.339, 6.60, 604; LOL-v2 synthetic 0.755, 0.285, 4.64, 326; SICE 0.718, 0.291, 4.57, 664. Best SSIM of
  the eight methods on LOL-v1 test and LOL-v2 real; on the clean sets msrcr (SSIM) and zero-dce (LPIPS)
  are better, and zero-dce's LOE is 150 to 213 on every set.
- Time per 600 x 400 image: msrcr-n 2.2 s, pipeline-n 2.5 s, sun2022 26.0 s (section 7).

