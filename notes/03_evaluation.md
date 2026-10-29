# data, metrics and statistics

## lol dataset (wei, wang, yang, liu 2018)
C. Wei, W. Wang, W. Yang, J. Liu. "Deep Retinex Decomposition for Low-Light Enhancement". BMVC
2018. arXiv:1808.04560. PDF: `papers/wei2018_lol_retinexnet/wei2018_retinexnet_lol.pdf`.
- 500 real low/normal-light pairs, 400 x 600 PNG, mostly indoor. The low images were taken by
  changing exposure time and ISO with other camera settings fixed, so they carry real sensor
  noise. Pairs were aligned in three steps.
- split: `our485` (485 training pairs) and `eval15` (15 test pairs). The test files are
  1, 22, 23, 55, 79, 111, 146, 179, 493, 547, 665, 669, 748, 778, 780.
- we use the Hugging Face mirror `geekyrakshit/LoL-Dataset` (`lol_dataset.zip`, sha256
  419fddc4...a89de9a, checked after download). Local copy: `data/lol_dataset/` (not for git).
- Sun et al. used 200 random LOL images and report 10. Those 10 are all from `our485`.
- our methods have no training, but the tuned baselines and the variants' hyperparameters
  are chosen on data. Tuning must use images disjoint from the ones we report.

## paper metrics: sd, ie, ag (the exact conventions)
We recomputed the "Original Image" columns of tables 3 to 5 for all 500 LOL low images under
several conventions and searched for matches. Every row matches one image to 4 decimals with
these definitions (image ids in table order: our485 6, 26, 40, 44, 59, 80, 101, 106, 112, 123):

| metric | definition that reproduces the paper |
|---|---|
| SD | standard deviation of all pixel values of the RGB image pooled together (N-1 denominator, like MATLAB `std2` on the RGB array) |
| IE | entropy (log2) of the 256-bin histogram of `rgb2gray(img)` (BT.601 weights, rounded to uint8) |
| AG | per channel: `[gx, gy] = gradient(img)` (central differences, one-sided at the borders), `sum(sqrt((gx^2 + gy^2)/2)) / ((H-1)(W-1))`; mean over the 3 channels |

- eq. 26 in the paper divides by `W x H`; the numbers use `(W-1)(H-1)`, which is the
  widely circulated MATLAB `avg_gradient` routine. Our values were off by exactly
  `240000 / (599 x 399) = 1.00418` until we switched.
- the paper's IE values look truncated rather than rounded in the 4th decimal (5.34676 is printed
  5.3467).
- all three metrics reward contrast and noise: a noisy, over-stretched image scores high. They are
  only for comparability with the paper.

## full-reference metrics (against the LOL normal-light image)
- **PSNR**: `10 log10(255^2 / MSE)` over all RGB values of uint8 images.
- **SSIM** (Wang, Bovik, Sheikh, Simoncelli 2004, IEEE TIP 13(4):600-612,
  `papers/wang2004_ssim/`): 11 x 11 Gaussian window, sigma 1.5, K1 = 0.01, K2 = 0.03, L = 255,
  mean of the SSIM map over the valid region. For colour we compute it per RGB channel and
  average (the same as `skimage` with `gaussian_weights=True, use_sample_covariance=False`).
- **LPIPS** (Zhang, Isola, Efros, Shechtman, Wang 2018, CVPR, arXiv:1801.03924,
  `papers/zhang2018_lpips/`): deep features from L layers, unit-normalised per channel, scaled by
  learned per-channel weights, squared L2 difference, averaged spatially and summed over layers.
  Lower is better. We use the authors' `lpips` package (v0.1 weights, AlexNet). A learned metric
  needs the released weights, so this one is not written from scratch.

## no-reference metrics
- **NIQE** (Mittal, Soundararajan, Bovik 2013, IEEE SPL 20(3):209-212,
  `papers/mittal2013_niqe/`): fit a multivariate Gaussian to 36 natural-scene-statistics features
  of 96 x 96 patches and measure its distance to a model fitted on 125 pristine images. Lower is
  better. The official release (in the same folder) fixes the details we follow: `rgb2gray`,
  crop to a multiple of 96, MSCN coefficients with a 7 x 7 Gaussian (sigma 7/6, replicate
  borders) and `(I - mu)/(sigma + 1)`, AGGD fits on the MSCN map and on four neighbour products
  (circular shifts), a second scale made with MATLAB `imresize(., 0.5)` (bicubic with
  antialiasing), `pinv` of the averaged covariance. The pristine model is the released
  `modelparameters.mat`.
- **LOE** (Wang, Zheng, Hu, Li 2013, IEEE TIP 22(9):3538-3548, closed access): lightness
  `L = max(R, G, B)`; for every pixel pair count whether the order `L(x) >= L(y)` differs between
  the input and the enhanced image; average over pixels. Lower means the enhancement kept the
  input's light/dark order (naturalness). The commonly used code downsamples so the short side
  is about 50 pixels to keep the pairwise count cheap; we could not check this against the
  closed NPE paper, so our code states the exact downsampling it uses. The reference is the
  low-light input, so noise in that input also flips orders. We also report LOE against the
  normal-light image.

## statistics
- each method gives one score per image, so comparisons are paired. With n = 15 (eval15) a
  two-sided Wilcoxon signed-rank test can reach p = 6e-5 if all differences agree. Its power for
  small, mixed effects is low.
- plan: Wilcoxon signed-rank (two-sided, exact for small n) on per-image differences against
  both baselines, Holm correction across the variant comparisons per metric, the median paired
  difference with a bootstrap 95% interval, and win/tie/loss counts. Friedman test across all
  methods as an omnibus test.
- the ABC stage adds randomness. Setting (ii) of the proposal re-runs ABC with several seeds
  and averages per image before testing, so the test is not inflated by seed noise.
