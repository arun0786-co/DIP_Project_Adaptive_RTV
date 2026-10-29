# the building blocks

Notes on each method the pipeline uses, written for reimplementing it from scratch.

## retinex (land and mccann 1971)
E. H. Land, J. J. McCann. "Lightness and Retinex Theory". JOSA 61(1):1-11, 1971.
PDF: `papers/land1971_retinex/land1971_lightness_retinex.pdf`
- perceived lightness follows reflectance ratios across edges, not absolute intensity. Slow
  illumination gradients are discounted, sharp ratios at edges are kept.
- the image model used by every method below: `I = R * L`, with L smooth (illumination) and R
  carrying edges and texture (reflectance). Enhancement estimates L, then corrects L and/or R.
- the quality of the result depends on how well L follows true illumination boundaries: a
  too-smooth L across a strong edge gives halos in `R = I / L`, a too-detailed L removes texture
  from R and flattens the image.

## rtv: structure extraction from texture (xu, yan, xia, jia 2012)
L. Xu, Q. Yan, Y. Xia, J. Jia. "Structure Extraction from Texture via Relative Total Variation".
ACM TOG 31(6), SIGGRAPH Asia 2012. doi:10.1145/2366145.2366158.
PDF: `papers/xu2012_rtv/xu2012_rtv_structure_texture.pdf`. Official MATLAB code (read as a
reference only): `papers/xu2012_rtv/official_code/code/tsmooth.m`.

### the measure
- windowed total variation (eq. 2): `D_x(p) = sum_{q in R(p)} g_pq |(d_x S)_q|`.
- windowed inherent variation (eq. 4): `L_x(p) = | sum_{q in R(p)} g_pq (d_x S)_q |` (no modulus
  inside the sum).
- `g_pq` Gaussian with scale sigma (eq. 3). sigma sets the window, so it sets which pattern size
  counts as texture.
- key observation: in a window with only texture, gradients point both ways and cancel, so L is
  small while D stays large. At a real edge, gradients agree, so L is close to D. The ratio
  `D / L` is large for texture and noise and near 1 for structure.
- objective (eq. 5): `sum_p (S_p - I_p)^2 + lambda (D_x/(L_x + eps) + D_y/(L_y + eps))`.

### the solver (section 3.2)
- non-convex; solved by iteratively reweighted least squares. Each RTV term is rewritten
  as a quadratic in the gradient with weights from the previous iterate (eq. 7):
  `u_x = G_sigma * (1 / (|G_sigma * d_x S| + eps))` (eq. 8), `w_x = 1 / (|d_x S| + eps_s)` (eq. 9).
- each iteration solves (eq. 14) `(1 + lambda L^t) v_S = v_I` with
  `L^t = C_x' U_x W_x C_x + C_y' U_y W_y C_y`, a symmetric positive definite five-point Laplacian
  (forward differences). Sparse, so fast solvers work.
- 3 to 5 iterations are enough. Algorithm 1 shows 3; the code uses 4.
- colour: weights are computed from all three channels, so every channel uses the same matrix.

### parameters (section 4)
- pixel values in [0, 1]; `eps = 1e-3`, `eps_s = 2e-2` ("a bit larger helps preserve smoothly
  varying structures").
- lambda "typically varies in a small range [0.01, 0.03]"; raising lambda blurs but does not
  remove texture well.
- sigma in (0, 8], tuned per image to the texture scale; "tuning sigma is much more effective than
  tweaking lambda" (fig. 5). Decreasing sigma over the iterations sharpens edges.
- the project page shows lambda in {0.005 ... 0.03} and sigma in {0.5 ... 6} across examples.

### official code vs the paper (tsmooth.m)
- defaults lambda = 0.01, sigma = 3, sharpness (`eps_s`) = 0.02, 4 iterations; the demo uses
  `tsmooth(I, 0.015, 3)`.
- lambda is halved inside (`lambda = lambda/2`), so code lambda 0.01 is 0.005 in eq. 14.
- sigma is halved after every iteration, floored at 0.5.
- `u` is `1 / max(|d_x (G_sigma * S)|, eps)`: no outer Gaussian, unlike eq. 8.
- `w` uses the gradient magnitude `sqrt(f_x^2 + f_y^2)` (channel mean) for both directions,
  with `max(., eps_s)` instead of `+ eps_s`.
- solver: preconditioned conjugate gradient with modified incomplete Cholesky, tolerance 0.1,
  at most 100 iterations (a loose tolerance); falls back to a direct solve.
- Sun et al. used MATLAB, so this code with its defaults is the most likely RTV they ran.

### where a per-pixel lambda fits (the proposal's variants)
- put `lambda(p)` in front of each pixel's RTV term. After the reweighting step it only scales
  the edge weights in `L^t`, so the matrix stays sparse, symmetric and positive definite. The
  cost per iteration is unchanged.
- multiplying lambda by the ratio `D/L` (variant B) is the same as raising the RTV ratio to a
  higher power. It sharpens the texture/structure contrast that RTV already uses.

## msrcr (jobson, rahman, woodell 1997)
D. J. Jobson, Z. Rahman, G. A. Woodell. "A Multiscale Retinex for Bridging the Gap Between Color
Images and the Human Observation of Scenes". IEEE TIP 6(7):965-976, 1997 (closed access; the
NASA report `papers/jobson_rahman_woodell_msrcr/jobson_retinex_nasa_report.pdf` covers the same
method). Implementation reference: Petro, Sbert, Morel, "Multiscale Retinex", IPOL 4:71-88, 2014
(`papers/petro2014_ipol_msr/`).
- SSR per channel: `R_i = log I_i - log(F * I_i)`, F a Gaussian surround.
- MSR: average of SSR at three scales (15, 80, 250 are the usual values).
- colour restoration: `C_i = beta (log(alpha I_i) - log sum_j I_j)`, alpha = 125, beta = 46.
- MSRCR output is `G (C_i R_MSR,i + b)` then a stretch to the display range. The dongb5 Python
  code uses G = 5, b = 25, a per-channel min-max stretch to [0, 255], then "simplest colour
  balance": clip each channel to its 1% and 99% quantiles without re-stretching.

## guided filter and weighted guided filter
K. He, J. Sun, X. Tang. "Guided Image Filtering". IEEE TPAMI 35(6):1397-1409, 2013.
Z. Li, J. Zheng, Z. Zhu, W. Yao, S. Wu. "Weighted Guided Image Filtering". IEEE TIP 24(1):120-129,
2015. doi:10.1109/TIP.2014.2371234. PDF (accepted version):
`papers/li2015_wgif/li2015_wgif_accepted.pdf`.
- GIF: local linear model `Z = a G + b` in each `(2r+1)^2` window, ridge penalty `lambda a^2`.
  Closed form with box filters, O(N).
- WGIF: penalty `lambda / Gamma_G(p')` with
  `Gamma_G(p') = (1/N) sum_p (sigma^2_{G,1}(p') + eps) / (sigma^2_{G,1}(p) + eps)` (eq. 5),
  3x3 variances, `eps = (0.001 L)^2`. Gamma > 1 at edges (less smoothing), < 1 in flat areas.
  Gamma is smoothed by a Gaussian to avoid blocking (size not given).
- a and b (eq. 7 to 8): `a = (mu_GX - mu_G mu_X) / (sigma^2_G + lambda/Gamma)`,
  `b = mu_X - a mu_G`; output `Z = mean(a) G + mean(b)` (eq. 9 to 10).
- the values Li et al. use: lambda = 1/128, radius 16 for single-image detail enhancement;
  lambda = 1/1000 for haze removal; lambda = 1/4, radius 16 for exposure fusion.

## histogram equalization
- map each level through the normalised cumulative histogram. Per RGB channel it changes hues,
  which matches the strong colour shifts in Sun et al.'s figs. 4 and 6.
- the common 8-bit formula (OpenCV `equalizeHist`):
  `s = round(255 (cdf(r) - cdf_min) / (N - cdf_min))`.

## bilateral filter
- `out(p) = sum_q w_s(p,q) w_r(p,q) I(q) / sum_q w_s w_r`, spatial Gaussian times range Gaussian.
- the OpenCV version (most likely in Python code) uses a circular window of radius d/2, the L1
  colour distance summed over channels inside the range Gaussian, and reflect-101 borders. The
  common example values are d = 9, sigma_color = 75, sigma_space = 75.

## illumination-adaptive gamma (bilateral gamma)
- traditional bilateral gamma: average a brightening curve `I^g` and a darkening curve
  `1 - (1 - I)^g`.
- adaptive versions make g depend on the local illumination relative to its mean m. With a
  single curve `O = F^g`, an exponent like `g = 0.5^((m - I)/m)` is below 1 where `I < m`
  (brightens) and above 1 where `I > m` (darkens). Liu et al. (2016) describe this behaviour for
  their 2-D gamma correction (we only saw the abstract). Sun et al.'s eq. 24 prints the exponent
  with the opposite sign and adds a hard switch at 128; see `01_sun2022_core_paper.md`.

## artificial bee colony (karaboga 2005; karaboga and akay 2009)
D. Karaboga. "An Idea Based on Honey Bee Swarm for Numerical Optimization". Tech. report TR06,
Erciyes University, 2005. PDF: `papers/karaboga2005_abc/karaboga2005_abc_tr06.pdf`.
D. Karaboga, B. Akay. "A comparative study of Artificial Bee Colony algorithm". Applied
Mathematics and Computation 214(1):108-132, 2009 (closed access; cited in the proposal).
- food sources = candidate solutions; employed bees (one per source), onlookers, scouts.
- employed phase: `v_ij = x_ij + phi_ij (x_ij - x_kj)`, one random dimension j, random partner
  k != i, phi ~ U[-1, 1]; keep v if it is better (greedy).
- onlooker phase: pick sources with probability proportional to fitness, same move.
- scout phase: a source not improved for `limit` trials is replaced by a random one.
- control parameters: number of sources SN, `limit` (often SN x D), cycles.
- Sun et al.'s version perturbs every dimension and uses n-pop 45, 100 iterations, limit 90.
