# sun et al. (2022), the core paper

Y. Sun, Z. Zhao, D. Jiang, X. Tong, B. Tao, G. Jiang, J. Kong, J. Yun, Y. Liu, X. Liu, G. Zhao,
Z. Fang. "Low-Illumination Image Enhancement Algorithm Based on Improved Multi-Scale Retinex and ABC
Algorithm Optimization". Frontiers in Bioengineering and Biotechnology 10:865820, 2022.
doi:10.3389/fbioe.2022.865820. Open access (CC BY).
PDF: `papers/sun2022_core/sun2022_lowlight_msr_abc.pdf`

## the method in one paragraph

The input is copied twice. The **compensation layer** estimates illumination with RTV (Xu et al.
2012), gets a reflectance with MSRCR using that illumination, then applies histogram equalization
(HE), an "improved bilateral gamma" correction and a bilateral filter. The **main feature layer**
is HE followed by a weighted guided image filter (WGIF). The two layers are fused as
`w1 * main + w2 * compensation`, with `(w1, w2)` chosen per image by an Artificial Bee Colony (ABC)
search that maximises `(SD + IE + AG) / 3`. Fig. 2 ends with an "intensity correction" box that the
text never explains.

```
input ─┬─ copy 1 (compensation): RTV -> MSRCR -> HE -> bilateral gamma -> bilateral filter ─┐
       └─ copy 2 (main feature): HE -> WGIF ─────────────────────────────────────────────────┤
                                       weighted fusion (w1, w2 from ABC) -> intensity correction -> output
```

## block by block, with the paper's equations

### retinex model (eq. 1 to 2)
- `I(x,y) = R(x,y) * L(x,y)`: image = reflectance x illumination.
- worked in log10 ("lg"): `lg I = lg R + lg L`.

### ssr, msr, msrcr (eq. 3 to 9)
- SSR: `r = lg I - lg(G * I)`, G a normalised Gaussian surround (eq. 5 writes `exp(-(x^2+y^2)/sigma^2)`).
- MSR: `r = sum_k w_k [lg I - lg(G_k * I)]`, K = 3, `w_k = 1/3`.
- MSRCR: `r_MSRCR,i = C_i * r_MSR,i`, `C_i = beta * (lg(alpha * I_i) - lg(sum_j I_j))`.
- "pixel values usually appear negative, so colour balance is achieved by linear mapping and
  adding overflow judgment" (a stretch to [0, 255] plus clipping).
- experiment settings: SSR sigma = 100; MSR sigmas 15, 80, 250; MSRCR sigmas 15, 80, 250,
  alpha = 125, beta = 46. These are exactly the defaults of the widely used Python Retinex code
  (github.com/dongb5/Retinex, `config.json`: sigma_list [15, 80, 250], G = 5, b = 25,
  alpha = 125, beta = 46, low_clip = 0.01, high_clip = 0.99, log10 throughout). The paper says it
  used MATLAB 2021b and Python 3.7, so this code is the likely source of their MSRCR.

### how rtv enters the reflectance (not spelled out)
- "the irradiation component ... is obtained by RTV ... and combines it with the multi-scale
  Retinex algorithm to obtain the reflection component".
- the natural reading: RTV's structure image replaces the Gaussian surround `G_k * I`. If one RTV
  map replaces all three surrounds, the multi-scale sum collapses to one term, so "multi-scale"
  then refers only to the name. The paper does not say which.

### gif and wgif, main feature layer (eq. 10 to 16)
- GIF (He et al. 2013): `O_i = a_k G_i + b_k` in window `w_k`; `a_k = (mean(G I) - mu_k Ibar_k) /
  (sigma_k^2 + eps)`, `b_k = Ibar_k - a_k mu_k`; output uses window-averaged `a`, `b`.
- WGIF (Li et al. 2015): `eps` becomes `eps / Gamma_G(i)` with
  `Gamma_G(p) = (1/N) sum_q (sigma^2_{G,1}(p) + gamma) / (sigma^2_{G,1}(q) + gamma)`,
  `sigma^2_{G,1}` the variance in a 3x3 window, `gamma = (0.001 L)^2`, L the dynamic range.
- not given: window radius, `eps` (lambda in Li et al.), which guide (self or gray).

### rtv (eq. 17 to 22)
- `S = argmin_S sum_p (S_p - I_p)^2 + lambda (D_x(p)/(L_x(p)+eps) + D_y(p)/(L_y(p)+eps))`.
- `D` windowed total variation, `L` windowed inherent variation, Gaussian window of scale sigma
  ("texture suppression factor").
- **lambda and sigma are never reported**, nor eps, iterations, or whether RTV runs on gray, V or RGB.
- tables 1 to 2: IE and SD of the illumination map for 5 images, RTV higher than a Gaussian
  surround (IE 4.70 to 5.36 vs 2.97 to 4.55). These are properties of the illumination map, not
  of the enhanced output.

### bilateral gamma (eq. 23 to 24)
- traditional: `O_d = I^g`, `O_b = 1 - (1 - I)^g`, `O = (O_d + O_b)/2`, g in (0, 1).
  With g < 1, `O_d` brightens and `O_b` darkens.
- "improved" (cited to Wang et al. 2021): `O_d = F^g`, `O_b = 1 - (1 - F)^g`,
  `O = a O_d + (1 - a) O_b`, with `g = 0.5^((I(x,y) - m)/m)`, m "the pixel average of the
  illuminated image", `a = 1` if `I(x,y) <= 128` else 0.
- as printed, for an image with m near 128 (an HE output): dark pixels get `g > 1`, so `O_d`
  darkens them; bright pixels get `g < 1`, so `O_b` also darkens them. Sun et al. cite Wang et
  al. (2021, paywalled) for the formula. The earlier illumination-adaptive 2-D gamma correction
  (Liu et al. 2016, Trans. Beijing Inst. Tech., abstract only) states the intent as "raise
  under-lit regions, lower over-lit regions". With the opposite sign, `g < 1` on the dark branch
  (brightens) but `g > 1` on the bright branch, which also brightens. So the printed formula does
  not do what the text says with either sign. The roles of `I` and `F` are also not defined.
  We implement it as printed and note it.
- bilateral filter after it: no parameters given.

### fusion and the fitness (eq. 25 to 28)
- `SD = sqrt(1/(WH) sum (P - mu)^2)`; `AG = sum sqrt(((df/dx)^2 + (df/dy)^2)/2) / (WH)`;
  `IE = -sum p log2 p` over 256 levels.
- `fitness = (SD + IE + AG) / 3`, equal weights, maximised.
- fig. 7: fitness over `w1, w2 in [0, 1]`, maximum "in w1 in [0.1, 1], w2 in [0.2, 1]".
  The weights are not constrained to sum to one.
- fig. 9: ABC converges at iteration 14 to fitness 42.0534. With output SD near 65 and AG near 7.5
  (tables 3 and 5) the fitness of the reported outputs would be near 27, so the fitness is
  evaluated on a different image than the final output (before the unexplained intensity
  correction, or on an unnormalised sum).

### abc (eq. 29 to 32)
- init `x_id = L_d + rand(0,1)(U_d - L_d)`.
- employed/onlooker move `x_new_id = x_id + a * lambda * (x_id - x_jd)`, lambda ~ U[-1, 1], a = 1
  ("acceleration coefficient"). Every dimension is perturbed, unlike Karaboga's original, which
  changes one random dimension.
- onlooker choice `p_i = fitness_i / sum fitness`.
- scout: reset a source after T failed trials.
- settings: 2 variables, max-iter 100, n-pop 45, limit 90 (= 2 x 45). About 9000 fitness calls
  per image for a 2-D problem.

## experiments as reported
- Windows 10, i5-6300HQ, MATLAB 2021b and Python 3.7, stats in SPSS 26.
- data: "LOLdataset", 200 low images "randomly selected", 10 shown in tables 3 to 5.
- **we identified the 10 images** (see `03_evaluation.md`): LOL `our485` (training split) images
  6, 26, 40, 44, 59, 80, 101, 106, 112, 123, in table order. All three original-image metrics
  match to 4 decimals.
- compared against SSR, MSR, MSRCR and two re-implemented papers (Zhai et al. 2021, Wang et al.
  2017).
- abstract means: IE 7.7878, AG 7.5560, SD 67.0154 (gains over input 2.4916, 5.8599, 52.7553).
  The 10-image table means are SD 65.70, IE 7.785, AG 7.523, so the abstract means are probably
  over the 200 images.
- stats: Friedman over 7 methods (chi^2 near 50, p < 0.001) and Wilcoxon signed-rank against each
  baseline (Z = -2.803, p = 0.005 every time).

## problems we found while reading
1. RTV lambda and sigma are not reported at all. The proposal says one fixed value is used
   without justification; it is fixed and also unreported.
2. the "intensity correction" step in fig. 2 is never described.
3. the bilateral gamma exponent contradicts its stated purpose (above).
4. the fitness value in fig. 9 (42.05) cannot belong to the reported outputs (near 27).
5. table 3: the MSRCR and Zhai et al. SD columns are identical, a copy error.
6. table 3 row 0 SD "12.355" is 12.7355 when recomputed from LOL our485/6 (a dropped digit).
7. the Wilcoxon result is the smallest p a two-sided signed-rank test can give with n = 10 when
   every difference has the same sign, so it adds nothing beyond "better on all 10 images".
8. SD, IE and AG all increase with contrast stretching and amplified noise. LOL has ground truth,
   but no full-reference metric (PSNR, SSIM) is reported.
9. every reported image comes from the LOL training split; the 15-image test split is unused.
10. a 2-D weight search with ~9000 evaluations: a 101 x 101 grid costs about the same and is exact.

## what this means for our project
- RTV is the single place where lambda and sigma act. It affects the output through the
  reflectance (MSRCR step) and then through everything downstream in the compensation layer.
- the main feature layer does not depend on RTV. Only the compensation layer and the fused
  weights change when RTV changes, which is why the proposal's "ABC frozen" setting isolates RTV.
- reproducing the paper means filling gaps 1 to 4 with documented choices. Our
  choices and how we made them are in `docs/reproduction_decisions.md`.
