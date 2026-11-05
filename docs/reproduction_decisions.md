# reproducing sun et al. (2022): what the paper leaves open and how we chose

Every choice below is in `src/lowlight/pipeline.py` (`SunConfig`) or the module named. Numbers come
from `results/reproduce_paper10/per_image.csv` and the summary the stage prints (`python
src/run_experiments.py --experiment reproduce_paper10`), which runs the pipeline on the ten images of
the paper's tables 3 to 5.

## what we could pin down exactly

| question | answer | evidence |
|---|---|---|
| which images are in tables 3 to 5 | LOL our485 6, 26, 40, 44, 59, 80, 101, 106, 112, 123 | the "Original Image" SD, IE and AG of these images match all 30 table entries to 4 decimals (one printed SD has a dropped digit) |
| how SD, IE, AG are computed | SD over pooled RGB values (N-1); IE of `rgb2gray`; AG per channel with central differences divided by (H-1)(W-1) | same match; `tests/test_paper_metrics.py` checks it |
| which images are in tables 1 to 2 | our485 26, 40, 59, 80, 112 | their Gaussian-surround row is reproduced by the sigma = 100 SSR surround to within 0.3% (IE) and 1% (SD) |
| SSR / MSR / MSRCR settings and code | the dongb5 Python Retinex code (sigmas 15, 80, 250; G = 5, b = 25, alpha = 125, beta = 46, 1%/99% clip; SSR and MSR outputs min-max stretched per channel) | our implementation reproduces the paper's SSR, MSR and MSRCR columns to 1e-3 in 85 of 90 entries; four of the other five differ in one or two digits (e.g. 31.4849 printed as 34.4849), i.e. typos in the tables, and one (MSRCR AG, row 6: 7.0515 vs 8.7049) we cannot explain |
| RTV parameters | consistent with the official defaults lambda = 0.01, sigma = 3 | tables 1-2 (IE/SD of the RTV output) are matched within 0.02-0.04 (IE) and 0.08-0.17 (SD) by lambda = 0.01, sigma = 3; a lambda x sigma search on the five images puts lambda = 0.01 first, with sigma 1 to 3 equally close given residuals of the same size as the Gaussian check |
| ABC settings | n-pop 45, 100 iterations, limit 90, acceleration 1, every dimension perturbed, weights in [0, 1]^2 | stated in the paper; our run needs 9045 fitness evaluations per image |

## what we had to choose

| gap | our choice | why |
|---|---|---|
| how RTV feeds the compensation layer | **chain**: MSRCR (with its Gaussian surrounds) runs on the RTV output, as fig. 2 draws it | the alternative (RTV as the MSRCR surround of the original image) leaves all input noise in the reflectance; its outputs have AG 13.2 against the paper's 7.5. The chain gives SD 69.0 / IE 7.83 / AG 6.61 against 65.70 / 7.785 / 7.52. Tables 1-2 also treat the RTV output itself as the "irradiation component" |
| the undefined "intensity correction" of fig. 2 | **normalize**: output = (w1 M + w2 C) / (w1 + w2) | "clip" (the saturated sum the fitness sees) gives SD 87.7 vs 65.7; "normalize" and "stretch" both land near the paper, normalize slightly closer |
| fitness image | uint8(w1 M + w2 C), saturating | without saturation the fitness grows with both weights and the optimum is always (1, 1); with it there is an interior ridge, as in the paper's fig. 7, and ABC's optima (w1 = 0.56 to 1, w2 = 0.37 to 1) fall in the region the paper names |
| bilateral gamma exponent sign | as printed, `0.5^((I - m)/m)`, with I = F = the HE output and m its mean | the printed sign gives AG 6.61 and SD 69.0; the flipped sign gives AG 9.36 and SD 71.3, further from the paper. As printed, both branches darken (see notes); we keep it because it reproduces the paper better |
| HE | per RGB channel, OpenCV `equalizeHist` formula | the paper's HE figures show the hue shifts of per-channel HE |
| WGIF | self-guided per channel, radius 16, lambda 1/128, edge weight smoothed with a sigma = 1 Gaussian | values Li et al. (2015) use for single-image smoothing; not given by Sun et al. |
| bilateral filter | OpenCV semantics, d = 9, sigma_color = 75, sigma_space = 75 | OpenCV's example values; not given by Sun et al. |
| RTV implementation | IRLS with the official code's weights and schedule (lambda halved, sigma halved per iteration down to 0.5, 4 iterations); exact sparse LU solve; symmetric borders for the Gaussian | the official code solves loosely (PCG tolerance 0.1) and zero-pads; we solve exactly and avoid the dark border the zero padding creates |

## how close the reproduction is

On the paper's ten images (mean over images, ours vs paper):

| metric | ours | paper | mean abs. difference |
|---|---|---|---|
| SD | 68.99 | 65.70 | 3.29 |
| IE | 7.833 | 7.785 | 0.066 |
| AG | 6.61 | 7.52 | 2.05 |

The components the paper fully specifies (SSR, MSR, MSRCR, the metrics) reproduce exactly. The
end-to-end output is within 5% (SD), 1% (IE) and 12% (AG). The remaining gap is what the
unreported WGIF and bilateral-filter settings can explain: AG measures fine detail and noise,
which those two filters control.

## the ABC stage is a 2-d search

A dense 101 x 101 grid over [0, 1]^2 evaluates the same fitness 10201 times, about as many as ABC
(9045). ABC's optimum was at least as good as the grid's on all ten images (it is not limited to
the 0.01 grid spacing), and every optimum sits on an edge of the box: w1 = 1 on five images,
w2 = 1 on the other five. A grid search finds the same optima, so ABC is not needed
here.
