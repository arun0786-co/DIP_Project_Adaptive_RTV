# reproducing sun et al. (2022): what the paper leaves open and how we chose

Every choice below is in `src/lowlight/pipeline.py` (`SunConfig`) or the module named. Numbers come
from `results/reproduce_paper10/per_image.csv` and the summary the stage prints (`python
src/run_experiments.py --experiment reproduce_paper10`), which runs the pipeline on the ten images of
the paper's tables 3 to 5.

## audit of 2026-11: the paper's figures support another reading

The choices below are the ones the study's experiments ran on (the "chain" reading). A later audit
compared our intermediate images with the paper's own figures, extracted from its PDF and registered
panel by panel, and found that they fit a different setting, `lowlight.pipeline.PAPER`:

| step | study baseline | what the paper's figures show | evidence |
|---|---|---|---|
| how RTV feeds MSRCR | MSRCR of the RTV output | RTV gives one illumination map, the channel mean of its output, used inside MSRCR of the input | fig. 6: the MSRCR panel is detailed and its colours match only the shared map; the chain layer is blurred. The text also says the original image is processed by MSRCR |
| gamma step | eq. 24 as printed (darkens by 22 levels) | no visible effect | fig. 6 panels C and D have the same tone curve to within 1.5 levels |
| bilateral filter | d 9, sigma 75 | stronger, sigma about 150 to 200 | fig. 7 fit |
| fitness | (SD + IE + AG) / 3 with the tables' AG | AG weighs 3 to 4.2 times as much (summed over the channels) | with the tables' AG no setting fits fig. 7 (rmse 4 to 6 on a 0 to 42 scale) |
| weights | optimum on either edge of the box | main layer weight 1, compensation about 0.4, on every image | fig. 10: each printed output is closest to 0.7 M + 0.3 C |

The panel comparisons are the stage `reproduce_panels` (`results/reproduce_panels/summary.csv`; the
figure images come from `tools/extract_paper_figures.py`, which needs PyMuPDF and the paper's PDF).
Each panel is registered against our image by a small search over position and size; the number is
the mean absolute difference after a Gaussian blur of sigma 3 ("tone difference"), so grain and JPEG
noise do not count. The input scores 0.6 to 0.8 and an exact method (MSRCR, fig. 10) 1.5.

| panel | candidate | tone difference |
|---|---|---|
| fig. 6, MSRCR | chain: MSRCR of the RTV output | 45.4 |
| | RTV as illumination, per channel | 7.8 |
| | RTV as illumination, shared map | 6.6 |
| | MSRCR of the input, no RTV | 11.2 |
| fig. 6, HE | chain / per channel / shared map / no RTV | 52.5 / 16.8 / 7.8 / 29.9 |
| fig. 6, gamma | no gamma step / as printed / flipped | 7.9 / 21.9 / 21.8 |
| fig. 6, bilateral filter | shared map, sigma 75 / 200; chain layer | 8.6 / 8.3; 49.7 |
| fig. 10, outputs (ten images) | study baseline (chain) | 17.9 |
| | figure-supported, ABC weights | 6.2 |
| | figure-supported layers at t = 0.3 / 0.5 / 0.7 / 0.9 | 16.4 / 9.8 / 5.7 / 9.2 |
| fig. 5, RTV | lambda 0.01, sigma 3 | 0.6 (SSIM 0.987) |
| fig. 4, HE | per channel | 2.4 |

Unchanged and confirmed by the figures: RTV lambda 0.01 and sigma 3 (fig. 5 panel against ours:
SSIM 0.987), per-channel HE (fig. 4: channel means equal).

`python src/run_experiments.py --experiment reproduce_figures` compares both settings on the ten images
(`results/reproduce_figures/summary.csv`):

| | SD (rel. err) | IE | AG | fig. 7 rmse | fitness optimum | optimum on the main edge |
|---|---|---|---|---|---|---|
| paper | 65.70 | 7.785 | 7.52 | | 42.0534 (fig. 9) | |
| study baseline | 68.99 (5.0%) | 7.833 (0.9%) | 6.61 (28.9%) | 6.11 | 32.7 to 34.8 | 5 of 10 |
| figure-supported | 67.17 (3.5%) | 7.810 (0.8%) | 10.12 (34.4%) | 0.20 (our485/44) | 42.06 on our485/44 | 10 of 10 |

Errors are means of the per-image relative errors. Fig. 7 was digitised from its colours
(`src/experiments/paper_fig7.csv`); its W1 axis is read as the compensation layer ("Image_1" in fig. 2).
The filter radius and diameter cannot be told apart from their strengths, and the AG weight trades off
against the filter strength, so the setting is one point of a family.

AG is the one statistic the figure-supported output misses: 10.12 against table 5's 7.52. The stage
`reproduce_sharpness` (`results/reproduce_sharpness/`) looks at why.

- What AG measures here. The normal-light references of the ten images have AG 4.47, so both the
  paper's outputs and ours are sharper than the scene. 31% of our output's gradient lies in the flatter
  half of the scene (the half where the reference has least detail), against 12% for the reference:
  the excess is amplified sensor noise, not recovered detail.
- Where it comes from. HE of the dark input has AG 11.63. The main layer, WGIF of that image with
  radius 16 and lambda 1/128, keeps 10.95; the compensation layer has 8.50; the output is about 0.7 of
  the first plus 0.3 of the second. So the main layer's smoothing strength, which the paper does not
  report, sets the output's AG.
- What a stronger WGIF does. With lambda 1/4 at radius 4 and the AG weight refitted, fig. 7 is still
  matched (rmse 0.22, maximum 42.20), SD and IE stay within 4.0% and 1.1%, and the AG error falls from
  33% to 8.6%. But ABC then gives the main layer about half the weight instead of 0.7, and the outputs
  move away from the printed fig. 10 (tone difference 11.0 against 5.9). Fig. 4 puts the paper's WGIF
  between the two: its WGIF panel has 0.80 of the HE panel's AG, ours 0.93 at lambda 1/128, 0.84 at
  1/32 and 0.70 at 1/8.
- What the paper's printed outputs say. AG can be measured on the panels of fig. 10 and compared
  between columns of the same row. Control: the SSR panels have 1.05 times the AG of the MSRCR panels,
  and tables 3 to 5 say 1.06. The output panels have 2.26 times the AG of the MSRCR panels; our outputs,
  reduced to the panels' size, have 2.16 times; table 5 over table 4 says 1.33. The outputs the paper
  prints are as sharp as ours, and sharper than its table 5.

So the higher AG is not a fault of the reproduction that we can find: the printed images agree with
ours, and the tabulated AG disagrees with the printed images. Either table 5 was computed on other
images than fig. 10 shows (another run, size or file format), or with stronger smoothing than the
figures were made with; the paper gives no way to tell. No setting was changed. The earlier statement that the reproduction is "within 5, 1 and 12%" held for the
ten-image means only; per image the baseline's AG is off by 29% on average.

The paper's statistics, recomputed from its tables 3 to 5: Friedman chi-square 52.671 (IE) and 48.386
(AG) as printed, 54.895 for SD against the printed 52.457; Wilcoxon Z 2.803 with asymptotic p 0.0051
as printed (the exact p is 0.002). The abstract's means imply input means of SD 14.26, IE 5.30 and AG
1.70; LOL's training split has 11.09, 4.72 and 1.44, so they are not means over 200 random LOL images.

On the 115 LOL test images the figure-supported pipeline scores SSIM 0.447 and LPIPS 0.495, the study
baseline 0.495 and 0.497 (`results/paper_pipeline`). The study's conclusions about RTV variants were
drawn on the baseline and have not been re-run on the figure-supported setting.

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
