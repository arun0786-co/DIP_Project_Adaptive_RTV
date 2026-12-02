# improvements to the command's default: protocol

Written on 2026-11-25, before any of the runs below. Code: `src/lowlight/finishing.py`,
`src/experiments/improve.py`; results in `results_improve/` (the study's `results/` are not changed).

## what is changed and why

The command's default, `msrcr-auto`, has a high SSIM on noisy captures but looks washed out (pale, flat)
and has a high lightness-order error. Two changes are tested.

1. MSRCR's last step. MSRCR (`lowlight.retinex.msrcr_from_log`) stretches each channel to [0, 255],
   then clips it to its 1% and 99% levels without stretching again. The gain 5 and offset 25 do nothing,
   because the stretch comes after them (checked: changing them changes no pixel). On eval15/1 the output
   only uses levels 61 to 216. The new last step ("finishing") has three settings:
   - `p_lo`, `p_hi`: the shares of pixels clipped at the dark and bright end of each channel,
     `p_lo` in {0, 0.005, 0.01, 0.02, 0.05}, `p_hi` in {0.95, 0.98, 0.99, 0.995, 1};
   - `restretch` in {no, yes}: stretch each channel's clipped range back to [0, 255];
   - `sat` in {1, 1.2, 1.4, 1.6}: colour strength, `Y + sat (RGB - Y)` with Y the BT.601 luma.

   200 settings. `(0.01, 0.99, no, 1)` is the current MSRCR exactly. One setting is shared by both
   branches of `msrcr-auto` (MSRCR of the input and MSRCR of N's structure image).
2. A smooth switch. `msrcr-auto` uses MSRCR of the input when the noise estimate s is below
   tau = 0.0154 and `msrcr-n` otherwise. The smooth version blends the two:
   `out = w MSRCR(input) + (1 - w) msrcr-n`, `w = clip((ln tau_hi - ln s) / (ln tau_hi - ln tau_lo), 0, 1)`,
   rounded to the 0.05 grid, w = 0 when s is undefined. `tau_lo <= tau_hi` from the grid of the fifth
   amendment, `s_ref 2^(k/4)`, k = -16, ..., 4; `tau_lo = tau_hi = tau` is the current switch.

## selection (tune images only)

The 80 images of the mixed tune set (`lowlight.data.mixed_tune`: 40 LOL tune images, 40 clean LOL-v2
synthetic training pairs). Criterion: the largest **mean SSIM minus mean LPIPS**. SSIM alone, the
study's criterion, favours the washed-out look the change is meant to fix; LPIPS alone ignores structure;
both are on a 0 to 1 scale. The SSIM-only choice is reported next to it.

- step A: the finishing setting, on the output of the current hard switch;
- step B: (tau_lo, tau_hi), with the finishing of step A; also with the current finishing, so the two
  changes can be judged separately.

Ties: the first setting in grid order.

## test

LOL-v1 test (eval15 + holdout, 115), LOL-v2 real (91), LOL-v2 synthetic (100), SICE Part 1 (115). SICE
Part 2 is not on this machine (disk space). **Every one of these sets has been seen before**, so the test
is a check, not a blind confirmation; a claim of improvement needs a set no decision has touched.

Methods: `msrcr-auto` (recomputed; its SSIM must equal the stored `results/switch/per_image.csv` row),
+ finishing, + smooth switch, + both. Metrics: PSNR, SSIM, LPIPS, NIQE, LOE, and two measures of the
washed-out look against the reference: colourfulness (Hasler and Suesstrunk 2003) and luma standard
deviation (contrast), each as output / reference. Paired Wilcoxon against `msrcr-auto`, Holm over the
four sets per metric and comparison.

## results (added after the runs)

Selected on the tune set (`results_improve/tune_finish/selected.json`, `tune_ramp/selected.json`):
finishing `p_lo` 0.005, `p_hi` 1, re-stretch, `sat` 1 (tune SSIM 0.7911 -> 0.8033, LPIPS 0.2701 -> 0.2568;
SSIM alone picks the same); smooth switch `tau_lo` 0.00229, `tau_hi` 0.06163 with the new finishing
(0.00272, 0.06163 with the current one). `tau_hi` is the largest value of the grid, so the optimum may lie
beyond it. Recomputed `msrcr-auto` equals the stored rows on all 421 test images (largest SSIM difference 0).

Test means, SSIM / LPIPS (`results_improve/test/means.csv`):

| set | msrcr-auto | + finishing | + smooth switch | + both |
|---|---|---|---|---|
| LOL-v1 test (115) | 0.7507 / 0.3250 | 0.7391 / 0.3230 | 0.7511 / 0.3095 | 0.7416 / 0.3059 |
| LOL-v2 real (91) | 0.7148 / 0.3415 | 0.7153 / 0.3298 | 0.7297 / 0.3071 | 0.7365 / 0.2914 |
| LOL-v2 synthetic (100) | 0.7760 / 0.2662 | 0.8092 / 0.2439 | 0.7831 / 0.2594 | 0.8199 / 0.2372 |
| SICE Part 1 (115) | 0.7269 / 0.2775 | 0.7209 / 0.2717 | 0.7354 / 0.2690 | 0.7312 / 0.2620 |

"+ both" against `msrcr-auto` (Holm over the four sets): LPIPS lower on every set (-0.016 to -0.050, Holm
p < 1e-6); SSIM higher on LOL-v2 real (+0.022) and synthetic (+0.044), unchanged on SICE Part 1 (p 0.13) and
lower on LOL-v1 (-0.009, p 0.05); LOE lower on LOL-v1 (-25) and LOL-v2 real (-35). The mean absolute
difference of the contrast ratio from 1 falls on every set (LOL-v1 0.32 -> 0.25, LOL-v2 real 0.30 -> 0.25,
synthetic 0.32 -> 0.19, SICE 0.30 -> 0.22), that of the colourfulness ratio a little (0.50 -> 0.50, 0.37 -> 0.33,
0.77 -> 0.72, 0.59 -> 0.54). Note: `comparisons.csv` tests the two ratios as "higher is better"; the right
reading is closeness to 1, given here. On LOL-v1 the finishing overshoots the reference's colourfulness
(mean ratio 1.10). Every test set had been seen before.

### SICE Part 2 (added on 2026-11-25, after the four sets above)

Space was freed and SICE Part 2 downloaded (checksum of the archive as in the study; extracted with
bsdtar, the 767 shots and 229 references; `tests/test_data.py` SICE2Tests pass). Nothing was re-selected:
the settings above were run unchanged, and Holm is now over five sets. The four-set run is kept in
`results_improve/test_4sets_before_sice2/`. Recomputed `msrcr-auto` equals the stored rows on all 1188 images.

| SICE Part 2 (767), SSIM / LPIPS / LOE | msrcr-auto | + finishing | + smooth switch | + both |
|---|---|---|---|---|
| | 0.6052 / 0.3258 / 434 | 0.6353 / 0.2928 / 437 | 0.6111 / 0.3177 / 428 | 0.6433 / 0.2848 / 431 |

"+ both" against `msrcr-auto`: SSIM +0.038 (better on 698 of 767), LPIPS -0.041 (711), LOE -3.6, all Holm
p < 1e-18; distance of the contrast ratio from 1 0.27 -> 0.16, of the colourfulness ratio 0.66 -> 0.59. For
reference (`results/sice2/`), Zero-DCE 0.640 / 0.189 / 226 and LIME 0.620 / 0.194 / 352: the mean SSIM is now
level with Zero-DCE's, the LPIPS and LOE remain far behind. SICE Part 2 was seen in the study but no setting
here was chosen on it.
