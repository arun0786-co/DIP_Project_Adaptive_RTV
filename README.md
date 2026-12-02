# Adaptive RTV for low-light enhancement (DIP project)

Reproduction of Sun et al. (2022), "Low-Illumination Image Enhancement Algorithm Based on
Improved Multi-Scale Retinex and ABC Algorithm Optimization", and the study in our project proposal:
the pipeline's RTV step uses one global (lambda, sigma), and we
replace it with illumination-adaptive, texture-adaptive, multi-scale and combined variants,
evaluated on LOL against the paper's setting and a grid-tuned fixed setting.

After the proposal's study we added an exposure-normalised RTV (variant E, from a scaling law of
RTV), a noise-aware RTV (variant N) and a fusion ratio set from the same noise estimate, a
cross-dataset test on LOL-v2, a test on real exposures of the same scenes (SICE), an input-exposure
sweep, reference methods (HE, MSRCR, LIME, Zero-DCE), a stage-by-stage ablation and a test of whether
the ABC search is needed. The code is packaged as a command, `lowlight`, that runs every method on
your own images. The write-up is `dip_report.pdf` and the presentation `DIP_presentaiton.pdf`, both in
the repository root.

Every algorithm is implemented here with NumPy: RTV, histogram equalization, the bilateral
filter, the guided and weighted guided filters, SSR/MSR/MSRCR, the bilateral gamma correction,
ABC, the noise estimate, PSNR, SSIM, NIQE (port of the official release, with its pristine model),
LOE and the paper's SD/IE/AG. Libraries are used for the sparse LU solve of RTV's linear system
(`scipy.sparse`), statistics tests (`scipy.stats`), image I/O (Pillow), plots (matplotlib), checks
in the tests (`scipy.ndimage`, `skimage`), Zero-DCE (PyTorch, the authors' weights) and LPIPS, a
learned metric that needs the authors' `lpips` package and weights.

Audit note. A check of our intermediate images against the paper's own figures showed that the
study's baseline reads one step differently from the paper (how RTV feeds MSRCR). The setting the
figures support is `lowlight.pipeline.PAPER`; `dip_report.pdf` (Sections 2.1 and 4) has the evidence and
the comparison. On the 115 LOL test images that pipeline scores SSIM
0.447 and LPIPS 0.495, the command's default (`msrcr-auto`) 0.751 and 0.325, better on 110 and 97
images. The RTV-variant results below were measured on the study's baseline. Repeated on the
figure-supported pipeline (`results/results_paper/`), no variant beats
the tuned fixed RTV on LOL, LOL-v2 real or SICE; C0 and E gain 0.010 to 0.020 SSIM on LOL-v2
synthetic only. That pipeline's output is sharper (AG) than the paper's table 5 says; the paper's own
printed outputs are as sharp as ours (`results/reproduce_sharpness/`).

## Using the `lowlight` command

```text
git clone https://github.com/arun0786-co/DIP_Project_Adaptive_RTV.git && cd DIP_Project_Adaptive_RTV
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e .              # numpy, scipy, pillow
uv pip install --python .venv/bin/python -e ".[learned]"   # optional: torch, for zero-dce and LPIPS
# optional: the Zero-DCE weights into data/weights/ (see Data below)
```

```text
.venv/bin/lowlight enhance photo.jpg -o photo_out.png            # the default method, msrcr-blend
.venv/bin/lowlight enhance photos/ -o out/ --method pipeline-n   # every image in a folder
.venv/bin/lowlight methods                                       # list the methods
.venv/bin/lowlight metrics out.png --reference normal.png --input photo.jpg
```

From Python, `lowlight.api.enhance` takes and returns an h x w x 3 uint8 RGB array:

```python
from lowlight.api import enhance
from lowlight.cli import load

out = enhance(load("photo.jpg"))                  # load() downscales to a 600 px long side
out = enhance(load("photo.jpg"), method="sun2022")
```

The methods, with their time for one 600 x 400 image (one process, M4 Pro) and their mean scores on
the 115 LOL test images and on the 767 shots of SICE Part 2, which no method was tuned or trained on
(Table 12 of `dip_report.pdf` has all five test sets for `msrcr-auto` and `msrcr-blend`):

| method | what it runs | s / image | LOL SSIM | LOL LPIPS | SICE Part 2 SSIM | SICE Part 2 LPIPS |
|---|---|---|---|---|---|---|
| `msrcr-blend` (default) | MSRCR of the input and `msrcr-n` blended by the noise level, fuller contrast range (added later, see below) | about 2.3 (see below) | 0.742 | 0.306 | 0.643 | 0.285 |
| `msrcr-auto` (default until 2026-11) | `msrcr-n`, or MSRCR of the input when its noise is below a threshold | 2.1 / 0.3 | 0.751 | 0.325 | 0.605 | 0.326 |
| `msrcr-n` | noise-aware RTV (N), then MSRCR: the pipeline's first stage | 2.2 | 0.753 | 0.324 | 0.605 | 0.339 |
| `pipeline-n` | the full pipeline with N; fusion ratio from the noise level, no ABC | 2.5 | 0.643 | 0.389 | 0.569 | 0.360 |
| `sun2022` | Sun et al. (2022), the study's baseline: RTV (0.01, 3), ABC | 25.9 | 0.495 | 0.497 | 0.550 | 0.387 |
| `sun2022-tuned` | the same with RTV (0.001, 0.5), tuned on LOL | 26.1 | 0.512 | 0.457 | 0.571 | 0.358 |
| `sun2022-figures` | Sun et al. (2022) in the setting its figures support (audit) | not timed | 0.447 | 0.495 | not run | not run |
| `he` | histogram equalization of each channel | < 0.1 | 0.383 | 0.555 | 0.575 | 0.295 |
| `msrcr` | MSRCR (Jobson et al. 1997) of the input | 0.4 | 0.569 | 0.461 | 0.605 | 0.306 |
| `lime` | LIME (Guo et al. 2017), without its denoising step | 0.4 | 0.402 | 0.490 | 0.620 | 0.194 |
| `zero-dce` | Zero-DCE (Guo et al. 2020), the authors' weights | 0.4 | 0.508 | 0.418 | 0.640 | 0.189 |

- The default since 2026-11 is `msrcr-blend` (`dip_report.pdf`, Section 4.6; results in
  `results/results_improve/`). It changes two things in `msrcr-auto`: MSRCR's last step clips only the darkest
  0.5% of each channel and stretches the rest back to the full range (MSRCR left the output pale), and
  the switch becomes a blend of MSRCR of the input and `msrcr-n` that moves smoothly with the noise
  level. Both were chosen on the same 80 tune images by mean SSIM minus mean LPIPS. Against `msrcr-auto`
  it lowers LPIPS on all five test sets (by 0.016 to 0.050), raises SSIM on four (on LOL-v1 it is 0.009
  lower), and lowers LOE on the real captures; on SICE Part 2 SSIM rises by 0.038 and LPIPS falls by
  0.041 (better on 698 and 711 of 767 shots). Every test set had been seen before, so this is a check
  on known data. Zero-DCE and LIME still have a far lower LPIPS and LOE on SICE Part 2. Its time was
  measured on another machine (AMD Ryzen AI 9 HX 370 laptop, one process): 3.80 s against 3.57 s for `msrcr-auto`
  on eval15/22, which needs both branches; the table scales that to the M4 Pro. When the noise puts the
  weight at 0 or 1, only one branch runs and it costs the same as `msrcr-auto`.
- `msrcr-auto`, the default before that, skips RTV when the input's noise, measured after exposure
  normalisation, is below 0.0154, and otherwise runs `msrcr-n` (time: 2.1 s with RTV, 0.3 s without). The threshold and the
  choice of default were made on 80 tune images, the 40 LOL tune images and 40 clean LOL-v2 synthetic
  training pairs, by a rule fixed beforehand.
  The idea came from test results, so on these test sets it is a post-hoc check.
- On real low-light captures (LOL, LOL-v2 real) the default keeps RTV for almost every image; only
  `msrcr-n` has a higher SSIM there (by 0.002 to 0.005). On clean inputs it skips RTV for 79 to 91%
  of the images and lowers LPIPS by 0.013 to 0.021 against `msrcr-n`, but it is still not the best: on
  SICE Part 2 Zero-DCE and LIME are better by SSIM and LPIPS and plain `msrcr` has a better LPIPS; on
  synthetic LOL-v2 and SICE Part 1, `msrcr` does better on both and `zero-dce` on LPIPS (Zero-DCE was
  trained on SICE Part 1). It looks washed out and its lightness-order error is high.
- Inputs larger than 600 px on the long side are area-downscaled first, because every setting was
  chosen at LOL's size and RTV's window is in pixels. `--max-side 0` keeps the full size (slow: RTV
  solves a sparse system per channel).
- Install in editable mode (`-e`) as above: the Zero-DCE weights (`data/weights/`) and the LPIPS cache
  (`data/torch_cache/`) are looked up in the repository.
- Run through the package, `msrcr-n` reproduces the scores of the study exactly on all 421 test
  images of LOL, LOL-v2 and SICE Part 1, and every other method on a sample of each set
  (`results/final/agreement.csv`). SICE Part 2 was run through the package to begin with,
  and `msrcr-auto` on all 1,188 test images; each of its outputs equals the stored output of `msrcr-n`
  or `msrcr` (`results/switch/per_image.csv`). `msrcr-blend` run through the package gives the
  evaluated scores on all 1,188 test images (`tests/test_finishing.py` checks three of them).

## Reproducing the study

```text
uv venv --python 3.11 .venv            # or python -m venv .venv
uv pip install --python .venv/bin/python -r requirements.txt     # pinned versions
uv pip install --python .venv/bin/python -e .
```

### Data

The datasets and weights are not in git. Put them under `data/` as follows (the download scripts
that did this were removed from the repository; they are still in its history, commit `d34fa57`,
folder `tools/`):

| what | source | place it in |
|---|---|---|
| LOL (347 MB) | `https://huggingface.co/datasets/geekyrakshit/LoL-Dataset/resolve/main/lol_dataset.zip` (SHA-256 `419fddc4...a89de9a`) | unzip to `data/lol_dataset/` (`our485/`, `eval15/`) |
| LOL-v2 test sets | the LOL-v2 archive linked from the Retinexformer repository (Google Drive id `1Ou9EljYZW8o5dbDCf9R34FS8Pd8kEp2U`): `LOLv2/Real_captured/Test/` and `LOLv2/Synthetic/Test/` | `data/lolv2/real/` and `data/lolv2/synthetic/` (each with `low/` and `normal/`) |
| LOL-v2 clean tune pairs | the first 40 of the sorted `LOLv2/Synthetic/Train/Low` names permuted with `numpy.random.default_rng(2026)` | `data/lolv2/synthetic_train/` |
| SICE Part 1 test scenes (244 MB) | Hugging Face dataset `okhater/SICE`, folder `test/samples/` | `data/sice/` (`sample_<n>/low<k>.jpg`, `label.jpg`) |
| SICE Part 2 (4.9 GB RAR) | Google Drive id `16VoHNPAZ5Js19zspjFOsKiGRrfkDgHoN` (SHA-256 `107bc7a8...e729`); keep the first floor((n - 1) / 2) shots of each sequence of n, and `Label/` | `data/sice2/<sequence>/<k>.JPG`, `data/sice2/Label/` |
| Zero-DCE weights (320 kB) | `https://raw.githubusercontent.com/Li-Chongyi/Zero-DCE/master/Zero-DCE_code/snapshots/Epoch99.pth` (SHA-256 `a4395acb...74c3612`) | `data/weights/zero_dce_epoch99.pth` |

The first LPIPS call downloads AlexNet weights (233 MB) into `data/torch_cache/`.

All commands run from the repository root, in this order. Each writes tables and figures to
`results/<experiment>/`, and a log (`log*.txt`, not kept in git); times are for a 12-core M4 Pro.

```text
.venv/bin/python -m unittest discover -s tests -v                           # 105 tests
.venv/bin/python src/run_experiments.py --experiment reproduce_paper10       # ~6 min
.venv/bin/python src/run_experiments.py --experiment baseline                # ~33 min
.venv/bin/python src/run_experiments.py --experiment grid                    # ~50 min, lambda x sigma
.venv/bin/python src/run_experiments.py --experiment tune_variants           # ~13 min
.venv/bin/python src/run_experiments.py --experiment evaluate                # ~50 min, frozen + eval15 re-run
.venv/bin/python src/run_experiments.py --experiment rerun_holdout           # ~57 min
.venv/bin/python src/run_experiments.py --experiment explore_reverse_A       # post-hoc, ~9 min (5 workers)
.venv/bin/python src/run_experiments.py --experiment stats
.venv/bin/python src/run_experiments.py --experiment figures                 # ~2 min
# added after the proposal's study
.venv/bin/python src/run_experiments.py --experiment tune_exposure           # ~13 min, variant E grid
.venv/bin/python src/run_experiments.py --experiment rtv_exposure            # ~6 min, RTV alone under gains
.venv/bin/python src/run_experiments.py --experiment evaluate_exposure       # ~48 min, E0/E/EC0 on the test sets
.venv/bin/python src/run_experiments.py --experiment cross_dataset           # ~96 min, LOL-v2
.venv/bin/python src/run_experiments.py --experiment other_methods           # ~12 min with 2 workers; HE, MSRCR, LIME, Zero-DCE
# added after the LOL-v2 results: noise-aware RTV, SICE
.venv/bin/python src/run_experiments.py --experiment tune_noise              # ~2 min, variant N
.venv/bin/python src/run_experiments.py --experiment evaluate_noise          # ~110 min, N and NC0 on LOL and LOL-v2
.venv/bin/python src/run_experiments.py --experiment sice                    # ~36 min, every method on 115 SICE shots
.venv/bin/python src/run_experiments.py --experiment stage_ablation          # metrics after each stage (test sets)
.venv/bin/python src/run_experiments.py --experiment stage_ablation_tune     # the same on the tune set
.venv/bin/python src/run_experiments.py --experiment exposure_sweep          # inputs x 0.5 ... 2
.venv/bin/python src/run_experiments.py --experiment fusion_analysis         # fixed fusion ratio t against ABC
.venv/bin/python src/run_experiments.py --experiment fusion_noise_rule       # ~13 min, t from the noise level
.venv/bin/python src/run_experiments.py --experiment final                   # ~8 min, the command's default on every test set
# added in the fourth amendment: SICE Part 2 (the noise-estimate change is already in the code)
.venv/bin/python src/run_experiments.py --experiment noise_fix_compare       # N before (kept in results/noise_fix) and after
.venv/bin/python src/run_experiments.py --experiment sice2                   # ~36 min, the methods without ABC
.venv/bin/python src/run_experiments.py --experiment sice2_abc               # ~4.5 h, the four outputs that run ABC
# added in the fifth amendment: skip RTV on clean inputs
.venv/bin/python src/run_experiments.py --experiment tune_switch             # ~1 min, the threshold on the mixed tune set
.venv/bin/python src/run_experiments.py --experiment switch                  # ~5 min, msrcr-auto on every test set
.venv/bin/python src/run_experiments.py --experiment runtime                 # ~5 min, run on an idle machine
.venv/bin/python src/run_experiments.py --experiment switch_runtime          # <1 min, idle machine
.venv/bin/python src/run_experiments.py --experiment stats_extension
# added in 2026-11: the new default, msrcr-blend, into results/results_improve/
.venv/bin/python src/run_experiments.py --experiment improve_tune_finish     # ~11 min, MSRCR's last step
.venv/bin/python src/run_experiments.py --experiment improve_tune_ramp       # ~5 min, the smooth switch
.venv/bin/python src/run_experiments.py --experiment improve_test            # ~16 min, five test sets
# added in 2026-11: NLM and BM3D in place of RTV inside msrcr-blend, into results/results_denoise/
.venv/bin/python src/run_experiments.py --experiment denoise_tune            # ~10 min, strength k on the tune set
.venv/bin/python src/run_experiments.py --experiment denoise_test            # ~70 min, five test sets (BM3D is slow)
# tables and figures for a write-up (written to report/, which is created)
.venv/bin/python src/run_experiments.py --experiment report_figures          # ~3 min
.venv/bin/python src/run_experiments.py --experiment report_tables
```

The figure-supported repeat of the study runs the same stages with
`LOWLIGHT_PIPELINE=paper LOWLIGHT_RESULTS=results/results_paper`. The denoiser experiment needs the
extra package `bm3d`.

`--workers N` sets the number of processes (default: cores - 2). The stage ablation, exposure sweep
and fusion analysis reuse the rows of an earlier run and compute only what is missing.

## Layout

```text
src/lowlight/            the methods: filters, rtv, variants (A to E, N), noise, retinex, guided,
                         enhance_ops (HE, bilateral filter, bilateral gamma), abc, fusion, pipeline,
                         lime, zero_dce, data
src/lowlight/metrics/    paper (SD/IE/AG), fullref (PSNR/SSIM), niqe, loe, perceptual (LPIPS)
src/lowlight/            the command: api (enhance), cli (lowlight), presets (selected settings)
src/experiments/         reproduce (paper's ten images), study (baseline, grid, tune_variants,
                         evaluate, runtime), stats_tables, figures
src/experiments/         (added) exposure (variant E, LOL-v2, sweeps), noise (variant N), sice,
                         other_methods, ablation, fusion_analysis, final, switch, stats_extension,
                         report_figures, report_tables, improve (msrcr-blend), denoise (NLM, BM3D)
src/run_experiments.py   entry point
pyproject.toml           package metadata and the lowlight script
tests/                   unittest checks against analytic cases, brute force and library references
dip_report.pdf           the project report
DIP_presentaiton.pdf     the presentation
results/                 tables (.csv, .json) and figures; the stages' logs (.txt) stay out of git;
                         results/results_paper/ (figure-supported repeat), results/results_improve/
                         (msrcr-blend), results/results_denoise/ (NLM, BM3D)
data/                    datasets, weights and caches (not in git; see Data)
```

## Results

Full write-up with tables and figures: `dip_report.pdf`; every number is in a .csv or .json file
under `results/`. The main results:

- The reproduction recovers the paper's metric conventions and test images exactly and its
  SSR/MSR/MSRCR columns in 85 of 90 entries (the rest are table typos and one unexplained entry);
  end-to-end SD/IE/AG are within 5, 1 and 12% of the paper on its own ten images.
- RTV's lambda is not scale invariant, so the paper's lambda = 0.01 over-smooths dark LOL images.
  A fixed lambda = 0.001 improves LPIPS on 96-100% of 115 held-out images (-0.03 to -0.05) and,
  with ABC re-run, SSIM by +0.016 to +0.021. Removing RTV entirely is worse (SSIM -0.033 to -0.036
  against the tuned setting).
- Of the adaptive variants, only equal-weight multi-scale RTV (C0) adds a consistent but small
  gain over the tuned fixed lambda (LPIPS better on 89-100% of images, SSIM +0.002 with ABC re-run)
  at three times the RTV cost. Illumination- and texture-adaptive lambda maps (A, B), the
  confidence-weighted fusion (C) and their combination (D) do not beat the tuned fixed lambda.

Added after the proposal's study:

- RTV obeys `rtv(c I, c^2 lam, c eps, c eps_s) = c rtv(I, lam, eps, eps_s)` (tested), which explains
  the over-smoothing. Exposure-normalised RTV (E) runs RTV on the input scaled to mean
  max(R,G,B) = 0.5 and scales back. With RTV's default (0.01, 3) and no tuning (E0) it gets almost
  all of the tuning gain over the paper's setting; tuned (E, E + C0) it lowers LPIPS by another
  0.020 to 0.025 against the tuned fixed lambda on 91-100% of LOL test images (ABC re-run).
- Exposure sweep: with a fixed lambda, LPIPS degrades about twice as fast as with E when the input is
  darkened.
- LOL-v2 (no re-tuning): on the real test images the LOL findings repeat (E, E + C0: LPIPS -0.020 and
  -0.021 against the tuned fixed lambda). On the synthetic images, darkened copies of clean photos,
  any RTV smoothing hurts and E is worse than the tuned lambda: exposure is a proxy for noise only in
  real captures.
- ABC: the output only depends on t = w1 / (w1 + w2). On real low-light images (LOL, LOL-v2 real) one t
  chosen on the tune set (mostly compensation layer) gives SSIM 0.07 to 0.13 higher than ABC and
  removes 90% of the run time, at the cost of PSNR and LOE; on LOL-v2 synthetic the best t is the
  opposite and ABC is better than that fixed t.
- On real low-light images the pipeline's best image is its first stage, MSRCR of the RTV output
  (SSIM 0.764, LPIPS 0.320 on the LOL test images with E), better than the tuned full pipeline (about
  0.51, 0.46) and on SSIM than HE, MSRCR, LIME and Zero-DCE (on LPIPS it ties Zero-DCE on eval15 and LOL-v2
  real); it looks washed out and has a high LOE, and on the synthetic LOL-v2 images RTV smoothing
  hurts.

Added after the LOL-v2 results:

- Variant N scales E's lambda by (noise / typical noise)^2, the noise measured robustly (Immerkaer
  kernel, median absolute deviation) on the exposure-normalised input. On LOL it matches E (LPIPS
  -0.022 to -0.024 against the tuned fixed lambda); on synthetic LOL-v2, where E lost, it wins (LPIPS
  0.334 against 0.352, better on 77 of 100 images; no RTV 0.318).
- SICE Part 1 (115 real under-exposed shots of 47 scenes, nothing tuned): N is the best version of
  the pipeline (LPIPS -0.039 against the tuned fixed lambda, better on 106 of 115 shots), and its first
  stage beats the full pipeline again, but these downscaled JPEG shots are clean and plain MSRCR
  (SSIM) and Zero-DCE (LPIPS) do better still. From the brightest to the darkest shot of a scene,
  Zero-DCE loses about three times as much SSIM as the RTV methods. Zero-DCE was trained on SICE Part
  1, so its scores there are not held out.
- A fusion ratio set from the same noise estimate keeps the fixed ratio's SSIM gain over ABC on real
  low-light images (+0.09 to +0.13) and comes within 0.015 SSIM of ABC on the clean sets, without the
  search.

Added in the fourth amendment:

- The noise estimate failed on mostly black images (two SICE Part 1 shots read zero noise, so N did
  not smooth them). Fully black or white 3 x 3 windows are now left out. That repairs those shots
  (one: SSIM 0.382 to 0.495) and moves almost nothing on LOL, but costs partly black clean images a
  little (LOL-v2 synthetic: LPIPS +0.004 on the 32 moved images); everything that uses N was re-run.
- SICE Part 2, the 767 shots of 229 sequences on which Zero-DCE's authors tested it, held out for
  every method: Zero-DCE is the best method we ran (SSIM 0.640, LPIPS 0.189) and better than the
  default on 529 of 767 shots by SSIM and on 755 by LPIPS; LIME is second. With ABC, N is still the
  best of the four RTV settings (LPIPS -0.021 against the tuned fixed lambda, -0.031 against E), but
  every pipeline is far behind Zero-DCE. The first stage keeps its SSIM lead over the full pipeline
  there (0.605 against 0.578) but not its LPIPS lead (0.339 against 0.337).

Added in the fifth amendment:

- Plain MSRCR had a lower LPIPS than `msrcr-n` on every clean test set, so we tested a switch that skips RTV when the
  noise estimate is below a threshold, chosen on the LOL tune images plus 40 clean LOL-v2 synthetic
  training pairs (0.0154, half the typical LOL noise). It skips RTV for 6 of 115 LOL and 4 of 91 LOL-v2
  real images (SSIM -0.002 and -0.005, not significant) and for 79 to 91% of the clean images, where
  it lowers LPIPS by 0.013 to 0.021. That is 39 to 68% of the gap to plain MSRCR: some clean images
  measure as noisy as LOL captures and would still be better unsmoothed. The switch is now the
  command's default.

Added in 2026-11 (`results/results_improve/`, `results/results_denoise/`):

- `msrcr-blend`, the current default (above), lowers LPIPS against `msrcr-auto` on all five test sets.
- Replacing RTV inside `msrcr-blend` with a classical denoiser whose strength is set from the noise
  estimate: BM3D lowers LPIPS on all five test sets (by 0.067 on LOL and 0.086 on LOL-v2 real) and
  raises SSIM on four; NLM gains less but is about 12 times faster than RTV. Both come from libraries
  (`scikit-image`, `bm3d`). The test sets had been seen before, and the default still uses RTV.
