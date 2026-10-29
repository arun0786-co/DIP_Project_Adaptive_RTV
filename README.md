# Adaptive RTV for low-light enhancement (DIP project)

Reproduction of Sun et al. (2022), "Low-Illumination Image Enhancement Algorithm Based on
Improved Multi-Scale Retinex and ABC Algorithm Optimization", and the study in our proposal
(`dip_modified_proposal.pdf`): the pipeline's RTV step uses one global (lambda, sigma), and we
replace it with illumination-adaptive, texture-adaptive, multi-scale and combined variants,
evaluated on LOL against the paper's setting and a grid-tuned fixed setting.

After the proposal's study we added an exposure-normalised RTV (variant E, from a scaling law of
RTV), a cross-dataset test on LOL-v2, an input-exposure sweep, reference methods (HE, MSRCR, LIME,
Zero-DCE), a stage-by-stage ablation and a test of whether the ABC search is needed. The full
write-up is `report/report.pdf`; `report/walkthrough.pdf` explains every step in plain language.

Every algorithm is implemented here with NumPy: RTV, histogram equalization, the bilateral
filter, the guided and weighted guided filters, SSR/MSR/MSRCR, the bilateral gamma correction,
ABC, PSNR, SSIM, NIQE (port of the official release, with its pristine model), LOE and the
paper's SD/IE/AG. Libraries are used for the sparse LU solve of RTV's linear system
(`scipy.sparse`), statistics tests (`scipy.stats`), image I/O (Pillow), plots (matplotlib), checks
in the tests (`scipy.ndimage`, `skimage`), and LPIPS, a learned metric that needs the authors'
`lpips` package and weights.

## Setup

```text
uv venv --python 3.11 .venv            # or python -m venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
sh tools/download_lol.sh               # LOL (347 MB) into data/lol_dataset, sha256 checked
.venv/bin/python tools/download_lolv2_test.py   # LOL-v2 test folders only (117 MB) into data/lolv2
sh tools/download_zero_dce.sh          # Zero-DCE weights (320 kB) into data/weights, sha256 checked
```

The first LPIPS call downloads AlexNet weights (233 MB) into `data/torch_cache/`.

## Running

All commands run from the repository root, in this order. Each writes tables, logs and figures
to `results/<experiment>/`; times are for a 12-core M4 Pro.

```text
.venv/bin/python -m unittest discover -s tests -v                           # 57 tests, ~3 s
.venv/bin/python src/run_experiments.py --experiment reproduce_paper10       # ~6 min
.venv/bin/python src/run_experiments.py --experiment baseline                # ~33 min
.venv/bin/python src/run_experiments.py --experiment grid                    # ~50 min, lambda x sigma
.venv/bin/python src/run_experiments.py --experiment tune_variants           # ~13 min
.venv/bin/python src/run_experiments.py --experiment evaluate                # ~50 min, frozen + eval15 re-run
.venv/bin/python src/run_experiments.py --experiment runtime                 # ~3 min, single process
.venv/bin/python src/run_experiments.py --experiment rerun_holdout           # ~57 min
.venv/bin/python src/run_experiments.py --experiment explore_reverse_A       # post-hoc, ~9 min (5 workers)
.venv/bin/python src/run_experiments.py --experiment stats
.venv/bin/python src/run_experiments.py --experiment figures                 # ~2 min
# added after the proposal's study
.venv/bin/python src/run_experiments.py --experiment tune_exposure           # ~13 min, variant E grid
.venv/bin/python src/run_experiments.py --experiment rtv_exposure            # ~6 min, RTV alone under gains (+ facts.txt)
.venv/bin/python src/run_experiments.py --experiment evaluate_exposure       # ~48 min, E0/E/EC0 on the test sets
.venv/bin/python src/run_experiments.py --experiment exposure_sweep          # ~38 min, inputs x 0.5 ... 2
.venv/bin/python src/run_experiments.py --experiment cross_dataset           # ~96 min, LOL-v2
.venv/bin/python src/run_experiments.py --experiment other_methods           # ~12 min with 2 workers; HE, MSRCR, LIME, Zero-DCE
.venv/bin/python src/run_experiments.py --experiment stage_ablation          # ~40 min with 2 workers; metrics after each stage
.venv/bin/python src/run_experiments.py --experiment stage_ablation_tune     # ~8 min with 2 workers; same on the tune set
.venv/bin/python src/run_experiments.py --experiment fusion_analysis         # ran as 51 min on 2 workers (LOL-v1) + 6 min (LOL-v2); fixed t vs ABC
.venv/bin/python src/run_experiments.py --experiment runtime                 # ~3 min, run on an idle machine
.venv/bin/python src/run_experiments.py --experiment stats_extension
.venv/bin/python src/run_experiments.py --experiment report_figures          # ~3 min
.venv/bin/python src/run_experiments.py --experiment report_tables
cd report && tectonic report.tex && tectonic walkthrough.tex               # the two PDFs
```

`--workers N` sets the number of processes (default: cores - 2).

## Layout

```text
src/lowlight/            the methods: filters, rtv, variants, retinex, guided, enhance_ops
                         (HE, bilateral filter, bilateral gamma), abc, fusion, pipeline, data
src/lowlight/metrics/    paper (SD/IE/AG), fullref (PSNR/SSIM), niqe, loe, perceptual (LPIPS)
src/experiments/         reproduce (paper's ten images), study (baseline, grid, tune_variants,
                         evaluate, runtime), stats_tables, figures
src/experiments/         (added) exposure (variant E, LOL-v2, sweeps), other_methods, ablation,
                         fusion_analysis, stats_extension, report_figures, report_tables
src/run_experiments.py   entry point
tests/                   unittest checks against analytic cases, brute force and library references
notes/                   reading notes on the papers
docs/                    reproduction decisions, variant design and protocol
report/                  LaTeX sources and PDFs of the report and the walkthrough
papers/                  downloaded PDFs (not in git)
results/                 tables (.csv/.txt), logs and figures
tools/                   dataset download
```

## Results

Full write-up with tables and figures: `docs/results.md`. In short:

- The reproduction recovers the paper's metric conventions and test images exactly and its
  SSR/MSR/MSRCR columns in 85 of 90 entries (the rest are table typos and one unexplained entry);
  end-to-end SD/IE/AG are within 5, 1 and 12% of the paper on its own ten images
  (`docs/reproduction_decisions.md`).
- RTV's lambda is not scale invariant, so the paper's lambda = 0.01 over-smooths dark LOL images.
  A fixed lambda = 0.001 improves LPIPS on 96-100% of 115 held-out images (-0.03 to -0.05) and,
  with ABC re-run, SSIM by +0.016 to +0.021. Removing RTV entirely is much worse.
- Of the adaptive variants, only equal-weight multi-scale RTV (C0) adds a consistent but small
  gain over the tuned fixed lambda (LPIPS better on 89-100% of images, SSIM +0.002 with ABC re-run)
  at three times the RTV cost. Illumination- and texture-adaptive lambda maps (A, B), the
  confidence-weighted fusion (C) and their combination (D) do not beat the tuned fixed lambda.

Added after the proposal's study (`docs/results.md` sections 11 to 16, `report/report.pdf`):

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
  (SSIM 0.764, LPIPS 0.320 on the LOL test images with E), better than the full pipeline (about 0.51,
  0.46) and on SSIM than HE, MSRCR, LIME and Zero-DCE (on LPIPS it ties Zero-DCE on eval15 and LOL-v2
  real); it looks washed out and has a high LOE, and on the synthetic LOL-v2 images RTV smoothing
  hurts.
