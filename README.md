# Adaptive RTV for low-light enhancement (DIP project)

Reproduction of Sun et al. (2022), "Low-Illumination Image Enhancement Algorithm Based on
Improved Multi-Scale Retinex and ABC Algorithm Optimization", and the study in our proposal
(`dip_modified_proposal.pdf`): the pipeline's RTV step uses one global (lambda, sigma), and we
replace it with illumination-adaptive, texture-adaptive, multi-scale and combined variants,
evaluated on LOL against the paper's setting and a grid-tuned fixed setting.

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
```

The first LPIPS call downloads AlexNet weights (233 MB) into `data/torch_cache/`.

## Running

All commands run from the repository root, in this order. Each writes tables, logs and figures
to `results/<experiment>/`; times are for a 12-core M4 Pro.

```text
.venv/bin/python -m unittest discover -s tests -v                           # 47 tests, ~3 s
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
```

`--workers N` sets the number of processes (default: cores - 2).

## Layout

```text
src/lowlight/            the methods: filters, rtv, variants, retinex, guided, enhance_ops
                         (HE, bilateral filter, bilateral gamma), abc, fusion, pipeline, data
src/lowlight/metrics/    paper (SD/IE/AG), fullref (PSNR/SSIM), niqe, loe, perceptual (LPIPS)
src/experiments/         reproduce (paper's ten images), study (baseline, grid, tune_variants,
                         evaluate, runtime), stats_tables, figures
src/run_experiments.py   entry point
tests/                   unittest checks against analytic cases, brute force and library references
notes/                   reading notes on the papers
docs/                    reproduction decisions, variant design and protocol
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
