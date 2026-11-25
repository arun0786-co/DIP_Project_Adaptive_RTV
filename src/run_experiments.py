"""Entry point for every experiment.

    python src/run_experiments.py --list
    python src/run_experiments.py --experiment reproduce_paper10 --workers 10
"""

import argparse
import os
import sys
from pathlib import Path

# one BLAS thread per process; experiments parallelise over images
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiments import (ablation, denoise, exposure, figures, final, fusion_analysis, improve, noise, other_methods,  # noqa: E402
                         paper_pipeline, report_figures, report_tables, reproduce, sice, sice2, stats_extension, stats_tables, study,
                         switch)

# in running order
EXPERIMENTS = {
    reproduce.NAME: reproduce.run,
    "baseline": study.run_baseline,
    "grid": study.run_grid,
    "tune_variants": study.run_tune_variants,
    "evaluate": study.run_evaluate,
    "rerun_holdout": study.run_rerun_holdout,
    "explore_reverse_A": study.run_explore_reverse_a,
    "runtime": study.run_runtime,
    "stats": stats_tables.run,
    "figures": figures.run,
    "study_all": study.run_all_stages,
    # added after the proposal's study: exposure normalisation and LOL-v2
    "tune_exposure": exposure.run_tune_exposure,
    "evaluate_exposure": exposure.run_evaluate_exposure,
    "rtv_exposure": exposure.run_rtv_exposure,
    "rtv_facts": exposure.run_rtv_facts,
    "exposure_sweep": exposure.run_exposure_sweep,
    "cross_dataset": exposure.run_cross_dataset,
    "other_methods": other_methods.run,
    "fusion_analysis": fusion_analysis.run,
    "stage_ablation": ablation.run,
    "stage_ablation_tune": ablation.run_tune,
    "stats_extension": stats_extension.run,
    "report_figures": report_figures.run,
    "report_tables": report_tables.run,
    # added after E failed on clean synthetic images: noise-aware RTV
    "tune_noise": noise.run_tune_noise,
    "evaluate_noise": noise.run_evaluate_noise,
    "sice": sice.run,
    "fusion_noise_rule": fusion_analysis.run_noise_rule,
    # the default method of the lowlight command, checked through lowlight.api on every test set
    "final": final.run,
    # fourth amendment: clipped windows in the noise estimate (snapshot before the re-run, compare after)
    "noise_fix_snapshot": noise.run_noise_fix_snapshot,
    "noise_fix_invalidate": noise.run_noise_fix_invalidate,
    "sice_update_n": sice.run_update_n,
    "noise_fix_compare": noise.run_noise_fix_compare,
    # fourth amendment: SICE Part 2, the held-out multi-exposure test (Zero-DCE's own test shots)
    "sice2": sice2.run,
    "sice2_abc": sice2.run_abc,
    # fifth amendment: skip RTV on clean inputs, chosen on a tune set with clean images
    "tune_switch": switch.run_tune,
    "switch": switch.run,
    "switch_runtime": switch.run_runtime,
    # after the audit of the reproduction: the setting the paper's own figures support
    "reproduce_figures": paper_pipeline.run_figures,
    "paper_pipeline": paper_pipeline.run,
    "paper_grid_extension": paper_pipeline.run_grid_extension,
    "reproduce_panels": paper_pipeline.run_panels,
    "reproduce_sharpness": paper_pipeline.run_sharpness,
    "paper_sice2_baselines": paper_pipeline.run_sice2_baselines,
    "paper_extension_summary": paper_pipeline.run_extension_summary,
    "paper_grid_edge": paper_pipeline.run_grid_edge,
    "paper_first_stage": paper_pipeline.run_first_stage,
    "paper_first_stage_summary": paper_pipeline.run_first_stage_summary,
    "paper_sice2_fusion": paper_pipeline.run_sice2_fusion,
    # improvements to the command's default (docs/improvements_protocol.md); results in results_improve/
    "improve_tune_finish": improve.run_tune_finish,
    "improve_tune_ramp": improve.run_tune_ramp,
    "improve_test": improve.run_test,
    # a real denoiser in place of RTV (docs/denoiser_protocol.md); results in results_denoise/
    "denoise_tune": denoise.run_tune,
    "denoise_test": denoise.run_test,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", choices=sorted(EXPERIMENTS))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list or not args.experiment:
        print("\n".join(sorted(EXPERIMENTS)))
        return
    EXPERIMENTS[args.experiment](args.workers)


if __name__ == "__main__":
    main()
