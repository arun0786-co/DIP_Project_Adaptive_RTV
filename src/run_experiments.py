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

from experiments import figures, reproduce, stats_tables, study  # noqa: E402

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
