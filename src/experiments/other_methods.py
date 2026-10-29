"""Reference methods on every test set, with the same metrics as the study.

input     the low-light image itself
HE        histogram equalisation per RGB channel (the pipeline's own HE)
MSRCR     MSRCR with Gaussian surrounds (the paper's own baseline column)
LIME      Guo et al. (2017), without the optional BM3D step
Zero-DCE  Guo et al. (2020), the authors' weights (trained on SICE, not LOL)

None of them has parameters tuned here."""

import time

import numpy as np

from experiments.common import Tee, format_table, out_dir, parallel_map, write_csv
from experiments.study import _tag
from lowlight.data import load_pair, lolv2_sets, splits, write_rgb
from lowlight.enhance_ops import equalize_rgb
from lowlight.lime import lime
from lowlight.metrics.suite import METRICS, all_metrics
from lowlight.retinex import msrcr
from lowlight.zero_dce import zero_dce

METHODS = {"input": lambda low: low, "HE": equalize_rgb, "MSRCR": msrcr, "LIME": lime, "Zero-DCE": zero_dce}
TEST_SETS = ("eval15", "holdout", "v2real", "v2syn")


def test_sets():
    s = splits()
    return {"eval15": s["eval15"], "holdout": s["holdout"], **lolv2_sets()}


def _job(item):
    image_id, name = item
    low, high = load_pair(image_id)
    t0 = time.perf_counter()
    out = METHODS[name](low)
    seconds = time.perf_counter() - t0
    if name != "input" and not image_id.startswith("our485"):
        write_rgb(out_dir("other_methods") / "images" / name / f"{_tag(image_id)}.png", out)
    row = {"image": image_id, "split": image_id.split("/")[0].replace("our485", "holdout"), "method": name,
           "seconds": seconds}
    row.update(all_metrics(out, low, high))
    return row


def run(workers):
    d = out_dir("other_methods")
    with Tee(d / "log.txt"):
        sets = test_sets()
        items = [(i, m) for m in METHODS for name in TEST_SETS for i in sets[name]]
        print(f"other_methods: {list(METHODS)} on " + ", ".join(f"{k} ({len(v)})" for k, v in sets.items()))
        rows = parallel_map(_job, items, workers, "other methods")
        write_csv(d / "per_image.csv", rows)
        for name in TEST_SETS:
            table = []
            for m in METHODS:
                sel = [r for r in rows if r["split"] == name and r["method"] == m]
                table.append([m] + [float(np.mean([r[k] for r in sel])) for k in METRICS] +
                             [float(np.mean([r["seconds"] for r in sel]))])
            print(f"\n{name} (n = {len(sets[name])})")
            print(format_table(["method"] + list(METRICS) + ["seconds"], table))
