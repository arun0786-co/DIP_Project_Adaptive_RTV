"""The default method of the lowlight command (added last).

Candidates: the two methods built on variant N, the full pipeline with the
noise-aware fusion ratio (pipeline-n) and its first stage alone, MSRCR of N's
structure image (msrcr-n). Rule, fixed before this step: the higher mean SSIM
on the 40 tune images. Their tune scores come from the experiments that chose
their settings (fusion_analysis curves at the noise-aware t; stage_ablation_tune).

The selected method is then run through lowlight.api on every test set
(eval15, holdout, LOL-v2 real and synthetic, the SICE shots), and each image's
SSIM is compared with the experiment's row for it: the code paths are shared,
so the outputs should agree exactly. Every other method of the command is
checked the same way on a sample of each test set (five images; two for the
methods that run ABC), against the experiment that scored it."""

import json

import numpy as np

from experiments.common import RESULTS, Tee, format_table, out_dir, parallel_map, read_csv, write_csv
from experiments.fusion_analysis import _sets
from experiments.study import _tag
from lowlight import api, presets
from lowlight.data import load_pair, write_rgb
from lowlight.metrics.suite import METRICS, all_metrics
from lowlight.variants import normalised_noise_std

CANDIDATES = ("pipeline-n", "msrcr-n")


def _tune_scores():
    rule = json.loads((RESULTS / "fusion_analysis" / "noise_rule.json").read_text())
    stage = [r for r in read_csv(RESULTS / "stage_ablation" / "tune_per_image.csv")
             if r["method"] == "N" and r["stage"] == "MSRCR"]
    return {"pipeline-n": {"SSIM": rule["rules"]["N"]["tune_SSIM"], "n": 40},
            "msrcr-n": {"SSIM": float(np.mean([r["SSIM"] for r in stage])), "n": len(stage)}}


def _reference_rows():
    """(image, method) -> SSIM from the experiments, for the agreement check."""
    ssim = {}
    for r in read_csv(RESULTS / "stage_ablation" / "per_image.csv"):
        if r["method"] == "N" and r["stage"] == "MSRCR":
            ssim[(r["image"], "msrcr-n")] = r["SSIM"]
    for r in read_csv(RESULTS / "fusion_analysis" / "per_image.csv"):
        if r["method"] == "N" and r["rule"] == "noise":
            ssim[(r["image"], "pipeline-n")] = r["SSIM"]
    for r in read_csv(RESULTS / "sice" / "per_image.csv"):
        if r["method"] == "N" and r["output"] == "MSRCR stage":
            ssim[(r["image"], "msrcr-n")] = r["SSIM"]
    return ssim


# per test set, the experiment rows each command method is checked against: (file, filter) pairs
AGREEMENT = {
    "sun2022": [("evaluate/rerun_eval15.csv", {"method": "default", "seed": 0}),
                ("evaluate/rerun_holdout.csv", {"method": "default"}),
                ("cross_dataset/rerun_per_image.csv", {"method": "default"}),
                ("sice/per_image.csv", {"method": "default", "output": "pipeline"})],
    "sun2022-tuned": [("evaluate/rerun_eval15.csv", {"method": "tuned", "seed": 0}),
                      ("evaluate/rerun_holdout.csv", {"method": "tuned"}),
                      ("cross_dataset/rerun_per_image.csv", {"method": "tuned"}),
                      ("sice/per_image.csv", {"method": "tuned", "output": "pipeline"})],
    "pipeline-n": [("fusion_analysis/per_image.csv", {"method": "N", "rule": "noise"})],
    **{name: [("other_methods/per_image.csv", {"method": ref}), ("sice/per_image.csv", {"method": ref,
                                                                                        "output": "reference"})]
       for name, ref in (("he", "HE"), ("msrcr", "MSRCR"), ("lime", "LIME"), ("zero-dce", "Zero-DCE"))},
}
ABC_METHODS = ("sun2022", "sun2022-tuned", "sun2022-figures")


def _agreement_job(item):
    image_id, method, expected = item
    low, high = load_pair(image_id)
    return {"image": image_id, "method": method, "expected_SSIM": expected,
            "SSIM": float(all_metrics(api.enhance(low, method), low, high)["SSIM"])}


def _agreement_items(sets):
    """(image, method, expected SSIM): a fixed sample of every test set for every method but the default."""
    items = []
    for method, sources in AGREEMENT.items():
        expected = {}
        for path, match in sources:
            for r in read_csv(RESULTS / path):
                if all(r.get(k) == v for k, v in match.items()):
                    expected[r["image"]] = r["SSIM"]
        per_set = 2 if method in ABC_METHODS else 5
        for images in sets.values():
            items += [(i, method, expected[i]) for i in [i for i in images if i in expected][:per_set]]
    return items


def _job(item):
    image_id, split, method = item
    low, high = load_pair(image_id)
    out = api.enhance(low, method)
    write_rgb(RESULTS / "final" / "images" / method / f"{_tag(image_id)}.png", out)
    return {"image": image_id, "split": split, "method": method, "noise": normalised_noise_std(low / 255.0),
            **all_metrics(out, low, high)}


def run(workers):
    d = out_dir("final")
    with Tee(d / "log.txt"):
        tune = _tune_scores()
        best = max(CANDIDATES, key=lambda m: tune[m]["SSIM"])
        for m in CANDIDATES:
            print(f"  {m:10s} tune SSIM {tune[m]['SSIM']:.4f} (n = {tune[m]['n']})")
        print(f"selected: {best} (max mean SSIM on tune); lowlight.presets.DEFAULT_METHOD = "
              f"{presets.DEFAULT_METHOD!r}")
        (d / "selected.json").write_text(json.dumps({"method": best, "criterion": "max mean SSIM on tune",
                                                     "tune": tune}, indent=2) + "\n")
        sets = {k: v for k, v in _sets().items() if k != "tune"}
        jobs = [(i, k, best) for k, v in sets.items() for i in v]
        rows = parallel_map(_job, jobs, workers, best)
        write_csv(d / "per_image.csv", rows)
        reference = _reference_rows()
        diffs = [abs(r["SSIM"] - reference[(r["image"], best)]) for r in rows if (r["image"], best) in reference]
        print(f"agreement with the experiment rows: {len(diffs)} of {len(rows)} images have one; "
              f"max |SSIM difference| {max(diffs, default=float('nan')):.2e}")
        table = [[k, len(v)] + [float(np.mean([r[m] for r in rows if r["split"] == k])) for m in METRICS]
                 for k, v in sets.items()]
        print(format_table(["set", "n"] + list(METRICS), table))
        checks = parallel_map(_agreement_job, _agreement_items(sets), workers, "other methods")
        write_csv(d / "agreement.csv", checks)
        print("\nthe other methods of the command against the experiments' rows (SSIM)")
        print(format_table(["method", "images", "max |difference|"],
                           [[m, sum(c["method"] == m for c in checks),
                             f"{max(abs(c['SSIM'] - c['expected_SSIM']) for c in checks if c['method'] == m):.2e}"]
                            for m in AGREEMENT]))
