"""Experiments for the noise-aware RTV variant N (lowlight.variants), added
after variant E failed on the clean synthetic LOL-v2 images.

tune_noise      s_ref = median noise of the exposure-normalised tune inputs;
                N with gamma in {1, 2} at E's (lambda_0, sigma_0) on the tune
                images (frozen weights), gamma chosen by mean SSIM; NC0 is N
                inside the equal-weight multi-scale fusion (rho of EC0)
evaluate_noise  N and NC0 on eval15 + holdout (frozen and re-run, as in the
                main study) and on LOL-v2 (ABC run per method, and the paper
                pipeline's LOL-v2 weights frozen), nothing re-tuned"""

import json

import numpy as np

from experiments.common import RESULTS, Tee, format_table, out_dir, parallel_map, read_csv, write_csv
from experiments.exposure import _summary
from experiments.study import EVAL_SEEDS, PRIMARY, _eval_job, _frozen_weights, _rerun_job
from lowlight.data import load_pair, lolv2_sets, splits
from lowlight.metrics.suite import METRICS
from lowlight.variants import label, normalised_noise_std

GAMMAS = (1.0, 2.0)
NOISE_METHODS = ("N", "NC0")


def normalised_noise(image_id):
    """noise standard deviation of the exposure-normalised low-light input."""
    return normalised_noise_std(load_pair(image_id)[0] / 255.0)


def _noise_job(image_id):
    return image_id, normalised_noise(image_id)


def run_tune_noise(workers):
    d = out_dir("tune_noise")
    with Tee(d / "log.txt"):
        tune = splits()["tune"]
        e = json.loads((RESULTS / "tune_exposure" / "selected.json").read_text())
        noise = dict(parallel_map(_noise_job, tune, workers, "noise"))
        s_ref = float(np.median(list(noise.values())))
        print(f"tune_noise: s_ref = median normalised noise over {len(tune)} tune images = {s_ref:.5f}")
        frozen = _frozen_weights()
        base = {"kind": "N", "lam": e["E"]["lam"], "sigma": e["E"]["sigma"], "sigma_ref": s_ref}
        specs = [dict(base, gamma=g, name=f"N_{g:g}") for g in GAMMAS]
        rows = [r for res in parallel_map(_eval_job, [(i, s, frozen[i], None) for s in specs for i in tune],
                                          workers, "N") for r in res]
        best = max(_summary(rows), key=lambda r: r[PRIMARY])
        gamma = float(best["method"].split("_")[1])
        n_spec = dict(base, gamma=gamma)
        nc0 = dict(n_spec, spread=e["EC0"]["spread"], name="NC0")
        rows += [r for res in parallel_map(_eval_job, [(i, nc0, frozen[i], None) for i in tune], workers, "NC0")
                 for r in res]
        write_csv(d / "per_image.csv", rows)
        summary = _summary(rows)
        write_csv(d / "summary.csv", summary)
        nc0.pop("name")
        chosen = {"N": n_spec, "NC0": nc0, "sigma_ref": s_ref}
        (d / "selected.json").write_text(json.dumps(chosen, indent=2) + "\n")
        write_csv(d / "tune_noise.csv", [{"image": i, "noise": v} for i, v in noise.items()])
        print(format_table(["method"] + list(METRICS), [[r["method"]] + [r[m] for m in METRICS] for r in summary]))
        print("\nselected (max mean SSIM on tune):")
        for k in NOISE_METHODS:
            print(f"  {k:4s} {label(chosen[k])}")


def run_evaluate_noise(workers):
    chosen = json.loads((RESULTS / "tune_noise" / "selected.json").read_text())
    s = splits()
    lol = s["eval15"] + s["holdout"]
    v2 = lolv2_sets()
    v2_images = v2["v2real"] + v2["v2syn"]
    with Tee(out_dir("evaluate_noise") / "log.txt"):
        print(f"evaluate_noise: {list(NOISE_METHODS)} on eval15 + holdout ({len(lol)}) and LOL-v2 "
              f"({len(v2_images)}), {workers} workers")
        for m in NOISE_METHODS:
            print(f"  {m:4s} {label(chosen[m])}")
        # LOL-v1: frozen weights of the paper's pipeline, then ABC re-run with the study's seeds
        frozen = _frozen_weights()
        jobs = [(i, dict(chosen[m], name=m), frozen[i], {m: m}) for m in NOISE_METHODS for i in lol]
        rows = [r for res in parallel_map(_eval_job, jobs, workers, "LOL frozen") for r in res]
        for r in rows:
            r["split"] = r["image"].split("/")[0].replace("our485", "holdout")
        write_csv(out_dir("evaluate_noise") / "frozen_per_image.csv", rows)
        for split in ("eval15", "holdout"):
            jobs = [(i, m, seed) for m in NOISE_METHODS for i in s[split] for seed in EVAL_SEEDS[split]]
            rerun = parallel_map(_rerun_job, jobs, workers, f"LOL rerun {split}")
            for r in rerun:
                r["split"] = split
            write_csv(out_dir("evaluate_noise") / f"rerun_{split}.csv", rerun)
        # LOL-v2: the paper pipeline's ABC weights (seed 0) frozen, then ABC per method
        base = {r["image"]: (r["w1"], r["w2"])
                for r in read_csv(RESULTS / "cross_dataset" / "rerun_per_image.csv") if r["method"] == "default"}
        jobs = [(i, dict(chosen[m], name=m), base[i], {m: m}) for m in NOISE_METHODS for i in v2_images]
        rows = [r for res in parallel_map(_eval_job, jobs, workers, "LOL-v2 frozen") for r in res]
        rerun = parallel_map(_rerun_job, [(i, m, 0) for m in NOISE_METHODS for i in v2_images], workers,
                             "LOL-v2 rerun")
        for r in rows + rerun:
            r["split"] = r["image"].split("/")[0]
        d = out_dir("cross_dataset_noise")
        write_csv(d / "frozen_per_image.csv", rows)
        write_csv(d / "rerun_per_image.csv", rerun)
        for name, data in (("LOL-v2 frozen", rows), ("LOL-v2 rerun", rerun)):
            for split in v2:
                summary = _summary([r for r in data if r["split"] == split])
                print(f"\n{name}, {split}")
                print(format_table(["method"] + list(METRICS) + ["n"],
                                   [[r["method"]] + [r[m] for m in METRICS] + [r["n"]] for r in summary]))
