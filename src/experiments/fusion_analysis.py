"""Is the ABC search needed? (added after the proposal's study)

With the "normalize" correction the output is (w1 M + w2 C) / (w1 + w2), so it
depends on the weights only through t = w1 / (w1 + w2): output = t M + (1 - t) C.
ABC's optimum always lies on the edge of the weight box (w1 = 1 or w2 = 1), and
each t corresponds to one point of that edge: (1, (1 - t) / t) for t >= 0.5,
(t / (1 - t), 1) below. For each method's layers we sweep t over 0, 0.05, ..., 1,
recording SSIM, PSNR and the paper's fitness at the edge point, and compare
three ways of choosing t:

ABC     the study's re-run setting (seed 0), about 24 s per image
fixed   one t per method: the best mean SSIM on the tune images
oracle  the best SSIM per image (an upper bound; it needs the reference)"""

import json

import numpy as np

from experiments.common import RESULTS, Tee, format_table, out_dir, parallel_map, read_csv, write_csv
from experiments.exposure import selected_methods
from experiments.other_methods import test_sets
from experiments.study import CACHE, CFG, _main, _tag
from lowlight.data import load_pair, read_rgb, splits
from lowlight.fusion import FusionObjective, fuse, noise_aware_ratio, ratio_weights
from lowlight.metrics.fullref import psnr, ssim
from lowlight.metrics.suite import METRICS, all_metrics
from lowlight.pipeline import compensation_layer
from lowlight.variants import structure

T_GRID = tuple(round(0.05 * k, 2) for k in range(21))
METHODS = ("default", "tuned", "C0", "E", "EC0", "N", "NC0")


edge_weights = ratio_weights  # the point of the weight box's edge with w1 / (w1 + w2) = t


def blend(main, comp, t):
    """the pipeline's output for t."""
    return fuse(main, comp, edge_weights(t), CFG.correction)


def _layers(image_id, method, spec):
    low, high = load_pair(image_id)
    path = CACHE / "comp" / method / f"{_tag(image_id)}.png"
    comp = read_rgb(path) if path.exists() else compensation_layer(low, structure(low, spec), CFG)
    return low, high, _main(image_id), comp


def _curve_job(item):
    image_id, method, spec = item
    _, high, main, comp = _layers(image_id, method, spec)
    objective = FusionObjective(main, comp, CFG.fitness_ag)
    rows = []
    for t in T_GRID:
        out = blend(main, comp, t)
        rows.append({"image": image_id, "method": method, "t": t, "SSIM": ssim(high, out), "PSNR": psnr(high, out),
                     "fitness": objective(edge_weights(t))})
    return rows


def _metrics_job(item):
    image_id, method, spec, t, rule = item
    low, high, main, comp = _layers(image_id, method, spec)
    row = {"image": image_id, "method": method, "rule": rule, "t": t}
    row.update(all_metrics(blend(main, comp, t), low, high))
    return row


def _abc_rows():
    """re-run rows (seed 0) of every method and test set, with t."""
    rows = []
    for path in (RESULTS / "evaluate" / "rerun_eval15.csv", RESULTS / "evaluate" / "rerun_holdout.csv",
                 RESULTS / "evaluate_exposure" / "rerun_eval15.csv",
                 RESULTS / "evaluate_exposure" / "rerun_holdout.csv",
                 RESULTS / "evaluate_noise" / "rerun_eval15.csv", RESULTS / "evaluate_noise" / "rerun_holdout.csv",
                 RESULTS / "cross_dataset" / "rerun_per_image.csv",
                 RESULTS / "cross_dataset_noise" / "rerun_per_image.csv"):
        if path.exists():
            rows += [r for r in read_csv(path) if r["seed"] == 0 and r["method"] in METHODS]
    for r in rows:
        r["rule"] = "ABC"
        r["t"] = r["w1"] / (r["w1"] + r["w2"])
    return rows


def _sets():
    """tune and test sets whose layers are ready: LOL-v2 once cross_dataset has run, SICE once sice has."""
    sets = {"tune": splits()["tune"], **test_sets()}
    if not (RESULTS / "cross_dataset" / "rerun_per_image.csv").exists():
        sets = {k: v for k, v in sets.items() if not k.startswith("v2")}
    if (RESULTS / "sice" / "shots.json").exists():
        sets["sice"] = json.loads((RESULTS / "sice" / "shots.json").read_text())
    return sets


def run(workers):
    """all sets whose layers are ready; rows computed by an earlier run are reused, so the LOL-v1
    part can run while cross_dataset is still busy."""
    d = out_dir("fusion_analysis")
    with Tee(d / "log.txt"):
        chosen = selected_methods()
        sets = _sets()
        images = [i for v in sets.values() for i in v]
        split_of = {i: k for k, v in sets.items() for i in v}
        print(f"fusion_analysis: t in {T_GRID[0]}..{T_GRID[-1]} (step 0.05), methods {list(METHODS)}, "
              + ", ".join(f"{k} ({len(v)})" for k, v in sets.items()))
        old = read_csv(d / "curves.csv") if (d / "curves.csv").exists() else []
        curves = [r for r in old if r["image"] in split_of]
        done = {(r["image"], r["method"]) for r in curves}
        items = [(i, m, chosen[m]) for m in METHODS for i in images if (i, m) not in done]
        print(f"  t sweeps to run: {len(items)} (reused {len(done)})")
        curves += [r for res in parallel_map(_curve_job, items, workers, "t sweep") for r in res]
        for r in curves:
            r["split"] = split_of[r["image"]]
        write_csv(d / "curves.csv", curves)

        fixed = {}
        for m in METHODS:
            tune = [r for r in curves if r["method"] == m and r["split"] == "tune"]
            fixed[m] = max(T_GRID, key=lambda t: np.mean([r["SSIM"] for r in tune if r["t"] == t]))
        (d / "selected.json").write_text(json.dumps({"fixed_t": fixed, "criterion": "max mean SSIM on tune"},
                                                    indent=2) + "\n")
        print("fixed t per method (tune): " + ", ".join(f"{m} {t:.2f}" for m, t in fixed.items()))

        old = read_csv(d / "per_image.csv") if (d / "per_image.csv").exists() else []
        kept = [r for r in old if r["rule"] in ("fixed", "oracle", "noise") and r["image"] in split_of
                and abs(r["t"] - (fixed[r["method"]] if r["rule"] == "fixed" else r["t"])) < 1e-9]
        done = {(r["image"], r["method"], r["rule"]) for r in kept}
        jobs = []
        for m in METHODS:
            for i in images:
                if split_of[i] == "tune":
                    continue
                c = [r for r in curves if r["method"] == m and r["image"] == i]
                oracle = max(c, key=lambda r: r["SSIM"])["t"]
                for t, rule in ((fixed[m], "fixed"), (oracle, "oracle")):
                    if (i, m, rule) not in done:
                        jobs.append((i, m, chosen[m], t, rule))
        print(f"  metric evaluations to run: {len(jobs)} (reused {len(kept)})")
        rows = kept + parallel_map(_metrics_job, jobs, workers, "metrics")
        rows += [r for r in _abc_rows() if r["image"] in split_of]
        rows += [r for r in _sice_abc_rows() if r["image"] in split_of]
        for r in rows:
            r["split"] = split_of[r["image"]]
        write_csv(d / "per_image.csv", [{k: r[k] for k in ("image", "split", "method", "rule", "t", *METRICS)}
                                        for r in rows])
        table = []
        for name in [k for k in sets if k != "tune"]:
            for m in METHODS:
                for rule in ("ABC", "fixed", "oracle", "noise"):
                    sel = [r for r in rows if r["split"] == name and r["method"] == m and r["rule"] == rule]
                    table.append([name, m, rule, len(sel)] +
                                 [float(np.mean([r[k] for r in sel])) for k in ("t", "PSNR", "SSIM", "LPIPS", "LOE")])
        print(format_table(["set", "method", "rule", "n", "mean t", "PSNR", "SSIM", "LPIPS", "LOE"], table))


def _sice_abc_rows():
    path = RESULTS / "sice" / "per_image.csv"
    rows = [dict(r) for r in read_csv(path) if r["output"] == "pipeline"] if path.exists() else []
    for r in rows:
        r["rule"] = "ABC"
        r["t"] = r["w1"] / (r["w1"] + r["w2"])
    return rows


# ---------------------------------------------------------------- noise-aware ratio

noise_rule_t = noise_aware_ratio  # t = clip(a + b ln(noise / s_ref), 0, 1) on the 0.05 grid of the curves


def run_noise_rule(workers):
    """fit a and b of the noise-aware ratio on the tune images (max mean SSIM over a grid, using the
    per-image SSIM(t) curves), then measure every metric at the predicted t on the test sets."""
    from experiments.noise import _noise_job
    d = out_dir("fusion_analysis")
    with Tee(d / "log_noise_rule.txt"):
        chosen = selected_methods()
        s_ref = json.loads((RESULTS / "tune_noise" / "selected.json").read_text())["sigma_ref"]
        sets = _sets()
        split_of = {i: k for k, v in sets.items() for i in v}
        images = [i for v in sets.values() for i in v]
        noise = dict(parallel_map(_noise_job, images, workers, "noise"))
        write_csv(d / "noise.csv", [{"image": i, "split": split_of[i], "noise": v} for i, v in noise.items()])
        ssim = {(r["image"], r["method"], r["t"]): r["SSIM"] for r in read_csv(d / "curves.csv")}
        grid_a = [round(0.05 * k, 2) for k in range(21)]
        grid_b = [round(-0.05 * k, 2) for k in range(13)]
        rules = {}
        for m in METHODS:
            def tune_ssim(ab):
                return np.mean([ssim[(i, m, noise_rule_t(noise[i], *ab, s_ref))] for i in sets["tune"]])
            a, b = max(((a, b) for a in grid_a for b in grid_b), key=tune_ssim)
            rules[m] = {"a": a, "b": b, "tune_SSIM": float(tune_ssim((a, b)))}
            print(f"  {m:8s} t = clip({a:.2f} {b:+.2f} ln(noise / {s_ref:.4f}), 0, 1); tune SSIM "
                  f"{rules[m]['tune_SSIM']:.4f}")
        (d / "noise_rule.json").write_text(json.dumps({"s_ref": s_ref, "rules": rules}, indent=2) + "\n")
        tests = [i for i in images if split_of[i] != "tune"]
        jobs = [(i, m, chosen[m], noise_rule_t(noise[i], rules[m]["a"], rules[m]["b"], s_ref), "noise")
                for m in METHODS for i in tests]
        new = parallel_map(_metrics_job, jobs, workers, "metrics at the noise-aware t")
        for r in new:
            r["split"] = split_of[r["image"]]
        keep = [r for r in read_csv(d / "per_image.csv") if r["rule"] != "noise"]
        write_csv(d / "per_image.csv", keep + [{k: r[k] for k in ("image", "split", "method", "rule", "t", *METRICS)}
                                               for r in new])
        table = []
        for name in [k for k in sets if k != "tune"]:
            for m in METHODS:
                for rule in ("ABC", "fixed", "noise", "oracle"):
                    sel = [r for r in keep + new if r["split"] == name and r["method"] == m and r["rule"] == rule]
                    if sel:
                        table.append([name, m, rule, len(sel)] + [float(np.mean([r[k] for r in sel]))
                                                                  for k in ("t", "PSNR", "SSIM", "LPIPS", "LOE")])
        print(format_table(["set", "method", "rule", "n", "mean t", "PSNR", "SSIM", "LPIPS", "LOE"], table))
