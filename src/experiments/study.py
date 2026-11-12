"""The experiments of the proposal.

baseline           the reproduced pipeline (RTV lambda 0.01, sigma 3) on the tune,
                   eval15 and holdout images; ABC with seed 0 gives each image's
                   fusion weights, kept as the "frozen" weights
grid               lambda x sigma sweep of fixed RTV (plus "no RTV") on the tune
                   images with frozen weights (sensitivity analysis); picks the
                   tuned fixed baseline by mean SSIM
tune_variants      each variant on the tune images with frozen weights, built on
                   the tuned or the paper's (lambda, sigma), with its own parameter
evaluate           every method on eval15 and holdout with (i) frozen weights,
                   then (ii) ABC re-run per method with 5 seeds on eval15
rerun_holdout      (ii) on holdout, seed 0
runtime            single-process timings of the RTV step per method
explore_reverse_A  post-hoc: variant A with kappa < 0 (not in the planned comparison)

The main feature layer does not depend on RTV, so `baseline` caches it and
every later stage reads it. Run the stages in this order."""

import json
import os
import time

import numpy as np

from experiments.common import RESULTS, Tee, format_table, out_dir, parallel_map, read_csv, write_csv
from lowlight.color import to_uint8
from lowlight.data import load_pair, read_rgb, splits, write_rgb
from lowlight.fusion import fuse
from lowlight.metrics.suite import HIGHER_IS_BETTER, METRICS, all_metrics
from lowlight.pipeline import PAPER, SunConfig, compensation_layer, main_layer, optimise_weights
from lowlight.retinex import msrcr
from lowlight.variants import label, multiscale_pair, structure

# LOWLIGHT_PIPELINE=paper runs every stage on the figure-supported setting instead of the study's baseline
CFG = PAPER if os.environ.get("LOWLIGHT_PIPELINE") == "paper" else SunConfig()
CACHE = RESULTS / "cache"
PRIMARY = "SSIM"
DEFAULT = {"kind": "fixed", "lam": 0.01, "sigma": 3.0}
# 0.0003 and 0.001 were added after the first sweep put the SSIM optimum at its smallest
# lambda (0.003); "no RTV" (lambda = 0) is evaluated once as a reference
GRID_LAMBDAS = (0.0003, 0.001, 0.003, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05)
GRID_SIGMAS = (0.5, 1.0, 2.0, 3.0, 4.0, 6.0)
KAPPAS = (0.5, 1.0, 2.0)
SPREADS = (1.5, 2.0, 3.0)
EVAL_SEEDS = {"eval15": (0, 1, 2, 3, 4), "holdout": (0,)}
EVAL_METHODS = ("default", "tuned", "none", "A", "B", "C", "C0", "D")


def _tag(image_id):
    return image_id.replace("/", "_")


def _main(image_id):
    return read_rgb(CACHE / "main" / f"{_tag(image_id)}.png")


def _frozen_weights():
    return {r["image"]: (r["w1"], r["w2"]) for r in read_csv(RESULTS / "baseline" / "per_image.csv")}


def _structures(low, spec):
    """{name: structure} for one job; a C spec also yields its C0 ablation."""
    if spec["kind"] == "C" and spec.get("with_equal"):
        conf, equal = multiscale_pair(low, spec["lam"], spec["sigma"], spec["spread"])
        return {"C": conf, "C0": equal}
    return {spec.get("name", spec["kind"]): structure(low, spec)}


# ---------------------------------------------------------------- baseline

def _baseline_job(item):
    image_id, split = item
    low, high = load_pair(image_id)
    main = main_layer(low, CFG)
    write_rgb(CACHE / "main" / f"{_tag(image_id)}.png", main)
    t0 = time.perf_counter()
    s = structure(low, DEFAULT)
    rtv_seconds = time.perf_counter() - t0
    comp = compensation_layer(low, s, CFG)
    write_rgb(CACHE / "comp" / "default" / f"{_tag(image_id)}.png", comp)
    t0 = time.perf_counter()
    w, fit, info = optimise_weights(main, comp, CFG, seed=0)
    abc_seconds = time.perf_counter() - t0
    out = fuse(main, comp, w, CFG.correction)
    if split == "eval15":
        write_rgb(RESULTS / "baseline" / "images" / f"{_tag(image_id)}.png", out)
    row = {"image": image_id, "split": split, "w1": float(w[0]), "w2": float(w[1]), "fitness": fit,
           "rtv_seconds": rtv_seconds, "abc_seconds": abc_seconds}
    row.update(all_metrics(out, low, high))
    inp = {"image": image_id, "split": split}
    inp.update(all_metrics(low, low, high))
    return row, inp


def run_baseline(workers):
    d = out_dir("baseline")
    with Tee(d / "log.txt"):
        s = splits()
        items = [(i, name) for name in ("tune", "eval15", "holdout") for i in s[name]]
        print(f"baseline: {len(items)} images, {workers} workers")
        res = parallel_map(_baseline_job, items, workers, "baseline")
        write_csv(d / "per_image.csv", [r for r, _ in res])
        write_csv(d / "input_metrics.csv", [i for _, i in res])
        for name in ("tune", "eval15", "holdout"):
            rows = [r for r, _ in res if r["split"] == name]
            inputs = [i for _, i in res if i["split"] == name]
            table = [[m, float(np.mean([i[m] for i in inputs])), float(np.mean([r[m] for r in rows]))]
                     for m in METRICS]
            print(f"\n{name} ({len(rows)} images): mean metrics of the input and the reproduced pipeline")
            print(format_table(["metric", "input", "pipeline"], table))
        w = np.array([[r["w1"], r["w2"]] for r, _ in res])
        print(f"\nABC weights: w1 mean {w[:, 0].mean():.3f}, w2 mean {w[:, 1].mean():.3f}; "
              f"seconds per ABC run {np.mean([r['abc_seconds'] for r, _ in res]):.1f}")


# ---------------------------------------------------------------- grid

def _eval_job(item):
    """structure(s) -> compensation layer -> output with given weights -> metrics."""
    image_id, spec, weights, keep = item
    low, high = load_pair(image_id)
    main = _main(image_id)
    t0 = time.perf_counter()
    structs = _structures(low, spec)
    rtv_seconds = time.perf_counter() - t0
    rows = []
    for name, s in structs.items():
        comp = compensation_layer(low, s, CFG)
        if keep:
            write_rgb(CACHE / "comp" / keep[name] / f"{_tag(image_id)}.png", comp)
            write_rgb(CACHE / "structure" / keep[name] / f"{_tag(image_id)}.png", to_uint8(255.0 * s))
        out = fuse(main, comp, weights, CFG.correction)
        if keep and image_id.startswith("eval15"):
            write_rgb(RESULTS / "evaluate" / "images_frozen" / keep[name] / f"{_tag(image_id)}.png", out)
        row = {"image": image_id, "method": name, "spec": json.dumps(spec), "rtv_seconds": rtv_seconds}
        row.update(all_metrics(out, low, high))
        rows.append(row)
    return rows


def run_grid(workers):
    d = out_dir("grid")
    with Tee(d / "log.txt"):
        frozen = _frozen_weights()
        tune = splits()["tune"]
        # keep rows from an earlier, smaller sweep; compute only what is missing
        rows = read_csv(d / "per_image.csv") if (d / "per_image.csv").exists() else []
        done = {(r["image"], r["lam"], r["sigma"]) for r in rows}
        configs = [(lam, sig) for lam in GRID_LAMBDAS for sig in GRID_SIGMAS] + [(0.0, 0.0)]
        items = []
        for lam, sig in configs:
            spec = ({"kind": "none", "lam": 0.0, "sigma": 0.0, "name": "none"} if lam == 0 else
                    {"kind": "fixed", "lam": lam, "sigma": sig, "name": f"fixed_{lam:g}_{sig:g}"})
            items += [(i, spec, frozen[i], None) for i in tune if (i, lam, sig) not in done]
        print(f"grid: {len(GRID_LAMBDAS)} lambdas x {len(GRID_SIGMAS)} sigmas + no RTV, x {len(tune)} images; "
              f"{len(items)} jobs to run, {len(rows)} rows reused, {workers} workers")
        new = [r for res in parallel_map(_eval_job, items, workers, "grid") for r in res]
        for r in new:
            spec = json.loads(r["spec"])
            r["lam"], r["sigma"] = spec["lam"], spec["sigma"]
        rows += new
        write_csv(d / "per_image.csv", rows)
        summary = []
        for lam, sig in configs:
            sel = [r for r in rows if r["lam"] == lam and r["sigma"] == sig]
            summary.append({"lam": lam, "sigma": sig, **{m: float(np.mean([r[m] for r in sel])) for m in METRICS},
                            "rtv_seconds": float(np.mean([r["rtv_seconds"] for r in sel]))})
        write_csv(d / "summary.csv", summary)
        best = max((r for r in summary if r["lam"] > 0), key=lambda r: r[PRIMARY])
        off = next(r for r in summary if r["lam"] == 0)
        print(f"no RTV (compensation layer from the input): " + ", ".join(f"{m} {off[m]:.4f}" for m in METRICS))
        choice = {"kind": "fixed", "lam": best["lam"], "sigma": best["sigma"]}
        (d / "selected.json").write_text(json.dumps({"tuned": choice, "criterion": f"max mean {PRIMARY} on tune"},
                                                    indent=2) + "\n")
        print(format_table(["lambda", "sigma"] + list(METRICS),
                           [[r["lam"], r["sigma"]] + [r[m] for m in METRICS] for r in summary]))
        print(f"\ntuned fixed baseline (max mean {PRIMARY}): lambda {best['lam']}, sigma {best['sigma']}")


# ---------------------------------------------------------------- variants

def _operating_points(tuned):
    """(lambda, sigma) each variant may build on: the tuned fixed setting and the paper's."""
    points = [(tuned["lam"], tuned["sigma"]), (DEFAULT["lam"], DEFAULT["sigma"])]
    return list(dict.fromkeys(points))


def _op_tag(lam, sigma):
    return f"@{lam:g},{sigma:g}"


def run_tune_variants(workers):
    d = out_dir("tune_variants")
    with Tee(d / "log.txt"):
        frozen = _frozen_weights()
        tune = splits()["tune"]
        tuned = json.loads((RESULTS / "grid" / "selected.json").read_text())["tuned"]
        points = _operating_points(tuned)
        print(f"tune_variants on {len(tune)} images at (lambda, sigma) in {points}, {workers} workers")

        def mean_primary(rows):
            return float(np.mean([r[PRIMARY] for r in rows]))

        specs = []
        for lam, sig in points:
            op = _op_tag(lam, sig)
            for k in KAPPAS:
                specs.append({"kind": "A", "kappa": k, "lam": lam, "sigma": sig, "name": f"A_{k:g}{op}"})
                specs.append({"kind": "B", "kappa": k, "lam": lam, "sigma": sig, "name": f"B_{k:g}{op}"})
            for s in SPREADS:
                specs.append({"kind": "C", "spread": s, "with_equal": True, "lam": lam, "sigma": sig})
        items = [(i, s, frozen[i], None) for s in specs for i in tune]
        rows = [r for res in parallel_map(_eval_job, items, workers, "A/B/C") for r in res]
        for r in rows:
            spec = json.loads(r["spec"])
            if r["method"] in ("C", "C0"):
                r["method"] = f"{r['method']}_{spec['spread']:g}{_op_tag(spec['lam'], spec['sigma'])}"
        by_method = {}
        for r in rows:
            by_method.setdefault(r["method"], []).append(r)

        # D at each operating point: the better of A and B there, inside each multi-scale run
        d_specs = []
        for lam, sig in points:
            op = _op_tag(lam, sig)
            cands = [m for m in by_method if m[0] in "AB" and m.endswith(op)]
            best = max(cands, key=lambda m: mean_primary(by_method[m]))
            kappa = float(best.split("_")[1].split("@")[0])
            d_specs += [{"kind": "D", "base": best[0], "kappa": kappa, "spread": s, "lam": lam, "sigma": sig,
                         "name": f"D_{s:g}{op}"} for s in SPREADS]
        items = [(i, s, frozen[i], None) for s in d_specs for i in tune]
        rows += [r for res in parallel_map(_eval_job, items, workers, "D") for r in res]
        write_csv(d / "per_image.csv", rows)

        by_method = {}
        for r in rows:
            by_method.setdefault(r["method"], []).append(r)
        summary = [{"method": m, **{k: float(np.mean([r[k] for r in v])) for k in METRICS},
                    "rtv_seconds": float(np.mean([r["rtv_seconds"] for r in v]))} for m, v in by_method.items()]
        write_csv(d / "summary.csv", summary)
        print(format_table(["method"] + list(METRICS) + ["rtv s"],
                           [[r["method"]] + [r[m] for m in METRICS] + [r["rtv_seconds"]] for r in summary]))

        def pick(prefix):
            name = max((m for m in by_method if m.startswith(prefix)), key=lambda m: mean_primary(by_method[m]))
            spec = json.loads(by_method[name][0]["spec"])
            spec.pop("with_equal", None)
            spec.pop("name", None)
            return spec

        chosen = {"default": DEFAULT, "tuned": tuned, "none": {"kind": "none", "lam": 0.0, "sigma": 0.0}}
        for prefix in ("A_", "B_", "C_", "D_"):
            chosen[prefix[0]] = pick(prefix)
        c = chosen["C"]
        chosen["C0"] = {"kind": "C", "weights": "equal", "spread": c["spread"], "lam": c["lam"], "sigma": c["sigma"]}
        (d / "selected.json").write_text(json.dumps(chosen, indent=2) + "\n")
        print("\nselected methods (max mean SSIM on tune):")
        for k, v in chosen.items():
            print(f"  {k:8s} {label(v)}")


# ---------------------------------------------------------------- evaluate

def _rerun_job(item):
    image_id, method, seed = item
    low, high = load_pair(image_id)
    main = _main(image_id)
    comp = read_rgb(CACHE / "comp" / method / f"{_tag(image_id)}.png")
    t0 = time.perf_counter()
    w, fit, _ = optimise_weights(main, comp, CFG, seed=seed)
    abc_seconds = time.perf_counter() - t0
    out = fuse(main, comp, w, CFG.correction)
    if seed == 0 and image_id.startswith("eval15"):
        write_rgb(RESULTS / "evaluate" / "images" / method / f"{_tag(image_id)}.png", out)
    row = {"image": image_id, "method": method, "seed": seed, "w1": float(w[0]), "w2": float(w[1]),
           "fitness": fit, "abc_seconds": abc_seconds}
    row.update(all_metrics(out, low, high))
    return row


def run_evaluate(workers):
    d = out_dir("evaluate")
    with Tee(d / "log.txt"):
        chosen = json.loads((RESULTS / "tune_variants" / "selected.json").read_text())
        frozen = _frozen_weights()
        s = splits()
        images = s["eval15"] + s["holdout"]
        print(f"evaluate: {len(images)} images, methods {list(chosen)}, {workers} workers")
        for k, v in chosen.items():
            print(f"  {k:8s} {label(v)}")

        # (i) frozen weights; every method's compensation layer is cached for (ii)
        jobs = []
        for name in ("default", "tuned", "none", "A", "B", "D"):
            spec = dict(chosen[name], name=name)
            jobs += [(i, spec, frozen[i], {name: name}) for i in images]
        c_spec = dict(chosen["C"], with_equal=True)
        jobs += [(i, c_spec, frozen[i], {"C": "C", "C0": "C0"}) for i in images]
        rows = [r for res in parallel_map(_eval_job, jobs, workers, "frozen") for r in res]
        for r in rows:
            r["split"] = r["image"].split("/")[0].replace("our485", "holdout")
        write_csv(d / "frozen_per_image.csv", rows)
        _rerun_split("eval15", workers)
        print("done; run the stats experiment for tables")


def _rerun_split(split, workers):
    """(ii) ABC re-run per method and seed on one split."""
    s = splits()
    jobs = [(i, m, seed) for m in EVAL_METHODS for i in s[split] for seed in EVAL_SEEDS[split]]
    rerun = parallel_map(_rerun_job, jobs, workers, f"rerun {split}")
    for r in rerun:
        r["split"] = split
    write_csv(out_dir("evaluate") / f"rerun_{split}.csv", rerun)


def run_rerun_holdout(workers):
    """the re-run setting on the holdout set (seed 0), after `evaluate`."""
    with Tee(out_dir("evaluate") / "log_rerun_holdout.txt"):
        print(f"rerun holdout: {len(EVAL_METHODS)} methods x {len(splits()['holdout'])} images, seed 0")
        _rerun_split("holdout", workers)


def read_rerun():
    """ABC re-run rows of every split evaluated so far."""
    rows = []
    for split in ("eval15", "holdout"):
        path = RESULTS / "evaluate" / f"rerun_{split}.csv"
        if path.exists():
            rows += read_csv(path)
    return rows


def run_runtime(workers):
    """single-process timings (the parallel stages share the machine)."""
    d = out_dir("runtime")
    with Tee(d / "log.txt"):
        chosen = json.loads((RESULTS / "tune_variants" / "selected.json").read_text())
        names = ["default", "tuned", "A", "B", "C", "C0", "D"]
        exposure = RESULTS / "tune_exposure" / "selected.json"
        if exposure.exists():  # variant E, added after the proposal's study
            chosen.update(json.loads(exposure.read_text()))
            names += ["E0", "E", "EC0"]
        noise = RESULTS / "tune_noise" / "selected.json"
        if noise.exists():  # variant N, added after the LOL-v2 results
            chosen.update({k: v for k, v in json.loads(noise.read_text()).items() if k in ("N", "NC0")})
            names += ["N", "NC0"]
        images = splits()["eval15"][:5]
        print(f"runtime: {len(images)} eval15 images, one process, one BLAS thread")
        rows = []
        for name in names:
            if chosen[name]["kind"] == "none":
                continue
            times = []
            for i in images:
                low, _ = load_pair(i)
                t0 = time.perf_counter()
                structure(low, chosen[name])
                times.append(time.perf_counter() - t0)
            rows.append({"method": name, "label": label(chosen[name]), "rtv_seconds_mean": float(np.mean(times)),
                         "rtv_seconds_sd": float(np.std(times, ddof=1)), "n": len(images)})
        low, high = load_pair(images[0])
        stages = {}
        t0 = time.perf_counter()
        main = main_layer(low, CFG)
        stages["main layer (HE + WGIF)"] = time.perf_counter() - t0
        s = structure(low, DEFAULT)
        t0 = time.perf_counter()
        msrcr(to_uint8(255.0 * s))
        stages["MSRCR of the RTV output"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        comp = compensation_layer(low, s, CFG)
        stages["compensation layer after RTV"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        w, _, info = optimise_weights(main, comp, CFG, seed=0)
        stages[f"ABC ({info['n_evals']} fitness evaluations)"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        all_metrics(fuse(main, comp, w, CFG.correction), low, high)
        stages["all metrics"] = time.perf_counter() - t0
        from lowlight import api  # every method of the lowlight command, end to end
        for name in api.METHODS:
            t0 = time.perf_counter()
            api.enhance(low, name)
            stages[f"lowlight enhance --method {name}"] = time.perf_counter() - t0
        write_csv(d / "runtime.csv", rows)
        write_csv(d / "stages.csv", [{"stage": k, "seconds": v} for k, v in stages.items()])
        print(format_table(["method", "RTV step", "mean s", "sd s"],
                           [[r["method"], r["label"], r["rtv_seconds_mean"], r["rtv_seconds_sd"]] for r in rows],
                           floatfmt="{:.2f}"))
        print(format_table(["other stage (one image)", "seconds"], [[k, v] for k, v in stages.items()],
                           floatfmt="{:.2f}"))


def run_explore_reverse_a(workers):
    """post-hoc, not part of the planned comparison: variant A with kappa < 0
    (less smoothing in dark regions). Motivated by the finding that RTV
    already smooths dark images hardest. Tuned on the tune set like A, then
    tested once on eval15 + holdout with frozen weights."""
    from experiments.stats_tables import paired

    d = out_dir("explore_reverse_A")
    with Tee(d / "log.txt"):
        frozen = _frozen_weights()
        s = splits()
        tuned = json.loads((RESULTS / "grid" / "selected.json").read_text())["tuned"]
        chosen = json.loads((RESULTS / "tune_variants" / "selected.json").read_text())
        specs = [{"kind": "A", "kappa": k, "lam": lam, "sigma": sig, "name": f"A_{k:g}{_op_tag(lam, sig)}"}
                 for lam, sig in _operating_points(tuned) for k in (-0.5, -1.0, -2.0)]
        items = [(i, sp, frozen[i], None) for sp in specs for i in s["tune"]]
        rows = [r for res in parallel_map(_eval_job, items, workers, "tune") for r in res]
        by = {}
        for r in rows:
            by.setdefault(r["method"], []).append(r)
        summary = [{"method": m, **{k: float(np.mean([r[k] for r in v])) for k in METRICS}} for m, v in by.items()]
        write_csv(d / "tune_summary.csv", summary)
        print(format_table(["method"] + list(METRICS), [[r["method"]] + [r[m] for m in METRICS] for r in summary]))
        best = max(summary, key=lambda r: r[PRIMARY])["method"]
        spec = json.loads(by[best][0]["spec"])
        spec.pop("name", None)
        print(f"selected on tune: {label(spec)}")

        images = s["eval15"] + s["holdout"]
        items = [(i, dict(spec, name="A_reverse"), frozen[i], None) for i in images]
        test = [r for res in parallel_map(_eval_job, items, workers, "test") for r in res]
        write_csv(d / "test_frozen.csv", test)
        ref = {}
        for r in read_csv(RESULTS / "evaluate" / "frozen_per_image.csv"):
            ref.setdefault(r["method"], {})[r["image"]] = r
        lines = [f"A_reverse = {label(spec)}; eval15 + holdout (n = {len(images)}), frozen weights"]
        table = []
        for other in ("tuned", "A"):
            for metric in ("PSNR", "SSIM", "LPIPS", "NIQE", "LOE"):
                a = [next(r for r in test if r["image"] == i)[metric] for i in images]
                b = [ref[other][i][metric] for i in images]
                c = paired(a, b, HIGHER_IS_BETTER[metric])
                table.append([f"A_reverse - {other}", metric, f"{c['mean_diff']:+.4f} [{c['ci_low']:+.4f}, "
                              f"{c['ci_high']:+.4f}]", f"{c['p']:.3g}", f"{c['wins']}/{c['ties']}/{c['losses']}"])
        lines.append(format_table(["comparison", "metric", "mean diff [95% CI]", "p (raw)", "W/T/L"], table))
        text = "\n".join(lines)
        (d / "summary.txt").write_text(text + "\n")
        print(text)


def run_all_stages(workers):
    for stage in (run_baseline, run_grid, run_tune_variants, run_evaluate, run_rerun_holdout):
        stage(workers)
