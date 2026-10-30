"""Experiments on RTV's dependence on exposure, added after the proposal's study.

RTV's edge weights scale like 1 / |gradient|^2, so a fixed lambda smooths a dark
image far more than a bright copy of it (lowlight/rtv.py, tests/test_rtv.py).
Variant E (lowlight/variants.py) normalises the input's exposure before RTV.

tune_exposure      E on the tune images with frozen weights over a lambda x sigma
                   grid (lambda and sigma now refer to a normally exposed image);
                   E0 is E with the official RTV defaults (0.01, 3), no tuning;
                   EC0 is E inside the equal-weight multi-scale fusion (C0)
evaluate_exposure  E0, E and EC0 on eval15 and holdout, frozen and re-run, as in
                   the main study (results are directly comparable with it)
rtv_exposure       RTV alone on the tune images scaled by gains 1/8 ... 8 (float,
                   no clipping): how much of the input's variation each method
                   keeps as the exposure changes
exposure_sweep     the whole pipeline on test inputs darkened or brightened by a
                   gain (uint8, rounded and clipped), frozen weights
cross_dataset      LOL-v2 real and synthetic test pairs, never tuned on: every
                   method with ABC run per image (seed 0), and with the default's
                   weights frozen"""

import json
import time

import numpy as np

from experiments.common import RESULTS, Tee, format_table, out_dir, parallel_map, read_csv, write_csv
from experiments.study import (CACHE, CFG, DEFAULT, EVAL_SEEDS, PRIMARY, _eval_job, _frozen_weights, _rerun_job,
                               _tag)
from lowlight.color import max_channel, to_uint8
from lowlight.data import load_pair, lolv2_sets, splits, write_rgb
from lowlight.fusion import fuse
from lowlight.metrics.suite import METRICS, all_metrics
from lowlight.pipeline import compensation_layer, main_layer, optimise_weights
from lowlight.rtv import rtv
from lowlight.variants import exposure_normalised, label, structure

E0 = {"kind": "E", "lam": 0.01, "sigma": 3.0}
# 0.0003 and 0.001 were added after the first sweep put the SSIM optimum at its smallest lambda (0.003)
E_LAMBDAS = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.05, 0.1, 0.2)
E_SIGMAS = (0.5, 1.0, 3.0)
EC0_SPREADS = (1.5, 2.0, 3.0)
RTV_GAINS = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
SWEEP_GAINS = (0.5, 0.71, 1.41, 2.0)
NEW_METHODS = ("E0", "E", "EC0")
CROSS_METHODS = ("default", "tuned", "none", "C0", "E0", "E", "EC0")


def _summary(rows, key="method"):
    by = {}
    for r in rows:
        by.setdefault(r[key], []).append(r)
    return [{key: k, **{m: float(np.mean([r[m] for r in v])) for m in METRICS}, "n": len(v)} for k, v in by.items()]


def selected_methods():
    """every method of the main study plus E0, E and EC0 (and N, NC0 once tuned), as specs."""
    chosen = json.loads((RESULTS / "tune_variants" / "selected.json").read_text())
    chosen.update(json.loads((RESULTS / "tune_exposure" / "selected.json").read_text()))
    noise = RESULTS / "tune_noise" / "selected.json"
    if noise.exists():
        n = json.loads(noise.read_text())
        chosen.update({k: n[k] for k in ("N", "NC0")})
    return chosen


# ---------------------------------------------------------------- tune

def _with_base(r):
    """EC0 rows carry the E setting they build on in their name."""
    if r["method"].startswith("EC0_") and "@" not in r["method"]:
        spec = json.loads(r["spec"])
        r["method"] += f"@{spec['lam']:g},{spec['sigma']:g}"
    return r


def run_tune_exposure(workers):
    d = out_dir("tune_exposure")
    with Tee(d / "log.txt"):
        frozen = _frozen_weights()
        tune = splits()["tune"]
        # keep rows from an earlier, smaller sweep; compute only what is missing
        rows = [_with_base(r) for r in read_csv(d / "per_image.csv")] if (d / "per_image.csv").exists() else []
        done = {(r["image"], r["method"]) for r in rows}
        specs = [{"kind": "E", "lam": lam, "sigma": sig, "name": f"E_{lam:g}_{sig:g}"}
                 for lam in E_LAMBDAS for sig in E_SIGMAS]
        items = [(i, s, frozen[i], None) for s in specs for i in tune if (i, s["name"]) not in done]
        print(f"tune_exposure: {len(specs)} E settings x {len(tune)} tune images; {len(items)} jobs to run, "
              f"{len(rows)} rows reused, {workers} workers")
        rows += [r for res in parallel_map(_eval_job, items, workers, "E grid") for r in res]
        grid = [r for r in rows if r["method"].startswith("E_")]
        best = max(_summary(grid), key=lambda r: r[PRIMARY])
        e_spec = json.loads(next(r for r in grid if r["method"] == best["method"])["spec"])
        e_spec.pop("name")

        base = f"@{e_spec['lam']:g},{e_spec['sigma']:g}"
        specs = [dict(e_spec, spread=s, name=f"EC0_{s:g}{base}") for s in EC0_SPREADS]
        items = [(i, s, frozen[i], None) for s in specs for i in tune if (i, s["name"]) not in done]
        rows += [r for res in parallel_map(_eval_job, items, workers, "EC0") for r in res]
        write_csv(d / "per_image.csv", rows)
        summary = _summary(rows)
        write_csv(d / "summary.csv", summary)
        best_ec0 = max((r for r in summary if r["method"].startswith("EC0_") and r["method"].endswith(base)),
                       key=lambda r: r[PRIMARY])
        ec0_spec = json.loads(next(r for r in rows if r["method"] == best_ec0["method"])["spec"])
        ec0_spec.pop("name")
        chosen = {"E0": E0, "E": e_spec, "EC0": ec0_spec}
        (d / "selected.json").write_text(json.dumps(chosen, indent=2) + "\n")
        print(format_table(["method"] + list(METRICS), [[r["method"]] + [r[m] for m in METRICS] for r in summary]))
        print("\nselected (max mean SSIM on tune):")
        for k, v in chosen.items():
            print(f"  {k:4s} {label(v)}")


# ---------------------------------------------------------------- evaluate

def run_evaluate_exposure(workers):
    d = out_dir("evaluate_exposure")
    with Tee(d / "log.txt"):
        chosen = json.loads((RESULTS / "tune_exposure" / "selected.json").read_text())
        frozen = _frozen_weights()
        s = splits()
        images = s["eval15"] + s["holdout"]
        print(f"evaluate_exposure: {len(images)} images, methods {list(chosen)}, {workers} workers")
        jobs = [(i, dict(chosen[m], name=m), frozen[i], {m: m}) for m in NEW_METHODS for i in images]
        rows = [r for res in parallel_map(_eval_job, jobs, workers, "frozen") for r in res]
        for r in rows:
            r["split"] = r["image"].split("/")[0].replace("our485", "holdout")
        write_csv(d / "frozen_per_image.csv", rows)
        for split in ("eval15", "holdout"):
            jobs = [(i, m, seed) for m in NEW_METHODS for i in s[split] for seed in EVAL_SEEDS[split]]
            rerun = parallel_map(_rerun_job, jobs, workers, f"rerun {split}")
            for r in rerun:
                r["split"] = split
            write_csv(d / f"rerun_{split}.csv", rerun)
        print("done; the exposure_stats experiment makes the tables")


# ---------------------------------------------------------------- RTV alone

def _variation(x):
    """total variation summed over x and y differences and channels."""
    return float(np.abs(np.diff(x, axis=1)).sum() + np.abs(np.diff(x, axis=0)).sum())


def _rtv_exposure_job(item):
    image_id, gain, name, spec = item
    low, _ = load_pair(image_id)
    img = gain * (low / 255.0)
    s = structure_float(img, spec)
    return {"image": image_id, "gain": gain, "method": name, "brightness": float(max_channel(img).mean()),
            "kept_variation": _variation(s) / _variation(img)}


def structure_float(img, spec):
    """RTV step of a method on a float image (no uint8 rounding or clipping)."""
    if spec["kind"] == "fixed":
        return rtv(img, spec["lam"], spec["sigma"])
    if spec["kind"] == "E" and not spec.get("spread"):
        return exposure_normalised(img, spec["lam"], spec["sigma"])
    raise ValueError(f"no float version for {spec}")


def run_rtv_facts(workers):
    """the quoted facts only (seconds); run_rtv_exposure also writes them."""
    d = out_dir("rtv_exposure")
    text = "\n".join(rtv_scale_facts())
    (d / "facts.txt").write_text(text + "\n")
    print(text)


def run_rtv_exposure(workers):
    d = out_dir("rtv_exposure")
    run_rtv_facts(workers)
    with Tee(d / "log.txt"):
        chosen = selected_methods()
        methods = {"default": DEFAULT, "tuned": chosen["tuned"], "E0": chosen["E0"], "E": chosen["E"]}
        tune = splits()["tune"]
        items = [(i, g, m, spec) for m, spec in methods.items() for g in RTV_GAINS for i in tune]
        print(f"rtv_exposure: {len(tune)} tune images x gains {RTV_GAINS} x {list(methods)}")
        rows = parallel_map(_rtv_exposure_job, items, workers, "rtv")
        write_csv(d / "per_image.csv", rows)
        table = []
        for m in methods:
            for g in RTV_GAINS:
                sel = [r for r in rows if r["method"] == m and r["gain"] == g]
                table.append([m, g, float(np.median([r["brightness"] for r in sel])),
                              float(np.median([r["kept_variation"] for r in sel]))])
        write_csv(d / "summary.csv", [dict(zip(("method", "gain", "median_brightness", "median_kept_variation"), t))
                                      for t in table])
        print(format_table(["method", "gain", "median mean max(RGB)", "median kept variation"], table))

        # exposure of every image set (mean of max(R, G, B))
        sets = {k: v for k, v in {**splits(), **lolv2_sets()}.items() if v}
        rows = []
        for name, ids in sets.items():
            for i in ids:
                low, high = load_pair(i)
                rows.append({"set": name, "image": i, "low": float(max_channel(low / 255.0).mean()),
                             "normal": float(max_channel(high / 255.0).mean())})
        write_csv(d / "set_brightness.csv", rows)
        print(format_table(["set", "n", "low p10", "low median", "low p90", "normal median"],
                           [[n, sum(r["set"] == n for r in rows)] +
                            list(np.percentile([r["low"] for r in rows if r["set"] == n], [10, 50, 90])) +
                            [float(np.median([r["normal"] for r in rows if r["set"] == n]))] for n in sets]))


def rtv_scale_facts():
    """numbers quoted in the report's section on RTV's exposure dependence: the edge weights of the
    first RTV iteration and the horizontal variation kept by RTV (0.01, 3) for eval15/1 at its own
    exposure and brightened five times, and the share of input pixels whose gradient is below RTV's
    sharpness floor eps_s = 0.02 (tune set)."""
    from lowlight.filters import forward_diff
    from lowlight.rtv import SHARPNESS, texture_weights
    lines = []
    low, _ = load_pair("eval15/1")
    for gain in (1.0, 5.0):
        img = gain * low / 255.0
        wx, _ = texture_weights(img, 3.0)
        edge = 0.5 * 0.01 * wx[:, :-1]  # lambda' u w of the linear system, horizontal edges
        kept = np.abs(np.diff(rtv(img, 0.01, 3.0), axis=1)).sum() / np.abs(np.diff(img, axis=1)).sum()
        lines.append(f"eval15/1 x{gain:g}: mean intensity {img.mean():.3f}, median edge weight lambda' u w "
                     f"{np.median(edge):.1f}, horizontal variation kept by RTV(0.01, 3) {kept:.3f}")
    shares = []
    for i in splits()["tune"]:
        s = load_pair(i)[0] / 255.0
        grad = np.sqrt(forward_diff(s, 1) ** 2 + forward_diff(s, 0) ** 2).mean(axis=2)
        shares.append(float((grad < SHARPNESS).mean()))
    lines.append(f"tune inputs, share of pixels with |grad| < {SHARPNESS}: median {np.median(shares):.2f}, "
                 f"range {min(shares):.2f} to {max(shares):.2f}")
    return lines


# ---------------------------------------------------------------- gain sweep

def _sweep_job(item):
    image_id, gain, name, spec, weights = item
    low0, high = load_pair(image_id)
    low = to_uint8(gain * low0.astype(np.float64))
    main = main_layer(low, CFG)
    comp = compensation_layer(low, structure(low, spec), CFG)
    out = fuse(main, comp, weights, CFG.correction)
    row = {"image": image_id, "gain": gain, "method": name, "brightness": float(max_channel(low / 255.0).mean())}
    row.update(all_metrics(out, low, high))
    return row


def run_exposure_sweep(workers):
    d = out_dir("exposure_sweep")
    with Tee(d / "log.txt"):
        chosen = selected_methods()
        methods = [m for m in ("default", "tuned", "C0", "E0", "E", "EC0", "N") if m in chosen]
        frozen = _frozen_weights()
        s = splits()
        images = s["eval15"] + s["holdout"]
        # keep the swept rows of an earlier run (fewer methods); compute only what is missing
        old = read_csv(d / "per_image.csv") if (d / "per_image.csv").exists() else []
        rows = [r for r in old if r["gain"] != 1.0]
        done = {(r["image"], r["gain"], r["method"]) for r in rows}
        items = [(i, g, m, chosen[m], frozen[i]) for m in methods for g in SWEEP_GAINS for i in images
                 if (i, g, m) not in done]
        print(f"exposure_sweep: {len(images)} test images x gains {SWEEP_GAINS} x {list(methods)}, frozen weights "
              f"(gain 1 rows come from the evaluate stages); {len(items)} jobs to run")
        rows += parallel_map(_sweep_job, items, workers, "sweep")
        ref = [r for st in ("evaluate", "evaluate_exposure", "evaluate_noise")
               if (RESULTS / st / "frozen_per_image.csv").exists()
               for r in read_csv(RESULTS / st / "frozen_per_image.csv")]
        for r in ref:
            if r["method"] in methods:
                low, _ = load_pair(r["image"])
                rows.append({"image": r["image"], "gain": 1.0, "method": r["method"],
                             "brightness": float(max_channel(low / 255.0).mean()), **{m: r[m] for m in METRICS}})
        write_csv(d / "per_image.csv", rows)
        table = []
        for m in methods:
            for g in sorted({r["gain"] for r in rows}):
                sel = [r for r in rows if r["method"] == m and r["gain"] == g]
                table.append([m, g] + [float(np.mean([r[k] for r in sel])) for k in ("PSNR", "SSIM", "LPIPS", "LOE")])
        write_csv(d / "summary.csv", [dict(zip(("method", "gain", "PSNR", "SSIM", "LPIPS", "LOE"), t)) for t in table])
        print(format_table(["method", "gain", "PSNR", "SSIM", "LPIPS", "LOE"], table))


# ---------------------------------------------------------------- LOL-v2

def _cross_default_job(image_id):
    """main layer (cached), the paper's default with ABC: its weights are the frozen ones."""
    low, high = load_pair(image_id)
    main = main_layer(low, CFG)
    write_rgb(CACHE / "main" / f"{_tag(image_id)}.png", main)
    comp = compensation_layer(low, structure(low, DEFAULT), CFG)
    write_rgb(CACHE / "comp" / "default" / f"{_tag(image_id)}.png", comp)
    t0 = time.perf_counter()
    w, fit, _ = optimise_weights(main, comp, CFG, seed=0)
    row = {"image": image_id, "method": "default", "seed": 0, "w1": float(w[0]), "w2": float(w[1]), "fitness": fit,
           "abc_seconds": time.perf_counter() - t0}
    row.update(all_metrics(fuse(main, comp, w, CFG.correction), low, high))
    return row


def run_cross_dataset(workers):
    d = out_dir("cross_dataset")
    with Tee(d / "log.txt"):
        chosen = selected_methods()
        sets = lolv2_sets()
        images = sets["v2real"] + sets["v2syn"]
        print(f"cross_dataset: LOL-v2 real {len(sets['v2real'])}, synthetic {len(sets['v2syn'])}; "
              f"methods {list(CROSS_METHODS)}, {workers} workers")
        for m in CROSS_METHODS:
            print(f"  {m:8s} {label(chosen[m])}")
        base = parallel_map(_cross_default_job, images, workers, "default + ABC")
        frozen = {r["image"]: (r["w1"], r["w2"]) for r in base}
        others = [m for m in CROSS_METHODS if m != "default"]
        jobs = [(i, dict(chosen[m], name=m), frozen[i], {m: m}) for m in others for i in images]
        rows = [r for res in parallel_map(_eval_job, jobs, workers, "frozen") for r in res]
        rows += [{k: v for k, v in r.items() if k not in ("seed", "w1", "w2", "fitness", "abc_seconds")}
                 for r in base]
        rerun = list(base)
        rerun += parallel_map(_rerun_job, [(i, m, 0) for m in others for i in images], workers, "rerun")
        for r in rows + rerun:
            r["split"] = r["image"].split("/")[0]
        write_csv(d / "frozen_per_image.csv", rows)
        write_csv(d / "rerun_per_image.csv", rerun)
        for setting, data in (("frozen", rows), ("rerun", rerun)):
            for split in sets:
                summary = _summary([r for r in data if r["split"] == split])
                print(f"\n{setting} weights, {split}")
                print(format_table(["method"] + list(METRICS) + ["n"],
                                   [[r["method"]] + [r[m] for m in METRICS] + [r["n"]] for r in summary]))
