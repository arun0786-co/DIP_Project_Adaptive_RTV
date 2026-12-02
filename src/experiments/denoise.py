"""A real denoiser in place of RTV inside msrcr-blend (results in results/results_denoise/).

denoise_tune  k (strength as a multiple of the measured noise) for NLM and BM3D on the 80 mixed
              tune images, by mean SSIM - mean LPIPS; msrcr-blend scored on the same images
denoise_test  the selected NLM and BM3D on the five test sets against msrcr-blend's stored rows

Results go to results/results_denoise/; the MSRCR of the input is reused from data/cache_improve/."""

import json
import time

import numpy as np

from experiments.common import ROOT, Tee, format_table, parallel_map, read_csv, write_csv
from experiments.improve import SET_NAMES, branches, test_sets
from experiments.stats_tables import holm, paired
from lowlight import presets
from lowlight.denoise import DENOISERS, denoise
from lowlight.data import load_pair, mixed_tune
from lowlight.finishing import blend, finish, msrcr_raw, ramp_weight
from lowlight.metrics.fullref import ssim
from lowlight.metrics.suite import HIGHER_IS_BETTER, all_metrics

OUT = ROOT / "results" / "results_denoise"
K_GRID = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
TESTED = ("PSNR", "SSIM", "LPIPS", "NIQE", "LOE")


def _out(name):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def _lpips(a, b):
    from lowlight.metrics.perceptual import lpips_distance
    return lpips_distance(a, b)


def output(low, raw_in, raw_n, s, kind, k):
    """msrcr-blend with the smoothing branch built from a denoiser (kind) or from N's RTV (kind None)."""
    w = ramp_weight(s, presets.BLEND_TAU_LO, presets.BLEND_TAU_HI)
    plain = finish(raw_in, **presets.BLEND_FINISH)
    if w >= 1.0:
        return plain, w
    raw = raw_n if kind is None else msrcr_raw(denoise(low, kind, k))
    return blend(plain, finish(raw, **presets.BLEND_FINISH), w), w


# ---------------------------------------------------------------- tune

def _tune_job(image_id):
    low, high, raw_in, raw_n, s = branches(image_id)
    rows = []
    out, w = output(low, raw_in, raw_n, s, None, 0.0)
    rows.append({"image": image_id, "method": "msrcr-blend", "k": "", "w": w, "SSIM": ssim(high, out),
                 "LPIPS": _lpips(high, out)})
    for kind in DENOISERS:
        for k in K_GRID:
            out, w = output(low, raw_in, raw_n, s, kind, k)
            rows.append({"image": image_id, "method": kind, "k": k, "w": w, "SSIM": ssim(high, out),
                         "LPIPS": _lpips(high, out)})
    return rows


def run_tune(workers):
    d = _out("tune")
    with Tee(d / "log.txt"):
        images = mixed_tune()
        print(f"denoise_tune: {list(DENOISERS)} x k in {K_GRID} on {len(images)} mixed tune images, {workers} workers")
        rows = [r for res in parallel_map(_tune_job, images, workers, "tune") for r in res]
        write_csv(d / "per_image.csv", rows)
        groups = {}
        for r in rows:
            groups.setdefault((r["method"], r["k"]), []).append(r)
        summary = [{"method": m, "k": k, "SSIM": float(np.mean([r["SSIM"] for r in v])),
                    "LPIPS": float(np.mean([r["LPIPS"] for r in v])),
                    "score": float(np.mean([r["SSIM"] - r["LPIPS"] for r in v]))} for (m, k), v in groups.items()]
        write_csv(d / "summary.csv", summary)
        chosen = {}
        for kind in DENOISERS:
            best = max((r for r in summary if r["method"] == kind), key=lambda r: r["score"])
            chosen[kind] = {"k": best["k"], "SSIM": best["SSIM"], "LPIPS": best["LPIPS"], "score": best["score"]}
        ref = next(r for r in summary if r["method"] == "msrcr-blend")
        chosen["msrcr-blend"] = {k: ref[k] for k in ("SSIM", "LPIPS", "score")}
        (d / "selected.json").write_text(json.dumps(chosen, indent=2) + "\n")
        print(format_table(["method", "k", "SSIM", "LPIPS", "SSIM - LPIPS"],
                           [[r["method"], r["k"], r["SSIM"], r["LPIPS"], r["score"]] for r in summary]))
        print("selected:", {k: v.get("k") for k, v in chosen.items() if k in DENOISERS})


# ---------------------------------------------------------------- test

def _test_job(item):
    image_id, split, ks = item
    low, high, raw_in, raw_n, s = branches(image_id)
    rows = []
    for kind, k in ks.items():
        out, w = output(low, raw_in, raw_n, s, kind, k)
        rows.append({"image": image_id, "split": split, "method": kind, "k": k, "w": w, **all_metrics(out, low, high)})
    return rows


def run_test(workers):
    d = _out("test")
    with Tee(d / "log.txt"):
        ks = {kind: v["k"] for kind, v in json.loads((OUT / "tune" / "selected.json").read_text()).items()
              if kind in DENOISERS}
        sets = test_sets()
        items = [(i, k, ks) for k, v in sets.items() for i in v]
        print(f"denoise_test: {ks} on {len(items)} test images, {workers} workers")
        rows = [r for res in parallel_map(_test_job, items, workers, "test") for r in res]
        write_csv(d / "per_image.csv", rows)
        by = {}
        for r in rows:
            by.setdefault(r["method"], {})[r["image"]] = r
        by["msrcr-blend"] = {r["image"]: r for r in read_csv(ROOT / "results" / "results_improve" / "test" / "per_image.csv")
                             if r["method"] == "+ both"}
        names = ["msrcr-blend", *DENOISERS]
        means = [{"set": k, "method": m, "n": len(v), **{x: float(np.mean([by[m][i][x] for i in v])) for x in TESTED}}
                 for k, v in sets.items() for m in names]
        write_csv(d / "means.csv", means)
        print(format_table(["set", "method", "SSIM", "LPIPS", "PSNR", "NIQE", "LOE"],
                           [[SET_NAMES[r["set"]], r["method"], r["SSIM"], r["LPIPS"], r["PSNR"], r["NIQE"], r["LOE"]]
                            for r in means]))
        comps = []
        for kind in DENOISERS:
            for metric in TESTED:
                family = [{"method": kind, "metric": metric, "set": k, "n": len(v),
                           **paired([by[kind][i][metric] for i in v], [by["msrcr-blend"][i][metric] for i in v],
                                    HIGHER_IS_BETTER[metric])} for k, v in sets.items()]
                for c, p in zip(family, holm([c["p"] for c in family])):
                    c["p_holm"] = float(p)
                comps += family
        write_csv(d / "comparisons.csv", comps)
        print("\ndenoiser minus msrcr-blend (mean diff, Holm p over the five sets, better/worse images)")
        print(format_table(["method", "metric", "set", "mean diff", "p Holm", "better/worse"],
                           [[c["method"], c["metric"], SET_NAMES[c["set"]], f"{c['mean_diff']:+.4f}", f"{c['p_holm']:.2g}",
                             f"{c['wins']}/{c['losses']}"] for c in comps if c["metric"] in ("SSIM", "LPIPS", "LOE")]))

        low, _ = load_pair("eval15/22")
        times = []
        for kind in ["rtv (N)", *DENOISERS]:
            ts = []
            for _ in range(3):
                t0 = time.perf_counter()
                if kind == "rtv (N)":
                    from lowlight.variants import structure
                    structure(low, presets.N_RTV)
                else:
                    denoise(low, kind, ks[kind])
                ts.append(time.perf_counter() - t0)
            times.append({"step": kind, "seconds": float(np.median(ts))})
        write_csv(d / "runtime.csv", times)
        print(format_table(["smoothing step on eval15/22 (one process)", "seconds"], [[t["step"], t["seconds"]] for t in times]))
