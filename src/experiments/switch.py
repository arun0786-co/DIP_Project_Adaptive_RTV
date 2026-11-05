"""Whether to smooth at all (fifth amendment of docs/variants_and_protocol.md).

msrcr-auto runs MSRCR of the input when the noise of the exposure-normalised
input is below tau, and msrcr-n (MSRCR of N's RTV output) otherwise.

tune_switch  on the mixed tune set (the 40 LOL tune images and 40 clean LOL-v2
             synthetic training pairs): each input's noise and every metric of
             MSRCR of the input, msrcr-n and pipeline-n; tau by the highest mean
             SSIM over the grid, then the command's default by the same rule
switch       msrcr-auto through lowlight.api on every test set, each output
             checked against the stored row of the method it was routed to, and
             the planned paired tests against msrcr-n and MSRCR"""

import json

import numpy as np

from experiments.common import RESULTS, Tee, format_table, out_dir, parallel_map, read_csv, write_csv
from experiments.stats_tables import holm, paired
from lowlight import api, presets
from lowlight.data import load_pair, lolv2_sets, lolv2_tune, sice2_images, splits
from lowlight.metrics.suite import HIGHER_IS_BETTER, METRICS, all_metrics
from lowlight.retinex import msrcr
from lowlight.variants import normalised_noise_std, skips_rtv

S_REF = presets.N_RTV["sigma_ref"]
TAU_GRID = (0.0,) + tuple(S_REF * 2.0 ** (k / 4) for k in range(-16, 5))
DEFAULT_CANDIDATES = ("msrcr-n", "pipeline-n", "msrcr-auto")
TESTED = ("SSIM", "LPIPS", "LOE")
SET_NAMES = {"lol": "LOL-v1 test", "v2real": "LOL-v2 real", "v2syn": "LOL-v2 synthetic", "sice": "SICE Part 1",
             "sice2": "SICE Part 2"}


def _noise(low):
    return normalised_noise_std(low / 255.0)


def _routed(rows_by_method, s, tau):
    """the row of the method msrcr-auto with threshold tau uses for an input of noise s."""
    return rows_by_method["msrcr"] if skips_rtv(s, tau) else rows_by_method["msrcr-n"]


# ---------------------------------------------------------------- tune

def _tune_job(image_id):
    low, high = load_pair(image_id)
    outputs = {"msrcr": msrcr(low), "msrcr-n": api.enhance(low, "msrcr-n"), "pipeline-n": api.enhance(low, "pipeline-n")}
    source = "LOL tune" if image_id.startswith("our485") else "LOL-v2 synthetic train"
    return [{"image": image_id, "source": source, "noise": _noise(low), "method": m, **all_metrics(out, low, high)}
            for m, out in outputs.items()]


def run_tune(workers):
    d = out_dir("switch")
    with Tee(d / "log_tune.txt"):
        images = splits()["tune"] + lolv2_tune()
        print(f"tune_switch: {len(images)} mixed tune images (40 LOL tune, {len(images) - 40} LOL-v2 synthetic "
              f"train), {workers} workers")
        rows = [r for res in parallel_map(_tune_job, images, workers, "tune") for r in res]
        write_csv(d / "tune_per_image.csv", rows)
        by = {}
        for r in rows:
            by.setdefault(r["image"], {})[r["method"]] = r
        noise = {i: by[i]["msrcr"]["noise"] for i in images}

        def score(tau, metric="SSIM"):
            return float(np.mean([_routed(by[i], noise[i], tau)[metric] for i in images]))

        grid = []
        for tau in TAU_GRID:
            routed = [i for i in images if skips_rtv(noise[i], tau)]
            grid.append({"tau": tau, "SSIM": score(tau), "LPIPS": score(tau, "LPIPS"),
                         "to_msrcr_lol": sum(i.startswith("our485") for i in routed),
                         "to_msrcr_clean": sum(not i.startswith("our485") for i in routed)})
        write_csv(d / "tune_grid.csv", grid)
        print(format_table(["tau", "mean SSIM", "mean LPIPS", "LOL tune to MSRCR", "clean to MSRCR"],
                           [[g["tau"], g["SSIM"], g["LPIPS"], g["to_msrcr_lol"], g["to_msrcr_clean"]] for g in grid]))
        best = max(g["SSIM"] for g in grid)
        tied = [g["tau"] for g in grid if g["SSIM"] == best]
        tau = tied[(len(tied) - 1) // 2]
        print(f"best mean SSIM {best:.4f} at {len(tied)} grid value(s) {[round(t, 5) for t in tied]}; tau = {tau:.6f}")

        tune = {m: {k: float(np.mean([by[i][m][k] for i in images])) for k in ("SSIM", "LPIPS")}
                for m in ("msrcr", "msrcr-n", "pipeline-n")}
        tune["msrcr-auto"] = {"SSIM": score(tau), "LPIPS": score(tau, "LPIPS")}
        default = max(DEFAULT_CANDIDATES, key=lambda m: tune[m]["SSIM"])
        for m, v in tune.items():
            print(f"  {m:11s} mixed tune SSIM {v['SSIM']:.4f}, LPIPS {v['LPIPS']:.4f}")
        print(f"default (max mean SSIM on the mixed tune set among {list(DEFAULT_CANDIDATES)}): {default}")
        by_source = {src: {m: float(np.mean([r["SSIM"] for r in rows if r["source"] == src and r["method"] == m]))
                           for m in ("msrcr", "msrcr-n", "pipeline-n")} for src in ("LOL tune", "LOL-v2 synthetic train")}
        (d / "selected.json").write_text(json.dumps({
            "tau": tau, "s_ref": S_REF, "tied": tied, "criterion": "max mean SSIM on the mixed tune set (80)",
            "default": default, "tune": tune, "tune_SSIM_by_source": by_source}, indent=2) + "\n")


# ---------------------------------------------------------------- test

def test_sets():
    s = splits()
    v2 = lolv2_sets()
    return {"lol": s["eval15"] + s["holdout"], "v2real": v2["v2real"], "v2syn": v2["v2syn"],
            "sice": json.loads((RESULTS / "sice" / "shots.json").read_text()), "sice2": sice2_images()}


def stored_rows():
    """{method: {image: row}} of the stored outputs msrcr-auto can equal, and of LIME and Zero-DCE."""
    out = {}

    def add(name, path, **match):
        for r in read_csv(RESULTS / path):
            if all(r.get(k) == v for k, v in match.items()):
                out.setdefault(name, {})[r["image"]] = r

    add("msrcr-n", "final/per_image.csv", method="msrcr-n")
    add("msrcr-n", "sice2/per_image.csv", method="msrcr-n")
    for name, ref in (("msrcr", "MSRCR"), ("lime", "LIME"), ("zero-dce", "Zero-DCE")):
        add(name, "other_methods/per_image.csv", method=ref)
        add(name, "sice/per_image.csv", method=ref, output="reference")
        add(name, "sice2/per_image.csv", method=name)
    return out


def _job(item):
    image_id, split = item
    low, high = load_pair(image_id)
    s = _noise(low)
    return {"image": image_id, "split": split, "noise": s,
            "routed": "msrcr" if skips_rtv(s, presets.SWITCH_TAU) else "msrcr-n",
            **all_metrics(api.enhance(low, "msrcr-auto"), low, high)}


def run(workers):
    d = out_dir("switch")
    with Tee(d / "log.txt"):
        selected = json.loads((d / "selected.json").read_text())
        if selected["tau"] != presets.SWITCH_TAU:
            raise RuntimeError(f"presets.SWITCH_TAU {presets.SWITCH_TAU} is not the selected tau {selected['tau']}")
        sets = test_sets()
        print(f"switch: msrcr-auto (tau = {presets.SWITCH_TAU:.6f}) on " +
              ", ".join(f"{SET_NAMES[k]} ({len(v)})" for k, v in sets.items()) + f", {workers} workers")
        rows = parallel_map(_job, [(i, k) for k, v in sets.items() for i in v], workers, "msrcr-auto")
        write_csv(d / "per_image.csv", rows)
        stored = stored_rows()
        diffs = [abs(r["SSIM"] - stored[r["routed"]][r["image"]]["SSIM"]) for r in rows]
        print(f"agreement: every output against the stored row of the method it was routed to, "
              f"{len(diffs)} images, max |SSIM difference| {max(diffs):.2e}")

        table = []
        for k, v in sets.items():
            sel = [r for r in rows if r["split"] == k]
            table.append([SET_NAMES[k], len(v), sum(r["routed"] == "msrcr" for r in sel),
                          float(np.median([r["noise"] for r in sel]))])
        print(format_table(["set", "n", "to MSRCR", "median noise"], table, floatfmt="{:.4f}"))

        means = []
        for k, v in sets.items():
            for m in ("msrcr-auto", "msrcr-n", "msrcr", "lime", "zero-dce"):
                src = {r["image"]: r for r in rows if r["split"] == k} if m == "msrcr-auto" else stored[m]
                means.append({"set": k, "method": m, "n": len(v),
                              **{x: float(np.mean([src[i][x] for i in v])) for x in METRICS}})
        write_csv(d / "means.csv", means)
        print(format_table(["set", "method", "PSNR", "SSIM", "LPIPS", "NIQE", "LOE"],
                           [[SET_NAMES[r["set"]], r["method"]] + [r[x] for x in ("PSNR", "SSIM", "LPIPS", "NIQE", "LOE")]
                            for r in means]))

        comparisons = []
        for other in ("msrcr-n", "msrcr"):
            for metric in TESTED:
                family = []
                for k, v in sets.items():
                    auto = {r["image"]: r[metric] for r in rows if r["split"] == k}
                    c = paired([auto[i] for i in v], [stored[other][i][metric] for i in v], HIGHER_IS_BETTER[metric])
                    family.append({"comparison": f"msrcr-auto - {other}", "metric": metric, "set": k, "n": len(v), **c})
                for c, p in zip(family, holm([c["p"] for c in family])):
                    c["p_holm"] = float(p)
                comparisons += family
        write_csv(d / "comparisons.csv", comparisons)
        print(format_table(["comparison", "metric", "set", "mean diff [95% CI]", "p Holm", "W/T/L"],
                           [[c["comparison"], c["metric"], SET_NAMES[c["set"]],
                             f"{c['mean_diff']:+.4f} [{c['ci_low']:+.4f}, {c['ci_high']:+.4f}]", f"{c['p_holm']:.3g}",
                             f"{c['wins']}/{c['ties']}/{c['losses']}"] for c in comparisons]))


def run_runtime(workers):
    """single-process time of msrcr-auto on two 600 x 400 eval15 images, the first that keeps RTV and the
    first that skips it; run on an idle machine."""
    import time
    d = out_dir("switch")
    with Tee(d / "log_runtime.txt"):
        rows = []
        lows = {i: load_pair(i)[0] for i in splits()["eval15"]}
        routes = {i: skips_rtv(_noise(low), presets.SWITCH_TAU) for i, low in lows.items()}
        for skip in (False, True):
            image_id = next(i for i in lows if routes[i] == skip)
            low = lows[image_id]
            api.enhance(low, "msrcr-auto")  # warm-up
            times = []
            for _ in range(5):
                t0 = time.perf_counter()
                api.enhance(low, "msrcr-auto")
                times.append(time.perf_counter() - t0)
            routed = "msrcr" if skip else "msrcr-n"
            rows.append({"image": image_id, "shape": "x".join(map(str, low.shape[:2])), "routed": routed,
                         "seconds": float(np.median(times))})
            print(f"  {image_id} ({rows[-1]['shape']}, routed to {routed}): {rows[-1]['seconds']:.2f} s (median of 5)")
        write_csv(d / "runtime.csv", rows)
