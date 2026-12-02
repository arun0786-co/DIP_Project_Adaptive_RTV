"""Improvements to the command's default, msrcr-auto (dip_report.pdf, Section 4.6).

improve_tune_finish  step A: MSRCR's last step (clipping, re-stretch, colour strength) on the
                     80 mixed tune images, applied to the current hard switch's output
improve_tune_ramp    step B: a smooth switch between MSRCR of the input and msrcr-n, with the
                     current finishing and with step A's
improve_test         the current default and the three changed versions on the four test sets
                     on this machine, paired tests against the current default

Results go to results/results_improve/ and the MSRCR images before their last step are cached in
data/cache_improve/; the study's results/ folder is only read."""

import json

import numpy as np

from experiments.common import ROOT, Tee, format_table, parallel_map, read_csv, write_csv
from experiments.stats_tables import holm, paired
from lowlight import presets
from lowlight.color import to_uint8
from lowlight.data import load_pair, lolv2_sets, mixed_tune, read_rgb, sice2_images, splits, write_rgb
from lowlight.finishing import CURRENT, blend, colourfulness, finish, luma_std, msrcr_raw, ramp_weight
from lowlight.metrics.fullref import ssim
from lowlight.metrics.suite import HIGHER_IS_BETTER, all_metrics
from lowlight.variants import normalised_noise_std, structure

OUT = ROOT / "results" / "results_improve"
CACHE = ROOT / "data" / "cache_improve"
TAU = presets.SWITCH_TAU
S_REF = presets.N_RTV["sigma_ref"]
FINISH_GRID = [{"p_lo": lo, "p_hi": hi, "restretch": rs, "sat": sat}
               for rs in (False, True) for sat in (1.0, 1.2, 1.4, 1.6)
               for lo in (0.0, 0.005, 0.01, 0.02, 0.05) for hi in (0.95, 0.98, 0.99, 0.995, 1.0)]
TAU_GRID = tuple(S_REF * 2.0 ** (k / 4) for k in range(-16, 5))
W_GRID = tuple(round(0.05 * k, 2) for k in range(21))
TESTED = ("PSNR", "SSIM", "LPIPS", "NIQE", "LOE", "colour_ratio", "contrast_ratio")
HIGHER = {**HIGHER_IS_BETTER, "colour_ratio": True, "contrast_ratio": True}
SET_NAMES = {"lol": "LOL-v1 test", "v2real": "LOL-v2 real", "v2syn": "LOL-v2 synthetic", "sice": "SICE Part 1",
             "sice2": "SICE Part 2"}


def _out(name):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def _key(f):
    return f"lo{f['p_lo']:g}_hi{f['p_hi']:g}_{'rs' if f['restretch'] else 'no'}_sat{f['sat']:g}"


def branches(image_id):
    """(low, reference, MSRCR of the input before its last step, the same for msrcr-n, noise level)."""
    low, high = load_pair(image_id)
    tag = image_id.replace("/", "_")
    paths = {b: CACHE / b / f"{tag}.png" for b in ("input", "n")}
    if all(p.exists() for p in paths.values()):
        raw_in, raw_n = read_rgb(paths["input"]), read_rgb(paths["n"])
    else:
        raw_in = msrcr_raw(low)
        raw_n = msrcr_raw(to_uint8(255.0 * structure(low, presets.N_RTV)))
        write_rgb(paths["input"], raw_in)
        write_rgb(paths["n"], raw_n)
    return low, high, raw_in, raw_n, normalised_noise_std(low / 255.0)


def _lpips(a, b):
    from lowlight.metrics.perceptual import lpips_distance
    return lpips_distance(a, b)


def _score(rows, ssim_weight=1.0, lpips_weight=1.0):
    return float(np.mean([ssim_weight * r["SSIM"] - lpips_weight * r["LPIPS"] for r in rows]))


# ---------------------------------------------------------------- step A

def _finish_job(image_id):
    _, high, raw_in, raw_n, s = branches(image_id)
    raw = raw_in if ramp_weight(s, TAU, TAU) == 1.0 else raw_n
    rows = []
    for f in FINISH_GRID:
        out = finish(raw, **f)
        rows.append({"image": image_id, "setting": _key(f), "SSIM": ssim(high, out), "LPIPS": _lpips(high, out)})
    return rows


def run_tune_finish(workers):
    d = _out("tune_finish")
    with Tee(d / "log.txt"):
        images = mixed_tune()
        print(f"improve_tune_finish: {len(FINISH_GRID)} settings x {len(images)} mixed tune images, {workers} workers")
        rows = [r for res in parallel_map(_finish_job, images, workers, "finish") for r in res]
        write_csv(d / "per_image.csv", rows)
        by = {}
        for r in rows:
            by.setdefault(r["setting"], []).append(r)
        summary = [{"setting": _key(f), **f, "SSIM": float(np.mean([r["SSIM"] for r in by[_key(f)]])),
                    "LPIPS": float(np.mean([r["LPIPS"] for r in by[_key(f)]])), "score": _score(by[_key(f)])}
                   for f in FINISH_GRID]
        write_csv(d / "summary.csv", summary)
        best = max(summary, key=lambda r: r["score"])          # first in grid order on ties
        best_ssim = max(summary, key=lambda r: r["SSIM"])
        cur = next(r for r in summary if r["setting"] == _key(CURRENT))
        pick = {k: best[k] for k in ("p_lo", "p_hi", "restretch", "sat")}
        (d / "selected.json").write_text(json.dumps({
            "finish": pick, "criterion": "max mean SSIM - mean LPIPS on the 80 mixed tune images",
            "selected": {k: best[k] for k in ("SSIM", "LPIPS", "score")},
            "current": {k: cur[k] for k in ("SSIM", "LPIPS", "score")},
            "ssim_only_choice": {k: best_ssim[k] for k in ("setting", "SSIM", "LPIPS", "score")}}, indent=2) + "\n")
        top = sorted(summary, key=lambda r: -r["score"])[:10]
        print(format_table(["setting", "SSIM", "LPIPS", "SSIM - LPIPS"],
                           [[r["setting"], r["SSIM"], r["LPIPS"], r["score"]] for r in [cur] + top]))
        print(f"selected: {_key(pick)}; SSIM-only choice: {best_ssim['setting']}")


# ---------------------------------------------------------------- step B

def _ramp_job(item):
    image_id, finishes = item
    _, high, raw_in, raw_n, s = branches(image_id)
    rows = []
    for name, f in finishes.items():
        a, b = finish(raw_in, **f), finish(raw_n, **f)
        for w in W_GRID:
            out = blend(a, b, w)
            rows.append({"image": image_id, "finish": name, "w": w, "noise": s,
                         "SSIM": ssim(high, out), "LPIPS": _lpips(high, out)})
    return rows


def _ramp_pairs():
    return [(lo, hi) for i, lo in enumerate(TAU_GRID) for hi in TAU_GRID[i:]]


def run_tune_ramp(workers):
    d = _out("tune_ramp")
    with Tee(d / "log.txt"):
        new = json.loads((OUT / "tune_finish" / "selected.json").read_text())["finish"]
        finishes = {"current": CURRENT, "new": new}
        images = mixed_tune()
        print(f"improve_tune_ramp: {len(images)} mixed tune images, w on a 0.05 grid, finishes {finishes}")
        rows = [r for res in parallel_map(_ramp_job, [(i, finishes) for i in images], workers, "ramp") for r in res]
        write_csv(d / "per_image.csv", rows)
        look = {(r["image"], r["finish"], r["w"]): r for r in rows}
        noise = {r["image"]: r["noise"] for r in rows}
        grid, chosen = [], {}
        for name in finishes:
            for lo, hi in _ramp_pairs():
                sel = [look[(i, name, ramp_weight(noise[i], lo, hi))] for i in images]
                grid.append({"finish": name, "tau_lo": lo, "tau_hi": hi, "SSIM": float(np.mean([r["SSIM"] for r in sel])),
                             "LPIPS": float(np.mean([r["LPIPS"] for r in sel])), "score": _score(sel)})
            cand = [g for g in grid if g["finish"] == name]
            best = max(cand, key=lambda g: g["score"])
            hard = next(g for g in cand if g["tau_lo"] == g["tau_hi"] == min(TAU_GRID, key=lambda t: abs(t - TAU)))
            chosen[name] = {"tau_lo": best["tau_lo"], "tau_hi": best["tau_hi"],
                            "selected": {k: best[k] for k in ("SSIM", "LPIPS", "score")},
                            "hard_switch": {k: hard[k] for k in ("SSIM", "LPIPS", "score")},
                            "ssim_only_choice": {k: v for k, v in max(cand, key=lambda g: g["SSIM"]).items()
                                                 if k in ("tau_lo", "tau_hi", "SSIM", "LPIPS", "score")}}
            print(f"  {name} finishing: tau_lo {best['tau_lo']:.5f}, tau_hi {best['tau_hi']:.5f}; "
                  f"SSIM {best['SSIM']:.4f}, LPIPS {best['LPIPS']:.4f} (hard switch {hard['SSIM']:.4f}, "
                  f"{hard['LPIPS']:.4f})")
        write_csv(d / "grid.csv", grid)
        (d / "selected.json").write_text(json.dumps({"finishes": finishes, "ramps": chosen,
                                                     "criterion": "max mean SSIM - mean LPIPS on the 80 mixed tune "
                                                                  "images"}, indent=2) + "\n")


# ---------------------------------------------------------------- test

def test_sets():
    s = splits()
    v2 = lolv2_sets()
    return {"lol": s["eval15"] + s["holdout"], "v2real": v2["v2real"], "v2syn": v2["v2syn"],
            "sice": json.loads((ROOT / "results" / "sice" / "shots.json").read_text()),
            "sice2": sice2_images()}  # added once the data fitted on this machine


def methods():
    """name: (finishing, tau_lo, tau_hi)."""
    sel = json.loads((OUT / "tune_ramp" / "selected.json").read_text())
    new, ramps = sel["finishes"]["new"], sel["ramps"]
    return {"msrcr-auto": (CURRENT, TAU, TAU),
            "+ finishing": (new, TAU, TAU),
            "+ smooth switch": (CURRENT, ramps["current"]["tau_lo"], ramps["current"]["tau_hi"]),
            "+ both": (new, ramps["new"]["tau_lo"], ramps["new"]["tau_hi"])}


def _test_job(item):
    image_id, split, specs = item
    low, high, raw_in, raw_n, s = branches(image_id)
    ref_colour, ref_contrast = colourfulness(high), luma_std(high)
    rows = []
    for name, (f, lo, hi) in specs.items():
        w = ramp_weight(s, lo, hi)
        out = blend(finish(raw_in, **f), finish(raw_n, **f), w)
        if split == "lol" and image_id.startswith("eval15"):
            write_rgb(OUT / "test" / "images" / name.replace(" ", "").replace("+", "plus_") / f"{image_id.replace('/', '_')}.png", out)
        rows.append({"image": image_id, "split": split, "method": name, "noise": s, "w": w,
                     **all_metrics(out, low, high),
                     "colour_ratio": colourfulness(out) / max(ref_colour, 1e-6),
                     "contrast_ratio": luma_std(out) / max(ref_contrast, 1e-6)})
    return rows


def run_test(workers):
    d = _out("test")
    with Tee(d / "log.txt"):
        specs = methods()
        sets = test_sets()
        for k, v in specs.items():
            print(f"  {k:16s} finishing {_key(v[0])}, tau_lo {v[1]:.5f}, tau_hi {v[2]:.5f}")
        items = [(i, k, specs) for k, v in sets.items() for i in v]
        print(f"improve_test: {len(items)} test images, {workers} workers")
        rows = [r for res in parallel_map(_test_job, items, workers, "test") for r in res]
        write_csv(d / "per_image.csv", rows)

        stored = {r["image"]: r["SSIM"] for r in read_csv(ROOT / "results" / "switch" / "per_image.csv")}
        diffs = [abs(r["SSIM"] - stored[r["image"]]) for r in rows if r["method"] == "msrcr-auto"]
        print(f"agreement: msrcr-auto recomputed on {len(diffs)} images, max |SSIM - stored| {max(diffs):.2e}")

        by = {}
        for r in rows:
            by.setdefault((r["split"], r["method"]), {})[r["image"]] = r
        means = [{"set": k, "method": m, "n": len(v), **{x: float(np.mean([by[(k, m)][i][x] for i in v]))
                                                          for x in ("PSNR", "SSIM", "LPIPS", "NIQE", "LOE", "colour_ratio",
                                                                    "contrast_ratio", "w")}}
                 for k, v in sets.items() for m in specs]
        write_csv(d / "means.csv", means)
        print(format_table(["set", "method", "SSIM", "LPIPS", "PSNR", "NIQE", "LOE", "colour", "contrast", "mean w"],
                           [[SET_NAMES[r["set"]], r["method"], r["SSIM"], r["LPIPS"], r["PSNR"], r["NIQE"], r["LOE"],
                             r["colour_ratio"], r["contrast_ratio"], r["w"]] for r in means]))

        comps = []
        for m in [m for m in specs if m != "msrcr-auto"]:
            for metric in TESTED:
                family = [{"method": m, "metric": metric, "set": k, "n": len(v),
                           **paired([by[(k, m)][i][metric] for i in v], [by[(k, "msrcr-auto")][i][metric] for i in v],
                                    HIGHER[metric])} for k, v in sets.items()]
                for c, p in zip(family, holm([c["p"] for c in family])):
                    c["p_holm"] = float(p)
                comps += family
        write_csv(d / "comparisons.csv", comps)
        print("\nmethod minus msrcr-auto (mean diff, Holm p over the four sets, better/worse images)")
        print(format_table(["method", "metric", "set", "mean diff", "p Holm", "better/worse"],
                           [[c["method"], c["metric"], SET_NAMES[c["set"]], f"{c['mean_diff']:+.4f}", f"{c['p_holm']:.2g}",
                             f"{c['wins']}/{c['losses']}"] for c in comps if c["metric"] in ("SSIM", "LPIPS", "LOE",
                                                                                         "colour_ratio")]))
