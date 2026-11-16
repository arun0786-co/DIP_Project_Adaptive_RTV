"""Statistics for the experiments added after the proposal's study: variant E on
the LOL test sets, LOL-v2, the exposure sweep, the reference methods and the
fusion analysis. Same tests as stats_tables (paired Wilcoxon, Holm over the
comparisons of one table cell family, bootstrap 95% interval, win/tie/loss)."""

import json

import numpy as np
from scipy import stats as st

from experiments.common import RESULTS, ROOT, Tee, format_table, out_dir, read_csv, write_csv
from experiments.stats_tables import holm, paired
from lowlight.color import max_channel
from lowlight.data import load_pair
from lowlight.metrics.suite import HIGHER_IS_BETTER, METRICS

MAIN = ["PSNR", "SSIM", "LPIPS", "NIQE", "LOE"]
# (method, reference) pairs tested in every setting
COMPARISONS = [("E0", "default"), ("E0", "tuned"), ("E", "tuned"), ("EC0", "tuned"), ("EC0", "C0"),
               ("C0", "tuned"), ("tuned", "default")]
V2_EXTRA = [("none", "tuned"), ("default", "tuned")]
# variant N, added after the LOL-v2 results: a separate Holm family, so the tests above are unchanged
NOISE_COMPARISONS = [("N", "tuned"), ("NC0", "tuned"), ("N", "E"), ("NC0", "EC0")]


def per_image(rows):
    """{method: {image: {metric: mean over seeds}}}."""
    out = {}
    for r in rows:
        out.setdefault(r["method"], {}).setdefault(r["image"], []).append(r)
    return {m: {i: {k: float(np.mean([x[k] for x in v])) for k in METRICS} for i, v in d.items()}
            for m, d in out.items()}


def lol_rows(setting):
    """per-image rows of every method on eval15 + holdout for one ABC setting."""
    stages = [st for st in ("evaluate", "evaluate_exposure", "evaluate_noise") if (RESULTS / st).exists()]
    if setting == "frozen":
        rows = [r for st in stages for r in read_csv(RESULTS / st / "frozen_per_image.csv")]
    else:
        rows = []
        for st in stages:
            for split in ("eval15", "holdout"):
                rows += read_csv(RESULTS / st / f"rerun_{split}.csv")
    for r in rows:
        r["split"] = r["image"].split("/")[0].replace("our485", "holdout")
    return rows


def v2_rows(setting):
    name = "frozen_per_image.csv" if setting == "frozen" else "rerun_per_image.csv"
    return [r for st in ("cross_dataset", "cross_dataset_noise") if (RESULTS / st / name).exists()
            for r in read_csv(RESULTS / st / name)]


def compare(data, images, pairs, metrics=MAIN):
    """paired tests; Holm over the pairs, separately for each metric."""
    out = []
    for metric in metrics:
        block = []
        for m, ref in pairs:
            if m not in data or ref not in data:
                continue
            a = [data[m][i][metric] for i in images]
            b = [data[ref][i][metric] for i in images]
            block.append({"method": m, "reference": ref, "metric": metric, **paired(a, b, HIGHER_IS_BETTER[metric])})
        for row, p in zip(block, holm([r["p"] for r in block])):
            row["p_holm"] = float(p)
        out += block
    return out


def cell(c, digits=4):
    return (f"{c['mean_diff']:+.{digits}f} [{c['ci_low']:+.{digits}f}, {c['ci_high']:+.{digits}f}] "
            f"p={c['p_holm']:.2g} {c['wins']}/{c['ties']}/{c['losses']}")


def run(workers):
    d = out_dir("stats_extension")
    with Tee(d / "log.txt"):
        all_cmp, all_means = [], []
        blocks = [("frozen", "eval15", lol_rows), ("frozen", "holdout", lol_rows), ("rerun", "eval15", lol_rows),
                  ("rerun", "holdout", lol_rows), ("frozen", "v2real", v2_rows), ("frozen", "v2syn", v2_rows),
                  ("rerun", "v2real", v2_rows), ("rerun", "v2syn", v2_rows)]
        # the reference methods do not use the pipeline, so a study in another folder reads the main one's
        others = RESULTS / "other_methods" / "per_image.csv"
        others = read_csv(others if others.exists() else ROOT / "results" / "other_methods" / "per_image.csv")
        for setting, split, source in blocks:
            rows = [r for r in source(setting) if r["split"] == split]
            data = per_image(rows)
            images = sorted(data["tuned"])
            pairs = COMPARISONS + (V2_EXTRA if split.startswith("v2") else [])
            cmp = compare(data, images, pairs)
            if "N" in data:
                cmp += compare(data, images, NOISE_COMPARISONS + ([("N", "none")] if split.startswith("v2") else []))
            for c in cmp:
                c.update(setting=setting, split=split, n=len(images))
            all_cmp += cmp
            ref = per_image([r for r in others if r["split"] == split])
            table = []
            for m in list(ref) + [m for m in ("default", "tuned", "none", "A", "B", "C", "C0", "D", "E0", "E", "EC0",
                                              "N", "NC0") if m in data]:
                src = ref if m in ref else data
                vals = [float(np.mean([src[m][i][k] for i in images])) for k in METRICS]
                table.append([m] + vals)
                all_means.append({"setting": setting, "split": split, "method": m, "n": len(images),
                                  **dict(zip(METRICS, vals))})
            print(f"\n[{setting} weights, {split}, n = {len(images)}] means (reference methods have no ABC)")
            print(format_table(["method"] + list(METRICS), table))
            print(f"[{setting}, {split}] paired: mean diff [95% CI], Holm p, wins/ties/losses")
            print(format_table(["comparison", "metric", "result"],
                               [[f"{c['method']} - {c['reference']}", c["metric"], cell(c)] for c in cmp]))
        write_csv(d / "comparisons.csv", all_cmp)
        write_csv(d / "means.csv", all_means)

        # exposure sweep: mean per gain, and E - tuned at every gain
        sweep = read_csv(RESULTS / "exposure_sweep" / "per_image.csv")
        gains = sorted({r["gain"] for r in sweep})
        rows_txt, sweep_cmp = [], []
        for g in gains:
            data = per_image([r for r in sweep if r["gain"] == g])
            images = sorted(data["tuned"])
            cmp = compare(data, images, [("E", "tuned"), ("E0", "default"), ("EC0", "C0"), ("EC0", "tuned")],
                          ["SSIM", "LPIPS"])
            if "N" in data:  # separate family, as above
                cmp += compare(data, images, [("N", "tuned"), ("N", "E")], ["SSIM", "LPIPS"])
            for c in cmp:
                c.update(gain=g, n=len(images))
                sweep_cmp.append(c)
                rows_txt.append([g, f"{c['method']} - {c['reference']}", c["metric"], cell(c)])
        write_csv(d / "exposure_sweep_comparisons.csv", sweep_cmp)
        print("\nexposure sweep (frozen weights, eval15 + holdout): paired differences at each input gain")
        print(format_table(["gain", "comparison", "metric", "result"], rows_txt))

        # does E's gain over tuned depend on the input's exposure?
        corr = []
        for setting in ("frozen", "rerun"):
            for name, rows in (("LOL test", lol_rows(setting)), ("LOL-v2", v2_rows(setting))):
                data = per_image(rows)
                images = sorted(data["tuned"])
                bright = {i: float(max_channel(load_pair(i)[0] / 255.0).mean()) for i in images}
                for m in [m for m in ("E", "E0", "EC0", "N", "NC0") if m in data]:
                    for metric in ("SSIM", "LPIPS"):
                        gain = [data[m][i][metric] - data["tuned"][i][metric] for i in images]
                        rho, p = st.spearmanr(gain, [bright[i] for i in images])
                        corr.append({"setting": setting, "sets": name, "method": m, "metric": metric,
                                     "spearman_rho": float(rho), "p": float(p), "n": len(images)})
        write_csv(d / "gain_vs_brightness.csv", corr)
        print("\nSpearman rho of (method - tuned) with the input's mean max(R, G, B)")
        print(format_table(["setting", "sets", "method", "metric", "rho", "p", "n"],
                           [[c["setting"], c["sets"], c["method"], c["metric"], c["spearman_rho"], c["p"], c["n"]]
                            for c in corr], floatfmt="{:.3g}"))

        # post hoc: the pipeline stopped after MSRCR of the RTV output (stage_ablation; the tune set
        # ranks the stages the same way, results/stage_ablation/log_tune.txt)
        if not (RESULTS / "stage_ablation").exists():  # a study that stops at the pipelines
            return
        stages = read_csv(RESULTS / "stage_ablation" / "per_image.csv")
        fused = read_csv(RESULTS / "fusion_analysis" / "per_image.csv")
        short_cmp, rows_txt = [], []
        for split in ("eval15", "holdout", "v2real", "v2syn"):
            data = {}
            for r in stages:
                if r["split"] == split and r["stage"] == "MSRCR" and r["method"] in ("tuned", "E", "N"):
                    data.setdefault(f"MSRCR({r['method']})", {})[r["image"]] = r
            for r in fused:  # N with the noise-aware fusion ratio (lowlight enhance --method pipeline-n)
                if r["split"] == split and r["method"] == "N" and r["rule"] == "noise":
                    data.setdefault("pipeline-n", {})[r["image"]] = r
            for r in others:
                if r["split"] == split:
                    data.setdefault(r["method"], {})[r["image"]] = r
            source = lol_rows("rerun") if split in ("eval15", "holdout") else v2_rows("rerun")
            pipe = per_image([r for r in source if r["split"] == split])
            data["pipeline(tuned)"] = pipe["tuned"]
            data["pipeline(EC0)"] = pipe["EC0"]
            images = sorted(data["MSRCR(E)"])
            families = [[("MSRCR(E)", ref) for ref in ("MSRCR(tuned)", "MSRCR", "Zero-DCE", "LIME", "pipeline(tuned)",
                                                       "pipeline(EC0)")],
                        # added with variant N, as a separate Holm family
                        [("MSRCR(N)", ref) for ref in ("MSRCR(E)", "MSRCR(tuned)", "MSRCR", "Zero-DCE", "LIME",
                                                       "pipeline(tuned)", "pipeline-n")]]
            for pairs in families:
                for c in compare(data, images, pairs):
                    c.update(split=split, n=len(images))
                    short_cmp.append(c)
                    if c["metric"] in ("SSIM", "LPIPS", "LOE"):
                        rows_txt.append([split, f"{c['method']} - {c['reference']}", c["metric"], cell(c)])
        write_csv(d / "short_pipeline_comparisons.csv", short_cmp)
        print("\npost hoc: MSRCR of the RTV output (the pipeline's first stage) against other outputs "
              "(pipelines: ABC re-run)")
        print(format_table(["set", "comparison", "metric", "result"], rows_txt))

        # SICE: real exposure changes of the same scene (results/sice, nothing tuned there)
        sice_path = RESULTS / "sice" / "per_image.csv"
        if sice_path.exists():
            sice = read_csv(sice_path)
            pipe = {}
            for r in sice:
                key = r["method"] if r["output"] != "MSRCR stage" else f"MSRCR({r['method']})"
                pipe.setdefault(key, {})[r["image"]] = r
            images = sorted(pipe["tuned"])
            cmp = compare(pipe, images, [("default", "tuned"), ("E", "tuned"), ("N", "tuned"), ("N", "E"),
                                          ("MSRCR(N)", "Zero-DCE"), ("MSRCR(N)", "MSRCR"), ("MSRCR(N)", "N")])
            for c in cmp:
                c.update(split="sice", n=len(images))
            write_csv(d / "sice_comparisons.csv", cmp)
            print(f"\nSICE ({len(images)} under-exposed shots): paired, ABC run per method")
            print(format_table(["comparison", "metric", "result"],
                               [[f"{c['method']} - {c['reference']}", c["metric"], cell(c)] for c in cmp]))
            # within each scene: how much worse is the darkest kept shot than the brightest?
            scenes = {}
            for i in images:
                scenes.setdefault(i.split("/")[1], []).append(i)
            scenes = {k: sorted(v, key=lambda i: pipe["tuned"][i]["brightness"]) for k, v in scenes.items()
                      if len(v) >= 2}
            drop_rows = []
            # two families per metric, Holm within each: the pipeline variants against the tuned fixed RTV,
            # and the reference methods against the first stage with N (the lowlight command's default)
            families = [("tuned", ("default", "E", "N")), ("MSRCR(N)", ("MSRCR", "HE", "LIME", "Zero-DCE"))]
            for metric in ("SSIM", "LPIPS"):
                sign = 1.0 if HIGHER_IS_BETTER[metric] else -1.0
                drop = {m: [sign * (pipe[m][v[-1]][metric] - pipe[m][v[0]][metric]) for v in scenes.values()]
                        for m in {m for ref, ms in families for m in (ref, *ms)}}
                for ref, methods in families:
                    block = []
                    for m in methods:
                        c = paired(drop[m], drop[ref], False)  # a smaller drop is better
                        block.append({"metric": metric, "method": m, "reference": ref, "n_scenes": len(scenes),
                                      "mean_drop": float(np.mean(drop[m])),
                                      "reference_mean_drop": float(np.mean(drop[ref])), **c})
                    for row, p_ in zip(block, holm([r["p"] for r in block])):
                        row["p_holm"] = float(p_)
                    drop_rows += block
            write_csv(d / "sice_exposure_drop.csv", drop_rows)
            print(f"\nSICE, {len(scenes)} scenes with two or more shots: quality lost from the brightest to the "
                  "darkest shot (positive = worse when darker), method against a reference method")
            print(format_table(["metric", "method", "reference", "mean drop", "reference's mean drop",
                                "difference [CI]", "Holm p", "scenes with a smaller/larger drop"],
                               [[r["metric"], r["method"], r["reference"], r["mean_drop"], r["reference_mean_drop"],
                                 f"{r['mean_diff']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]",
                                 f"{r['p_holm']:.2g}", f"{r['wins']}/{r['losses']}"] for r in drop_rows]))

        # SICE Part 2: the held-out multi-exposure test (fourth amendment; families fixed beforehand)
        sice2_path = RESULTS / "sice2" / "per_image.csv"
        # a study that ran only the ABC phase of sice2 has none of the command's methods to compare
        if sice2_path.exists() and any(r["method"] == "msrcr-n" for r in read_csv(sice2_path)):
            s2 = {}
            for r in read_csv(sice2_path):
                s2.setdefault(r["method"], {})[r["image"]] = r
            images = sorted(s2["msrcr-n"])
            families = [("default against the references", [("msrcr-n", ref) for ref in ("zero-dce", "msrcr", "lime",
                                                                                          "he")]),
                        ("pipelines with ABC", [("pipeline N (ABC)", "sun2022-tuned"),
                                                ("pipeline N (ABC)", "pipeline E (ABC)")]),
                        ("noise estimate fix", [("msrcr-n", "msrcr-n, previous estimate")])]
            cmp2, rows_txt = [], []
            for family, pairs in families:
                for c in compare(s2, images, pairs):
                    c.update(family=family, split="sice2", n=len(images))
                    cmp2.append(c)
                    if c["metric"] in ("SSIM", "LPIPS", "LOE"):
                        rows_txt.append([family, f"{c['method']} - {c['reference']}", c["metric"], cell(c)])
            write_csv(d / "sice2_comparisons.csv", cmp2)
            print(f"\nSICE Part 2 ({len(images)} shots, Zero-DCE's test rule): paired, Holm within each family")
            print(format_table(["family", "comparison", "metric", "result"], rows_txt))
            sequences = {}
            for i in images:
                sequences.setdefault(s2["msrcr-n"][i]["sequence"], []).append(i)
            sequences = {k: sorted(v, key=lambda i: s2["msrcr-n"][i]["brightness"]) for k, v in sequences.items()}
            ratio = [s2["msrcr-n"][v[-1]]["brightness"] / max(s2["msrcr-n"][v[0]]["brightness"], 1e-9)
                     for v in sequences.values()]
            drop_rows = []
            for metric in ("SSIM", "LPIPS"):
                sign = 1.0 if HIGHER_IS_BETTER[metric] else -1.0
                for ref, methods in (("sun2022-tuned", ("sun2022", "pipeline E (ABC)", "pipeline N (ABC)")),
                                     ("msrcr-n", ("msrcr", "he", "lime", "zero-dce"))):
                    if any(m not in s2 for m in (ref, *methods)):  # the ABC outputs are a later stage
                        continue
                    drop = {m: [sign * (s2[m][v[-1]][metric] - s2[m][v[0]][metric]) for v in sequences.values()]
                            for m in (ref, *methods)}
                    block = [{"metric": metric, "method": m, "reference": ref, "n_scenes": len(sequences),
                              "median_exposure_ratio": float(np.median(ratio)), "mean_drop": float(np.mean(drop[m])),
                              "reference_mean_drop": float(np.mean(drop[ref])), **paired(drop[m], drop[ref], False)}
                             for m in methods]
                    for row, p_ in zip(block, holm([r["p"] for r in block])):
                        row["p_holm"] = float(p_)
                    drop_rows += block
            write_csv(d / "sice2_exposure_drop.csv", drop_rows)
            print(f"\nSICE Part 2, {len(sequences)} sequences: quality lost from the brightest to the darkest selected "
                  f"shot (median exposure ratio {np.median(ratio):.2f})")
            print(format_table(["metric", "method", "reference", "mean drop", "reference's mean drop", "Holm p",
                                "smaller/larger drop"],
                               [[r["metric"], r["method"], r["reference"], r["mean_drop"], r["reference_mean_drop"],
                                 f"{r['p_holm']:.2g}", f"{r['wins']}/{r['losses']}"] for r in drop_rows]))

        # fusion: fixed t and oracle t against ABC
        fa = read_csv(RESULTS / "fusion_analysis" / "per_image.csv")
        fixed_t = json.loads((RESULTS / "fusion_analysis" / "selected.json").read_text())["fixed_t"]
        fa_cmp, rows_txt = [], []
        for split in ("eval15", "holdout", "v2real", "v2syn", "sice"):
            for m in fixed_t:
                sel = [r for r in fa if r["split"] == split and r["method"] == m]
                data = {}
                for r in sel:
                    data.setdefault(r["rule"], {})[r["image"]] = r
                if "ABC" not in data:
                    continue
                images = sorted(data["ABC"])
                for rule in [r for r in ("fixed", "noise", "oracle") if r in data]:
                    block = []
                    for metric in MAIN:
                        a = [data[rule][i][metric] for i in images]
                        b = [data["ABC"][i][metric] for i in images]
                        block.append({"split": split, "method": m, "rule": rule, "metric": metric, "n": len(images),
                                      **paired(a, b, HIGHER_IS_BETTER[metric])})
                    for row, p in zip(block, holm([r["p"] for r in block])):
                        row["p_holm"] = float(p)
                        if row["metric"] in ("SSIM", "LPIPS", "PSNR"):
                            rows_txt.append([split, m, f"{rule} - ABC", row["metric"], cell(row)])
                    fa_cmp += block
        write_csv(d / "fusion_comparisons.csv", fa_cmp)
        print(f"\nfusion: fixed t (tune-selected: {fixed_t}) and per-image oracle t against ABC (re-run, seed 0)")
        print(format_table(["set", "method", "comparison", "metric", "result"], rows_txt))

        # the noise level of the inputs, and the per-image best t against it (why t should follow the noise)
        noise_path = RESULTS / "fusion_analysis" / "noise.csv"
        if noise_path.exists():
            noise = {r["image"]: r for r in read_csv(noise_path)}
            groups = {"tune": ("tune",), "LOL-v1 test": ("eval15", "holdout"), "LOL-v2 real": ("v2real",),
                      "LOL-v2 synthetic": ("v2syn",), "SICE Part 1": ("sice",)}
            levels = []
            for name, splits_ in groups.items():
                v = [r["noise"] for r in noise.values() if r["split"] in splits_]
                if v:
                    levels.append({"sets": name, "n": len(v), "median": float(np.median(v)),
                                   "q25": float(np.percentile(v, 25)), "q75": float(np.percentile(v, 75))})
            write_csv(d / "noise_levels.csv", levels)
            print("\nnoise of the exposure-normalised input (lowlight.noise), per set")
            print(format_table(["sets", "n", "median", "q25", "q75"],
                               [[r["sets"], r["n"], r["median"], r["q25"], r["q75"]] for r in levels]))
            best = {}
            for r in read_csv(RESULTS / "fusion_analysis" / "curves.csv"):
                k = (r["image"], r["method"])
                if k not in best or r["SSIM"] > best[k]["SSIM"]:
                    best[k] = r
            corr = []
            for m in ("tuned", "N"):
                for name, splits_ in [*groups.items(), ("all", tuple(s for v in groups.values() for s in v))]:
                    images = [i for (i, mm) in best if mm == m and i in noise and noise[i]["split"] in splits_]
                    if len(images) < 3:
                        continue
                    rho, p = st.spearmanr([noise[i]["noise"] for i in images], [best[(i, m)]["t"] for i in images])
                    corr.append({"method": m, "sets": name, "rho": float(rho), "p": float(p), "n": len(images)})
            write_csv(d / "noise_vs_oracle_t.csv", corr)
            print("\nSpearman rho of the per-image best t (max SSIM) with the input's noise level")
            print(format_table(["method", "sets", "rho", "p", "n"],
                               [[r["method"], r["sets"], r["rho"], f"{r['p']:.2g}", r["n"]] for r in corr]))
