"""Statistics for the experiments added after the proposal's study: variant E on
the LOL test sets, LOL-v2, the exposure sweep, the reference methods and the
fusion analysis. Same tests as stats_tables (paired Wilcoxon, Holm over the
comparisons of one table cell family, bootstrap 95% interval, win/tie/loss)."""

import json

import numpy as np
from scipy import stats as st

from experiments.common import RESULTS, Tee, format_table, out_dir, read_csv, write_csv
from experiments.stats_tables import holm, paired
from lowlight.color import max_channel
from lowlight.data import load_pair
from lowlight.metrics.suite import HIGHER_IS_BETTER, METRICS

MAIN = ["PSNR", "SSIM", "LPIPS", "NIQE", "LOE"]
# (method, reference) pairs tested in every setting
COMPARISONS = [("E0", "default"), ("E0", "tuned"), ("E", "tuned"), ("EC0", "tuned"), ("EC0", "C0"),
               ("C0", "tuned"), ("tuned", "default")]
V2_EXTRA = [("none", "tuned"), ("default", "tuned")]


def per_image(rows):
    """{method: {image: {metric: mean over seeds}}}."""
    out = {}
    for r in rows:
        out.setdefault(r["method"], {}).setdefault(r["image"], []).append(r)
    return {m: {i: {k: float(np.mean([x[k] for x in v])) for k in METRICS} for i, v in d.items()}
            for m, d in out.items()}


def lol_rows(setting):
    """per-image rows of every method on eval15 + holdout for one ABC setting."""
    if setting == "frozen":
        rows = read_csv(RESULTS / "evaluate" / "frozen_per_image.csv")
        rows += read_csv(RESULTS / "evaluate_exposure" / "frozen_per_image.csv")
    else:
        rows = []
        for stage in ("evaluate", "evaluate_exposure"):
            for split in ("eval15", "holdout"):
                rows += read_csv(RESULTS / stage / f"rerun_{split}.csv")
    for r in rows:
        r["split"] = r["image"].split("/")[0].replace("our485", "holdout")
    return rows


def v2_rows(setting):
    name = "frozen_per_image.csv" if setting == "frozen" else "rerun_per_image.csv"
    return read_csv(RESULTS / "cross_dataset" / name)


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
        others = read_csv(RESULTS / "other_methods" / "per_image.csv")
        for setting, split, source in blocks:
            rows = [r for r in source(setting) if r["split"] == split]
            data = per_image(rows)
            images = sorted(data["tuned"])
            pairs = COMPARISONS + (V2_EXTRA if split.startswith("v2") else [])
            cmp = compare(data, images, pairs)
            for c in cmp:
                c.update(setting=setting, split=split, n=len(images))
            all_cmp += cmp
            ref = per_image([r for r in others if r["split"] == split])
            table = []
            for m in list(ref) + [m for m in ("default", "tuned", "none", "A", "B", "C", "C0", "D", "E0", "E", "EC0")
                                  if m in data]:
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
            for c in compare(data, images, [("E", "tuned"), ("E0", "default"), ("EC0", "C0"), ("EC0", "tuned")],
                             ["SSIM", "LPIPS"]):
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
                for m in ("E", "E0", "EC0"):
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
        stages = read_csv(RESULTS / "stage_ablation" / "per_image.csv")
        short_cmp, rows_txt = [], []
        for split in ("eval15", "holdout", "v2real", "v2syn"):
            data = {}
            for r in stages:
                if r["split"] == split and r["stage"] == "MSRCR" and r["method"] in ("tuned", "E"):
                    data.setdefault(f"MSRCR({r['method']})", {})[r["image"]] = r
            for r in others:
                if r["split"] == split:
                    data.setdefault(r["method"], {})[r["image"]] = r
            source = lol_rows("rerun") if split in ("eval15", "holdout") else v2_rows("rerun")
            pipe = per_image([r for r in source if r["split"] == split])
            data["pipeline(tuned)"] = pipe["tuned"]
            data["pipeline(EC0)"] = pipe["EC0"]
            images = sorted(data["MSRCR(E)"])
            pairs = [("MSRCR(E)", ref) for ref in ("MSRCR(tuned)", "MSRCR", "Zero-DCE", "LIME", "pipeline(tuned)",
                                                    "pipeline(EC0)")]
            for c in compare(data, images, pairs):
                c.update(split=split, n=len(images))
                short_cmp.append(c)
                if c["metric"] in ("SSIM", "LPIPS", "LOE"):
                    rows_txt.append([split, f"{c['method']} - {c['reference']}", c["metric"], cell(c)])
        write_csv(d / "short_pipeline_comparisons.csv", short_cmp)
        print("\npost hoc: MSRCR of the RTV output (the pipeline's first stage) against other outputs "
              "(pipelines: ABC re-run)")
        print(format_table(["set", "comparison", "metric", "result"], rows_txt))

        # fusion: fixed t and oracle t against ABC
        fa = read_csv(RESULTS / "fusion_analysis" / "per_image.csv")
        fixed_t = json.loads((RESULTS / "fusion_analysis" / "selected.json").read_text())["fixed_t"]
        fa_cmp, rows_txt = [], []
        for split in ("eval15", "holdout", "v2real", "v2syn"):
            for m in fixed_t:
                sel = [r for r in fa if r["split"] == split and r["method"] == m]
                data = {}
                for r in sel:
                    data.setdefault(r["rule"], {})[r["image"]] = r
                images = sorted(data["ABC"])
                for rule in ("fixed", "oracle"):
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
