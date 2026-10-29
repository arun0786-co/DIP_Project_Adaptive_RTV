"""Statistics and tables for the evaluate stage.

For each setting (frozen ABC weights, ABC re-run) and split (eval15,
holdout): per-method means, paired comparisons against the default and the
tuned fixed baseline (mean difference with a bootstrap 95% interval, two-sided
Wilcoxon signed-rank test, Holm correction over the methods compared against
the same reference, rank-biserial effect size, win/tie/loss counts), a
Friedman test across all methods, seed variability of the re-run, runtimes,
and which images a variant helps (Spearman correlation of the per-image gain
with simple image descriptors)."""

import json

import numpy as np
from scipy import stats as st

from experiments.common import RESULTS, Tee, format_table, out_dir, read_csv, write_csv
from experiments.study import read_rerun
from lowlight.color import rgb2gray
from lowlight.data import load_pair
from lowlight.metrics.suite import HIGHER_IS_BETTER, METRICS
from lowlight.rtv import variation_ratio

METHODS = ["default", "tuned", "none", "A", "B", "C", "C0", "D"]
VARIANTS = ["A", "B", "C", "C0", "D"]
MAIN_METRICS = ["PSNR", "SSIM", "LPIPS", "NIQE", "LOE"]


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for k, idx in enumerate(order):
        running = max(running, min(1.0, (len(p) - k) * p[idx]))
        adjusted[idx] = running
    return adjusted


def bootstrap_mean_ci(diff, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired(a, b, higher_better):
    """compare method a with reference b over the same images."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    nonzero = diff[diff != 0]
    if nonzero.size == 0:
        p, rbc = 1.0, 0.0
    else:
        p = float(st.wilcoxon(nonzero, alternative="two-sided").pvalue)
        ranks = st.rankdata(np.abs(nonzero))
        rbc = float((ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / ranks.sum())
    better = diff > 0 if higher_better else diff < 0
    worse = diff < 0 if higher_better else diff > 0
    lo, hi = bootstrap_mean_ci(diff)
    return {"mean_diff": float(diff.mean()), "ci_low": lo, "ci_high": hi, "median_diff": float(np.median(diff)),
            "p": p, "rank_biserial": rbc, "wins": int(better.sum()), "ties": int((diff == 0).sum()),
            "losses": int(worse.sum())}


def _per_image_table(rows, split):
    """{method: {image: {metric: value}}}, averaging seeds where present."""
    table = {}
    for r in rows:
        if r["split"] != split:
            continue
        table.setdefault(r["method"], {}).setdefault(r["image"], []).append(r)
    return {m: {i: {k: float(np.mean([x[k] for x in v])) for k in METRICS} for i, v in imgs.items()}
            for m, imgs in table.items()}


def _comparisons(data, images, setting, split):
    out = []
    for ref, others in (("default", ["tuned", "none"] + VARIANTS), ("tuned", ["none"] + VARIANTS)):
        for metric in METRICS:
            block = []
            for m in others:
                a = [data[m][i][metric] for i in images]
                b = [data[ref][i][metric] for i in images]
                block.append({"setting": setting, "split": split, "reference": ref, "method": m, "metric": metric,
                              **paired(a, b, HIGHER_IS_BETTER[metric])})
            for row, padj in zip(block, holm([r["p"] for r in block])):
                row["p_holm"] = float(padj)
            out += block
    return out


def _descriptors(image_id):
    low, high = load_pair(image_id)
    gray = rgb2gray(low).astype(np.float64)
    # Immerkaer (1996) fast noise estimate on the low-light input
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    h, w = gray.shape
    conv = sum(k[a, b] * gray[a:h - 2 + a, b:w - 2 + b] for a in range(3) for b in range(3))
    noise = np.sqrt(np.pi / 2) * np.abs(conv).sum() / (6.0 * (w - 2) * (h - 2))
    texture = float(np.median(variation_ratio(high / 255.0, 2.0)))
    return {"brightness": float(gray.mean()), "noise_sigma": float(noise),
            "texture_ratio_gt": texture}


def run(workers):
    d = out_dir("stats")
    with Tee(d / "log.txt"):
        frozen = read_csv(RESULTS / "evaluate" / "frozen_per_image.csv")
        rerun = read_rerun()
        rerun_splits = sorted({r["split"] for r in rerun})
        inputs = read_csv(RESULTS / "baseline" / "input_metrics.csv")
        chosen = json.loads((RESULTS / "tune_variants" / "selected.json").read_text())
        all_comparisons, means_rows = [], []
        lines = []
        for setting, rows in (("frozen", frozen), ("rerun", rerun)):
            for split in ("eval15", "holdout"):
                if setting == "rerun" and split not in rerun_splits:
                    continue
                data = _per_image_table(rows, split)
                images = sorted(data["default"])
                inp = {r["image"]: r for r in inputs if r["split"] == split}
                table = [["input"] + [float(np.mean([inp[i][m] for i in images])) for m in METRICS]]
                for m in METHODS:
                    vals = [float(np.mean([data[m][i][k] for i in images])) for k in METRICS]
                    table.append([m] + vals)
                    means_rows.append({"setting": setting, "split": split, "method": m,
                                       **dict(zip(METRICS, vals)),
                                       **{f"{k}_sd": float(np.std([data[m][i][k] for i in images], ddof=1))
                                          for k in METRICS}})
                lines.append(f"\n[{setting} weights, {split}, n = {len(images)}] mean per method")
                lines.append(format_table(["method"] + list(METRICS), table))
                comps = _comparisons(data, images, setting, split)
                all_comparisons += comps
                lines.append(f"[{setting}, {split}] paired comparisons, main metrics "
                             "(mean diff [95% CI], Holm p, wins/ties/losses)")
                rows_txt = []
                for c in comps:
                    if c["metric"] in MAIN_METRICS:
                        rows_txt.append([f"{c['method']} - {c['reference']}", c["metric"],
                                         f"{c['mean_diff']:+.4f} [{c['ci_low']:+.4f}, {c['ci_high']:+.4f}]",
                                         f"{c['p_holm']:.3g}", f"{c['wins']}/{c['ties']}/{c['losses']}"])
                lines.append(format_table(["comparison", "metric", "mean diff [CI]", "p (Holm)", "W/T/L"], rows_txt))
                fr = []
                for metric in METRICS:
                    res = st.friedmanchisquare(*[[data[m][i][metric] for i in images] for m in METHODS])
                    fr.append([metric, float(res.statistic), float(res.pvalue)])
                lines.append(f"[{setting}, {split}] Friedman test across {len(METHODS)} methods")
                lines.append(format_table(["metric", "chi2", "p"], fr, floatfmt="{:.4g}"))
        write_csv(d / "means.csv", means_rows)
        write_csv(d / "comparisons.csv", all_comparisons)

        # seed variability of the re-run on eval15
        seed_rows = []
        ev = [r for r in rerun if r["split"] == "eval15"]
        for m in METHODS:
            per_image = {}
            for r in ev:
                if r["method"] == m:
                    per_image.setdefault(r["image"], []).append(r)
            row = {"method": m}
            for k in ["w1", "w2", "fitness"] + MAIN_METRICS:
                row[f"{k}_seed_sd"] = float(np.mean([np.std([x[k] for x in v], ddof=1) for v in per_image.values()]))
            seed_rows.append(row)
        write_csv(d / "seed_variability.csv", seed_rows)
        lines.append("\nABC re-run on eval15: mean over images of the standard deviation across 5 seeds")
        keys = ["w1", "w2", "fitness"] + MAIN_METRICS
        lines.append(format_table(["method"] + keys, [[r["method"]] + [r[f"{k}_seed_sd"] for k in keys]
                                                      for r in seed_rows], floatfmt="{:.2e}"))

        # runtime of the RTV step (from the frozen evaluation, 11 processes sharing the machine)
        rt = [[m, float(np.mean([r["rtv_seconds"] for r in frozen if r["method"] == m]))] for m in METHODS]
        lines.append("\nRTV step, seconds per image (mean, measured under 11 parallel workers; see runtime "
                     "experiment for single-process timings)")
        lines.append(format_table(["method", "seconds"], rt, floatfmt="{:.1f}"))

        # where does each variant help: Spearman correlation of the per-image SSIM gain over tuned
        # with descriptors of the image (eval15 + holdout, frozen weights)
        images = sorted({r["image"] for r in frozen})
        desc = {i: _descriptors(i) for i in images}
        write_csv(d / "image_descriptors.csv", [{"image": i, **v} for i, v in desc.items()])
        per = {}
        for r in frozen:
            per.setdefault(r["method"], {})[r["image"]] = r
        corr_rows = []
        for m in VARIANTS:
            for metric in ("SSIM", "PSNR", "LPIPS"):
                gain = np.array([per[m][i][metric] - per["tuned"][i][metric] for i in images])
                for key in ("brightness", "noise_sigma", "texture_ratio_gt"):
                    rho, p = st.spearmanr(gain, [desc[i][key] for i in images])
                    corr_rows.append({"method": m, "metric": metric, "descriptor": key, "spearman_rho": float(rho),
                                      "p": float(p), "n": len(images)})
        write_csv(d / "gain_vs_descriptors.csv", corr_rows)
        lines.append("\nper-image gain over the tuned baseline vs image descriptors (frozen, n = "
                     f"{len(images)}): Spearman rho (p)")
        rows_txt = []
        for m in VARIANTS:
            for metric in ("SSIM", "PSNR", "LPIPS"):
                cells = [f"{r['spearman_rho']:+.2f} ({r['p']:.2g})" for r in corr_rows
                         if r["method"] == m and r["metric"] == metric]
                rows_txt.append([m, metric] + cells)
        lines.append(format_table(["method", "metric", "brightness", "noise sigma", "texture (GT)"], rows_txt))
        lines.append("\nmethods:")
        lines += [f"  {k}: {json.dumps(v)}" for k, v in chosen.items()]
        text = "\n".join(lines)
        (d / "summary.txt").write_text(text + "\n")
        print(text)
