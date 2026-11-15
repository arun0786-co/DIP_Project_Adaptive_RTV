"""The pipeline of Sun et al. (2022) in the setting its own figures support
(lowlight.pipeline.PAPER), added after an audit of the reproduction.

The study's baseline reads fig. 2 as a chain, MSRCR of the RTV output. The
paper's figs. 4 to 7, 9 and 10 fit another reading: RTV gives one illumination
map, shared by the three channels, inside MSRCR of the input; the gamma step
leaves the image unchanged; the fitness counts the gradient of every channel.

reproduce_figures  on the paper's ten images, for the study's baseline and for
                   PAPER: tables 3 to 5, the fitness over the weight box against
                   the digitised fig. 7 (both ways of assigning W1 and W2), and
                   its maximum against the 42.0534 of fig. 9; also the paper's
                   Friedman and Wilcoxon statistics recomputed from its tables
paper_pipeline     PAPER with ABC (seed 0) on the LOL test images, all metrics,
                   and paired tests of the command's methods against it"""

import json
from pathlib import Path

import numpy as np
from scipy import stats as st

from experiments.common import RESULTS, Tee, format_table, out_dir, parallel_map, read_csv, write_csv
from experiments.paper_tables import LITERATURE, TABLES
from experiments.stats_tables import holm, paired
from lowlight.data import PAPER_IMAGES, load_pair, splits, write_rgb
from lowlight.fusion import FusionObjective, fuse
from lowlight.metrics.paper import paper_metrics
from lowlight.metrics.suite import HIGHER_IS_BETTER, METRICS, all_metrics
from lowlight.pipeline import PAPER, SunConfig, compensation_layer, default_structure, main_layer, optimise_weights

FIG7 = np.loadtxt(Path(__file__).with_name("paper_fig7.csv"), delimiter=",", comments="#")
FIG9_MAX = 42.0534
GRID = np.round(np.arange(20) * 0.05, 2)
CONFIGS = {"study baseline (chain)": SunConfig(), "figure-supported (PAPER)": PAPER}
TESTED = ("PSNR", "SSIM", "LPIPS", "NIQE", "LOE")


def _figure_job(item):
    image_id, name = item
    cfg = CONFIGS[name]
    low, _ = load_pair(image_id)
    main = main_layer(low, cfg)
    comp = compensation_layer(low, default_structure(low, cfg), cfg)
    objective = FusionObjective(main, comp, cfg.fitness_ag)
    land = np.array([[objective((a, b)) for b in GRID] for a in GRID])  # [w main, w compensation]
    w, best, _ = optimise_weights(main, comp, cfg, seed=0)
    out = fuse(main, comp, w, cfg.correction)
    if name != "study baseline (chain)":
        tag = image_id.replace("/", "_")
        for key, img in (("main", main), ("comp", comp), ("out", out)):
            write_rgb(out_dir("reproduce_figures") / "images" / f"{tag}_{key}.png", img)
    return {"image": image_id, "config": name, "w_main": float(w[0]), "w_comp": float(w[1]), "fitness": best,
            "rmse_w1_main": float(np.sqrt(np.mean((land - FIG7) ** 2))),
            "rmse_w1_comp": float(np.sqrt(np.mean((land.T - FIG7) ** 2))), **paper_metrics(out)}


def paper_statistics():
    """Friedman and Wilcoxon statistics of the paper's tables 6 to 9, recomputed from tables 3 to 5."""
    printed = {"SD": 52.457, "IE": 52.671, "AG": 48.386}
    lines = []
    for m in ("SD", "IE", "AG"):
        cols = [TABLES[m]["original"], TABLES[m]["SSR"], TABLES[m]["MSR"], TABLES[m]["MSRCR"],
                LITERATURE[m]["Zhai"], LITERATURE[m]["Wang"], TABLES[m]["paper"]]
        chi = float(st.friedmanchisquare(*cols).statistic)
        d = np.array(TABLES[m]["paper"]) - np.array(TABLES[m]["SSR"])
        n = d.size
        z = (st.rankdata(np.abs(d))[d > 0].sum() - n * (n + 1) / 4) / np.sqrt(n * (n + 1) * (2 * n + 1) / 24)
        lines.append([m, chi, printed[m], float(z), float(2 * st.norm.sf(abs(z))), float(st.wilcoxon(d).pvalue)])
    return format_table(["metric", "Friedman chi2", "printed", "Wilcoxon Z", "asymptotic p", "exact p"], lines)


def run_figures(workers):
    d = out_dir("reproduce_figures")
    with Tee(d / "log.txt"):
        items = [(i, name) for name in CONFIGS for i in PAPER_IMAGES]
        rows = parallel_map(_figure_job, items, workers, "figures")
        write_csv(d / "per_image.csv", rows)
        summary = []
        for name in CONFIGS:
            sel = [r for r in rows if r["config"] == name]
            row = {"config": name}
            for m in ("SD", "IE", "AG"):
                ours, paper = np.array([r[m] for r in sel]), np.array(TABLES[m]["paper"])
                row[m] = float(ours.mean())
                row[f"{m}_rel_err_pct"] = float(100 * np.mean(np.abs(ours - paper) / paper))
            for key in ("rmse_w1_main", "rmse_w1_comp"):
                best = min(sel, key=lambda r: r[key])
                row[key], row[key + "_image"] = best[key], best["image"]
            row["fitness_min"], row["fitness_max"] = min(r["fitness"] for r in sel), max(r["fitness"] for r in sel)
            row["main_edge"] = sum(r["w_main"] > 0.99 for r in sel)
            row["t_mean"] = float(np.mean([r["w_main"] / (r["w_main"] + r["w_comp"]) for r in sel]))
            summary.append(row)
        write_csv(d / "summary.csv", summary)
        print(f"paper means: SD {np.mean(TABLES['SD']['paper']):.2f}, IE {np.mean(TABLES['IE']['paper']):.3f}, "
              f"AG {np.mean(TABLES['AG']['paper']):.2f}; fig. 9 maximum {FIG9_MAX}")
        print(format_table(["config", "SD", "err %", "IE", "err %", "AG", "err %", "fig7 rmse (W1 main)", "image",
                            "fig7 rmse (W1 comp)", "image", "fitness optimum", "main edge", "mean t"],
                           [[r["config"], r["SD"], r["SD_rel_err_pct"], r["IE"], r["IE_rel_err_pct"], r["AG"],
                             r["AG_rel_err_pct"], r["rmse_w1_main"], r["rmse_w1_main_image"], r["rmse_w1_comp"],
                             r["rmse_w1_comp_image"], f"{r['fitness_min']:.2f} to {r['fitness_max']:.2f}",
                             f"{r['main_edge']}/10", r["t_mean"]] for r in summary], floatfmt="{:.3f}"))
        print("\nthe paper's statistics recomputed from its tables 3 to 5")
        print(paper_statistics())


def _test_job(image_id):
    low, high = load_pair(image_id)
    main = main_layer(low, PAPER)
    comp = compensation_layer(low, default_structure(low, PAPER), PAPER)
    w, best, _ = optimise_weights(main, comp, PAPER, seed=0)
    out = fuse(main, comp, w, PAPER.correction)
    if image_id.startswith("eval15"):
        write_rgb(out_dir("paper_pipeline") / "images" / f"{image_id.replace('/', '_')}.png", out)
    return {"image": image_id, "w_main": float(w[0]), "w_comp": float(w[1]), "fitness": best,
            **all_metrics(out, low, high)}


def _stored():
    """rows of the methods compared with the paper's pipeline, by method and image (LOL test images)."""
    out = {}
    for r in read_csv(RESULTS / "switch" / "per_image.csv"):
        out.setdefault("msrcr-auto", {})[r["image"]] = r
    for r in read_csv(RESULTS / "stage_ablation" / "per_image.csv"):
        if r["method"] == "N" and r["stage"] == "MSRCR":
            out.setdefault("msrcr-n", {})[r["image"]] = r
    for r in read_csv(RESULTS / "other_methods" / "per_image.csv"):
        if r["method"] in ("MSRCR", "LIME", "Zero-DCE", "HE"):
            out.setdefault(r["method"], {})[r["image"]] = r
    for split in ("eval15", "holdout"):
        for r in read_csv(RESULTS / "evaluate" / f"rerun_{split}.csv"):
            if r["method"] == "default" and r["seed"] == 0:
                out.setdefault("study baseline (chain)", {})[r["image"]] = r
    return out


def run(workers):
    d = out_dir("paper_pipeline")
    with Tee(d / "log.txt"):
        s = splits()
        images = s["eval15"] + s["holdout"]
        print(f"paper_pipeline: {len(images)} LOL test images, ABC seed 0, {workers} workers")
        rows = parallel_map(_test_job, images, workers, "paper pipeline")
        write_csv(d / "per_image.csv", rows)
        ours = {r["image"]: r for r in rows}
        stored = _stored()
        means = [{"method": "figure-supported pipeline (PAPER)", **{m: float(np.mean([r[m] for r in rows])) for m in METRICS}}]
        comps = []
        for name, by in stored.items():
            common = [i for i in images if i in by]
            means.append({"method": name, "n": len(common), **{m: float(np.mean([by[i][m] for i in common])) for m in METRICS}})
            block = [{"method": name, "metric": m, "n": len(common),
                      **paired([by[i][m] for i in common], [ours[i][m] for i in common], HIGHER_IS_BETTER[m])}
                     for m in TESTED]
            comps += block
        for row, p in zip(comps, holm([c["p"] for c in comps])):
            row["p_holm"] = float(p)
        write_csv(d / "means.csv", means)
        write_csv(d / "comparisons.csv", comps)
        print(format_table(["method"] + list(METRICS), [[r["method"]] + [r[m] for m in METRICS] for r in means]))
        print("\nmethod minus the figure-supported pipeline, paired over the images (Holm over all rows)")
        print(format_table(["method", "metric", "mean diff", "p (Holm)", "W/T/L"],
                           [[c["method"], c["metric"], f"{c['mean_diff']:+.4f}", f"{c['p_holm']:.2g}",
                             f"{c['wins']}/{c['ties']}/{c['losses']}"] for c in comps]))
        w = np.array([[r["w_main"], r["w_comp"]] for r in rows])
        print(f"\noptimum on the main edge for {int((w[:, 0] > 0.99).sum())} of {len(rows)} images")
        (d / "config.json").write_text(json.dumps(PAPER.__dict__, indent=2) + "\n")


EXTRA_LAMBDAS = (0.05, 0.1, 0.2, 0.4)
EXTRA_SIGMAS = (6.0, 9.0)


def run_grid_extension(workers):
    """the tune-set grid of the repeated study continued past its edge (lambda 0.05, sigma 6); run with
    LOWLIGHT_PIPELINE=paper LOWLIGHT_RESULTS=results_paper, after the baseline stage of that study."""
    from experiments import study
    if study.CFG != PAPER:
        raise SystemExit("set LOWLIGHT_PIPELINE=paper and LOWLIGHT_RESULTS=results_paper")
    d = out_dir("grid_extension")
    with Tee(d / "log.txt"):
        frozen = study._frozen_weights()
        tune = splits()["tune"]
        specs = [{"kind": "fixed", "lam": lam, "sigma": sig, "name": f"fixed_{lam:g}_{sig:g}"}
                 for lam in EXTRA_LAMBDAS for sig in EXTRA_SIGMAS]
        rows = [r for res in parallel_map(study._eval_job, [(i, sp, frozen[i], None) for sp in specs for i in tune],
                                          workers, "grid extension") for r in res]
        write_csv(d / "per_image.csv", rows)
        summary = [{"lam": sp["lam"], "sigma": sp["sigma"],
                    **{m: float(np.mean([r[m] for r in rows if r["method"] == sp["name"]])) for m in METRICS}}
                   for sp in specs]
        write_csv(d / "summary.csv", summary)
        print(format_table(["lambda", "sigma"] + list(METRICS), [[r["lam"], r["sigma"]] + [r[m] for m in METRICS]
                                                                 for r in summary]))

