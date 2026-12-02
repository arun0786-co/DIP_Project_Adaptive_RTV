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
                   and paired tests of the command's methods against it

The proposal's study and its extensions repeated on PAPER use the ordinary
stages with LOWLIGHT_PIPELINE=paper LOWLIGHT_RESULTS=results/results_paper. Three
stages here belong to that repeat: paper_grid_extension, paper_sice2_baselines
and paper_extension_summary."""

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
    LOWLIGHT_PIPELINE=paper LOWLIGHT_RESULTS=results/results_paper, after the baseline stage of that study."""
    from experiments import study
    if study.CFG != PAPER:
        raise SystemExit("set LOWLIGHT_PIPELINE=paper and LOWLIGHT_RESULTS=results/results_paper")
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


def _sice2_baseline_job(item):
    from experiments import sice2
    image_id, chosen, base = item
    low, high = load_pair(image_id)
    return [{**base, "method": name, **all_metrics(out, low, high)}
            for name, out in sice2._pipelines(low, chosen, sice2.BASELINES).items()]


def run_sice2_baselines(workers):
    """the default and tuned fixed RTV on the repeated study's setting for the SICE Part 2 shots. A sice2_abc
    run made before experiments.sice2 built these two on CFG holds the command's outputs (the study's own
    setting) under their names; this stage replaces those rows. Same environment as paper_grid_extension."""
    from experiments import sice2, study
    from experiments.exposure import selected_methods
    if study.CFG != PAPER:
        raise SystemExit("set LOWLIGHT_PIPELINE=paper and LOWLIGHT_RESULTS=results/results_paper")
    d = out_dir("sice2")
    with Tee(d / "log_baselines.txt"):
        chosen = selected_methods()
        names = [n for n, _ in sice2.BASELINES]
        old = sice2._read_phase(d / "per_image_abc.csv")
        keep = [r for r in old if r["method"] not in names]
        base = {r["image"]: {k: v for k, v in r.items() if k != "method" and k not in METRICS} for r in keep}
        print(f"sice2 baselines on the figure-supported setting: {len(base)} shots, {workers} workers")
        new = [r for res in parallel_map(_sice2_baseline_job, [(i, chosen, b) for i, b in base.items()], workers,
                                         "sice2 baselines") for r in res]
        cols = list(old[0])
        rows = [{k: r[k] for k in cols} for r in new + keep]
        write_csv(d / "per_image_abc.csv", rows)
        write_csv(d / "per_image.csv", rows)
        print(format_table(["method"] + list(METRICS),
                           [[m] + [float(np.mean([r[k] for r in rows if r["method"] == m])) for k in METRICS]
                            for m in sice2.ABC_OUTPUTS]))


EDGE_LAMBDAS = {"fixed": (0.8, 1.6, 3.2), "E": (0.4, 0.8, 1.6, 3.2), "N": (0.4, 0.8, 1.6, 3.2)}


def run_grid_edge(workers):
    """the repeated study's tune-set grids continued past their largest lambda for the fixed RTV, E and N
    (each family's sigma kept), then the best setting of each family on the 115 LOL test images with ABC
    re-run (seed 0), against the tuned fixed RTV of the study. Post hoc. Same environment as
    paper_grid_extension, after it and after tune_exposure, tune_noise and evaluate."""
    from experiments import stats_extension as se, study
    from experiments.exposure import selected_methods
    if study.CFG != PAPER:
        raise SystemExit("set LOWLIGHT_PIPELINE=paper and LOWLIGHT_RESULTS=results/results_paper")
    d = out_dir("grid_edge")
    with Tee(d / "log.txt"):
        chosen = selected_methods()
        frozen = study._frozen_weights()
        s = splits()
        base = {"fixed": chosen["tuned"], "E": chosen["E"], "N": chosen["N"]}
        specs = [{**base[f], "lam": lam, "name": f"{f}_{lam:g}"} for f, lams in EDGE_LAMBDAS.items() for lam in lams]
        rows = [r for res in parallel_map(study._eval_job, [(i, sp, frozen[i], None) for sp in specs for i in s["tune"]],
                                          workers, "edge, tune") for r in res]
        write_csv(d / "tune_per_image.csv", rows)
        tune = [{"family": sp["name"].split("_")[0], "lam": sp["lam"], "sigma": sp["sigma"],
                 **{m: float(np.mean([r[m] for r in rows if r["method"] == sp["name"]])) for m in METRICS}}
                for sp in specs]
        # the settings already measured on the tune set
        tune += [{"family": "fixed", "lam": r["lam"], "sigma": r["sigma"], **{m: r[m] for m in METRICS}}
                 for r in read_csv(RESULTS / "grid_extension" / "summary.csv") if r["sigma"] == base["fixed"]["sigma"]]
        for f, stage, name in (("E", "tune_exposure", f"E_{base['E']['lam']:g}_{base['E']['sigma']:g}"),
                               ("N", "tune_noise", "N_1")):
            sel = [r for r in read_csv(RESULTS / stage / "per_image.csv") if r["method"] == name]
            tune.append({"family": f, "lam": base[f]["lam"], "sigma": base[f]["sigma"],
                         **{m: float(np.mean([r[m] for r in sel])) for m in METRICS}})
        tune.sort(key=lambda r: (r["family"], r["lam"]))
        write_csv(d / "tune_summary.csv", tune)
        print(format_table(["family", "lambda", "sigma", "SSIM", "LPIPS", "LOE"],
                           [[r["family"], r["lam"], r["sigma"], r["SSIM"], r["LPIPS"], r["LOE"]] for r in tune]))
        best = {f: max((r for r in tune if r["family"] == f), key=lambda r: r["SSIM"]) for f in EDGE_LAMBDAS}
        picked = {f"{f}*": {**base[f], "lam": best[f]["lam"]} for f in EDGE_LAMBDAS}
        (d / "selected.json").write_text(json.dumps(picked, indent=2) + "\n")
        print("selected (max mean SSIM on tune):", {k: v["lam"] for k, v in picked.items()})

        test = s["eval15"] + s["holdout"]
        jobs = [(i, {**sp, "name": k}, frozen[i], {k: f"edge_{k[:-1]}"}) for k, sp in picked.items() for i in test]
        parallel_map(study._eval_job, jobs, workers, "edge, test layers")
        rerun = parallel_map(study._rerun_job, [(i, f"edge_{k[:-1]}", 0) for k in picked for i in test], workers,
                             "edge, test ABC")
        for r in rerun:
            r["method"] = r["method"].replace("edge_", "") + "*"
        write_csv(d / "rerun_per_image.csv", rerun)
        data = se.per_image(rerun)
        data["tuned"] = se.per_image([r for sp in ("eval15", "holdout")
                                      for r in read_csv(RESULTS / "evaluate" / f"rerun_{sp}.csv")
                                      if r["method"] == "tuned" and r["seed"] == 0])["tuned"]
        means = [{"method": m, "n": len(test), **{k: float(np.mean([data[m][i][k] for i in test])) for k in METRICS}}
                 for m in ("tuned", *picked)]
        write_csv(d / "means.csv", means)
        cmp = se.compare(data, test, [("fixed*", "tuned"), ("E*", "fixed*"), ("N*", "fixed*")],
                         ("SSIM", "LPIPS", "LOE"))
        write_csv(d / "comparisons.csv", cmp)
        print(format_table(["method", "n"] + list(METRICS), [[r["method"], r["n"]] + [r[k] for k in METRICS] for r in means]))
        print(format_table(["comparison", "metric", "mean diff [95% CI], Holm p, wins/ties/losses"],
                           [[f"{c['method']} - {c['reference']}", c["metric"], se.cell(c)] for c in cmp]))


FIRST_METHODS = ("default", "tuned", "E", "N")


def _first_stage_job(item):
    from lowlight.pipeline import first_stage
    from lowlight.variants import normalised_noise_std, structure
    image_id, chosen = item
    low, high = load_pair(image_id)
    noise = normalised_noise_std(low / 255.0)
    return [{"image": image_id, "set": image_id.split("/")[0], "method": m, "noise": noise,
             **all_metrics(first_stage(low, structure(low, chosen[m]), PAPER), low, high)} for m in FIRST_METHODS]


def run_first_stage(workers):
    """the first stage of the figure-supported pipeline (MSRCR of the input with RTV's shared illumination
    map) on the SICE shots, for the paper's, the tuned, E's and N's RTV; stage_ablation has the LOL sets. The
    sice stage run before experiments.sice followed the active setting stored MSRCR of the RTV output under
    "MSRCR stage"; those rows of results/results_paper/sice/per_image.csv are replaced."""
    from experiments import study
    from experiments.exposure import selected_methods
    if study.CFG != PAPER:
        raise SystemExit("set LOWLIGHT_PIPELINE=paper and LOWLIGHT_RESULTS=results/results_paper")
    d = out_dir("first_stage")
    with Tee(d / "log.txt"):
        chosen = selected_methods()
        shots = json.loads((RESULTS / "sice" / "shots.json").read_text()) + \
            json.loads((RESULTS / "sice2" / "shots.json").read_text())
        rows = [r for res in parallel_map(_first_stage_job, [(i, chosen) for i in shots], workers, "first stage")
                for r in res]
        write_csv(d / "per_image.csv", rows)
        new = {(r["image"], r["method"]): r for r in rows}
        part1 = read_csv(RESULTS / "sice" / "per_image.csv")
        for r in part1:
            if r["output"] == "MSRCR stage":
                r.update({k: new[(r["image"], r["method"])][k] for k in METRICS})
            for k in ("rank", "shots_in_scene"):
                r[k] = int(r[k])
        write_csv(RESULTS / "sice" / "per_image.csv", part1)
        print(format_table(["set", "method"] + list(METRICS),
                           [[s, m] + [float(np.mean([r[k] for r in rows if r["set"] == s and r["method"] == m]))
                                      for k in METRICS] for s in ("sice", "sice2") for m in FIRST_METHODS]))


def run_first_stage_summary(workers):
    """the first stage of the figure-supported pipeline against plain MSRCR and against the whole pipeline on
    every test collection, and the fifth amendment's switch applied to it: the first stage with the RTV setting
    that has the largest tune SSIM, or MSRCR of the input when the noise estimate is below the study's
    threshold (reused, not chosen again). After stage_ablation, stage_ablation_tune and paper_first_stage."""
    from experiments import stats_extension as se, study
    from lowlight.variants import skips_rtv
    if study.CFG != PAPER:
        raise SystemExit("set LOWLIGHT_PIPELINE=paper and LOWLIGHT_RESULTS=results/results_paper")
    main = Path(__file__).resolve().parents[2] / "results"  # pipeline-independent rows of the main study
    d = out_dir("first_stage")
    with Tee(d / "log_summary.txt"):
        tune = [r for r in read_csv(RESULTS / "stage_ablation" / "tune_per_image.csv") if r["stage"] == "MSRCR"]
        tune_ssim = {m: float(np.mean([r["SSIM"] for r in tune if r["method"] == m])) for m in FIRST_METHODS}
        best = max(tune_ssim, key=tune_ssim.get)
        tau = json.loads((main / "switch" / "selected.json").read_text())["tau"]
        print("first stage, tune SSIM: " + ", ".join(f"{m} {v:.4f}" for m, v in tune_ssim.items()) + f"; best: {best}")
        noise = {r["image"]: r["noise"] for r in read_csv(main / "switch" / "per_image.csv")}
        data = {}

        def add(name, rows):
            for r in rows:
                data.setdefault(name, {})[r["image"]] = r
        stages = [r for r in read_csv(RESULTS / "stage_ablation" / "per_image.csv") if r["stage"] == "MSRCR"]
        stages += read_csv(d / "per_image.csv")
        for m in FIRST_METHODS:
            add(f"first stage, {m}", [r for r in stages if r["method"] == m])
        add("MSRCR", [r for r in read_csv(main / "other_methods" / "per_image.csv") if r["method"] == "MSRCR"])
        add("MSRCR", [r for r in read_csv(main / "sice" / "per_image.csv")
                      if r["output"] == "reference" and r["method"] == "MSRCR"])
        add("MSRCR", [r for r in read_csv(main / "sice2" / "per_image.csv") if r["method"] == "msrcr"])
        add("pipeline, tuned", [r for sp in ("eval15", "holdout") for r in read_csv(RESULTS / "evaluate" / f"rerun_{sp}.csv")
                                if r["method"] == "tuned" and r["seed"] == 0])
        add("pipeline, tuned", [r for r in read_csv(RESULTS / "cross_dataset" / "rerun_per_image.csv") if r["method"] == "tuned"])
        add("pipeline, tuned", [r for r in read_csv(RESULTS / "sice" / "per_image.csv")
                                if r["output"] == "pipeline" and r["method"] == "tuned"])
        add("pipeline, tuned", [r for r in read_csv(RESULTS / "sice2" / "per_image_abc.csv") if r["method"] == "sun2022-tuned"])
        first = f"first stage, {best}"
        data["switch"] = {i: data["MSRCR"][i] if skips_rtv(noise[i], tau) else r for i, r in data[first].items()}
        sets = {"lol": ("eval15", "our485"), "v2real": ("v2real",), "v2syn": ("v2syn",), "sice": ("sice",),
                "sice2": ("sice2",)}
        names = [f"first stage, {m}" for m in FIRST_METHODS] + ["MSRCR", "switch", "pipeline, tuned"]
        means, tests = [], []
        for key, prefixes in sets.items():
            images = sorted(i for i in data[first] if i.split("/")[0] in prefixes)
            if any(set(images) - set(data[n]) for n in names):
                raise RuntimeError(f"{key}: methods were scored on different images")
            skipped = sum(skips_rtv(noise[i], tau) for i in images)
            means += [{"set": key, "method": n, "n": len(images), "to_MSRCR": skipped if n == "switch" else "",
                       **{k: float(np.mean([data[n][i][k] for i in images])) for k in METRICS}} for n in names]
            pairs = [(first, "pipeline, tuned"), (first, "MSRCR"), ("switch", first), ("switch", "MSRCR")]
            tests += [{"set": key, "n": len(images), **c} for c in se.compare(data, images, pairs, SUMMARY_METRICS)]
        write_csv(d / "means.csv", means)
        write_csv(d / "comparisons.csv", tests)
        (d / "selected.json").write_text(json.dumps({"first_stage": best, "tune_SSIM": tune_ssim, "tau": tau,
                                                     "tau_from": "results/switch/selected.json"}, indent=2) + "\n")
        print(format_table(["set", "method", "n", "to MSRCR", "PSNR", "SSIM", "LPIPS", "LOE"],
                           [[r["set"], r["method"], r["n"], r["to_MSRCR"], r["PSNR"], r["SSIM"], r["LPIPS"], r["LOE"]]
                            for r in means]))
        print(format_table(["set", "comparison", "metric", "mean diff [95% CI], Holm p, wins/ties/losses"],
                           [[c["set"], f"{c['method']} - {c['reference']}", c["metric"], se.cell(c)] for c in tests]))


SICE2_ABC = {"default": "sun2022", "tuned": "sun2022-tuned", "E": "pipeline E (ABC)", "N": "pipeline N (ABC)"}


def _sice2_fusion_job(item):
    """one SICE Part 2 shot: the SSIM(t) curve of each method's two layers, and every metric at the fixed,
    the noise-aware and the oracle t."""
    from experiments.fusion_analysis import T_GRID, blend
    from lowlight.fusion import noise_aware_ratio
    from lowlight.metrics.fullref import ssim
    from lowlight.variants import structure
    image_id, chosen, fixed, rules, s_ref, noise = item
    low, high = load_pair(image_id)
    main = main_layer(low, PAPER)
    curves, rows = [], []
    for m in SICE2_ABC:
        comp = compensation_layer(low, structure(low, chosen[m]), PAPER)
        outs = {t: blend(main, comp, t) for t in T_GRID}
        curve = {t: ssim(high, o) for t, o in outs.items()}
        curves += [{"image": image_id, "method": m, "t": t, "SSIM": v} for t, v in curve.items()]
        ts = {"fixed": fixed[m], "noise": noise_aware_ratio(noise, rules[m]["a"], rules[m]["b"], s_ref),
              "oracle": max(curve, key=curve.get)}
        scored = {}
        for rule, t in ts.items():
            if t not in scored:
                scored[t] = all_metrics(outs[t], low, high)
            rows.append({"image": image_id, "split": "sice2", "method": m, "rule": rule, "t": t, "noise": noise,
                         **scored[t]})
    return curves, rows


def run_sice2_fusion(workers):
    """the fusion analysis of fusion_analysis and fusion_noise_rule on the 767 SICE Part 2 shots, for the four
    methods with an ABC output there: the fixed t and the noise-aware rule chosen on the tune set (read, not
    chosen again), the per-image oracle t, and the ABC outputs of sice2_abc. Same environment as
    paper_grid_extension, after fusion_analysis, fusion_noise_rule and paper_sice2_baselines."""
    from experiments import study
    from experiments.exposure import selected_methods
    from experiments.stats_tables import holm, paired
    from experiments.stats_extension import MAIN
    if study.CFG != PAPER:
        raise SystemExit("set LOWLIGHT_PIPELINE=paper and LOWLIGHT_RESULTS=results/results_paper")
    d = out_dir("sice2_fusion")
    with Tee(d / "log.txt"):
        chosen = selected_methods()
        fixed = json.loads((RESULTS / "fusion_analysis" / "selected.json").read_text())["fixed_t"]
        rule = json.loads((RESULTS / "fusion_analysis" / "noise_rule.json").read_text())
        abc = [r for r in read_csv(RESULTS / "sice2" / "per_image_abc.csv") if r["method"] in SICE2_ABC.values()]
        noise = {r["image"]: r["noise"] for r in abc}
        shots = sorted(noise)
        print(f"sice2 fusion: {len(shots)} shots, methods {list(SICE2_ABC)}, fixed t "
              + ", ".join(f"{m} {fixed[m]:.2f}" for m in SICE2_ABC) + f", {workers} workers")
        res = parallel_map(_sice2_fusion_job, [(i, chosen, fixed, rule["rules"], rule["s_ref"], noise[i]) for i in shots],
                           workers, "sice2 fusion")
        curves = [r for c, _ in res for r in c]
        rows = [r for _, x in res for r in x]
        back = {v: k for k, v in SICE2_ABC.items()}
        rows += [{"image": r["image"], "split": "sice2", "method": back[r["method"]], "rule": "ABC", "t": float("nan"),
                  "noise": r["noise"], **{k: r[k] for k in METRICS}} for r in abc]
        write_csv(d / "curves.csv", curves)
        write_csv(d / "per_image.csv", rows)
        data = {}
        for r in rows:
            data.setdefault((r["method"], r["rule"]), {})[r["image"]] = r
        means = [{"method": m, "rule": rl, "n": len(shots),
                  "t": float(np.mean([data[(m, rl)][i]["t"] for i in shots])) if rl != "ABC" else "",
                  **{k: float(np.mean([data[(m, rl)][i][k] for i in shots])) for k in METRICS}}
                 for m in SICE2_ABC for rl in ("ABC", "fixed", "noise", "oracle")]
        write_csv(d / "means.csv", means)
        cmp = []
        for m in SICE2_ABC:  # as in stats_extension: Holm over the metrics of one rule against ABC
            for rl in ("fixed", "noise", "oracle"):
                block = [{"split": "sice2", "method": m, "rule": rl, "metric": k, "n": len(shots),
                          **paired([data[(m, rl)][i][k] for i in shots], [data[(m, "ABC")][i][k] for i in shots],
                                   HIGHER_IS_BETTER[k])} for k in MAIN]
                for row, p in zip(block, holm([r["p"] for r in block])):
                    row["p_holm"] = float(p)
                cmp += block
        write_csv(d / "comparisons.csv", cmp)
        print(format_table(["method", "rule", "mean t", "PSNR", "SSIM", "LPIPS", "LOE"],
                           [[r["method"], r["rule"], r["t"], r["PSNR"], r["SSIM"], r["LPIPS"], r["LOE"]] for r in means]))
        print(format_table(["method", "comparison", "metric", "mean diff [95% CI], Holm p, wins/ties/losses"],
                           [[c["method"], f"{c['rule']} - ABC", c["metric"],
                             f"{c['mean_diff']:+.4f} [{c['ci_low']:+.4f}, {c['ci_high']:+.4f}] p={c['p_holm']:.2g} "
                             f"{c['wins']}/{c['ties']}/{c['losses']}"]
                            for c in cmp if c["metric"] in ("SSIM", "LPIPS", "LOE")]))


SUMMARY_PAIRS = [("E", "tuned"), ("N", "tuned"), ("tuned", "default")]
SUMMARY_METRICS = ("SSIM", "LPIPS", "LOE")


def run_extension_summary(workers):
    """the extensions (E, EC0, N, NC0, C0) on the repeated study's setting, every test collection in one table:
    means and paired differences to the tuned fixed RTV with ABC re-run per method. The LOL and LOL-v2 rows are
    copied from stats_extension; the two SICE parts are tested here (Holm over SUMMARY_PAIRS, per metric)."""
    from experiments import sice2, stats_extension as se, study
    if study.CFG != PAPER:
        raise SystemExit("set LOWLIGHT_PIPELINE=paper and LOWLIGHT_RESULTS=results/results_paper")
    d = out_dir("extension_summary")
    with Tee(d / "log.txt"):
        means = [{"set": r["split"], "method": r["method"], "n": int(r["n"]), **{k: r[k] for k in SUMMARY_METRICS}}
                 for r in read_csv(RESULTS / "stats_extension" / "means.csv")
                 if r["setting"] == "rerun" and r["method"] in ("default", "tuned", "C0", "E", "EC0", "N", "NC0")]
        tests = [{"set": r["split"], **{k: r[k] for k in ("method", "reference", "metric", "mean_diff", "ci_low",
                                                         "ci_high", "p_holm", "wins", "ties", "losses")}}
                 for r in read_csv(RESULTS / "stats_extension" / "comparisons.csv")
                 if r["setting"] == "rerun" and r["metric"] in SUMMARY_METRICS
                 and (r["reference"] == "tuned" or (r["method"], r["reference"]) == ("tuned", "default"))]
        part1 = {}
        for r in read_csv(RESULTS / "sice" / "per_image.csv"):
            if r["output"] == "pipeline":
                part1.setdefault(r["method"], {})[r["image"]] = r
        names = {name: key for name, key in sice2.BASELINES + sice2.ADAPTIVE}
        part2 = {}
        for r in read_csv(RESULTS / "sice2" / "per_image_abc.csv"):
            part2.setdefault(names[r["method"]], {})[r["image"]] = r
        for name, data in (("sice", part1), ("sice2", part2)):
            images = sorted(data["tuned"])
            means += [{"set": name, "method": m, "n": len(images),
                       **{k: float(np.mean([data[m][i][k] for i in images])) for k in SUMMARY_METRICS}}
                      for m in ("default", "tuned", "E", "N")]
            tests += [{"set": name, **{k: c[k] for k in ("method", "reference", "metric", "mean_diff", "ci_low",
                                                        "ci_high", "p_holm", "wins", "ties", "losses")}}
                      for c in se.compare(data, images, SUMMARY_PAIRS, SUMMARY_METRICS)]
        write_csv(d / "means.csv", means)
        write_csv(d / "comparisons.csv", tests)
        print(format_table(["set", "method", "n"] + list(SUMMARY_METRICS),
                           [[r["set"], r["method"], r["n"]] + [r[k] for k in SUMMARY_METRICS] for r in means]))
        print(format_table(["set", "comparison", "metric", "mean diff [95% CI], Holm p, wins/ties/losses"],
                           [[c["set"], f"{c['method']} - {c['reference']}", c["metric"], se.cell(c)] for c in tests]))


# ---------------------------------------------------------------- panels of the paper's figures

FIGURE_DIR = Path(__file__).resolve().parents[2] / "papers" / "sun2022_core" / "figures"
VASE = "our485/59"  # the image of the paper's figs. 4 and 6, third column of fig. 5


def _figure(name):
    from PIL import Image
    return np.asarray(Image.open(FIGURE_DIR / f"{name}.png").convert("RGB")).astype(np.float64)


def _resized(img, w, h):
    from PIL import Image
    return np.asarray(Image.fromarray(img).resize((w, h), Image.Resampling.LANCZOS)).astype(np.float64)


def _register(fig, ours, x_nom, y_nom, widths, reach=6, margin=6):
    """(x0, y0, w, h) of the panel showing `ours`: the box with the smallest mean absolute difference."""
    best = None
    for w in widths:
        h = int(round(w * ours.shape[0] / ours.shape[1]))
        o = _resized(ours, w, h)[margin:-margin, margin:-margin]
        for x0 in range(max(0, x_nom - reach), x_nom + reach + 1):
            for y0 in range(max(0, y_nom - reach), y_nom + reach + 1):
                if y0 + h > fig.shape[0] or x0 + w > fig.shape[1]:
                    continue
                diff = float(np.abs(fig[y0 + margin:y0 + h - margin, x0 + margin:x0 + w - margin] - o).mean())
                if best is None or diff < best[0]:
                    best = (diff, x0, y0, w, h)
    return best[1:]


def _tone(fig, box, ours, margin=8):
    """mean absolute difference between a panel and our image after a Gaussian blur of sigma 3 (grain and
    JPEG noise do not count)."""
    from lowlight.filters import gaussian_blur
    x0, y0, w, h = box
    a, b = fig[y0:y0 + h, x0:x0 + w], _resized(ours, w, h)
    return float(np.abs(gaussian_blur(a, 3.0) - gaussian_blur(b, 3.0))[margin:-margin, margin:-margin].mean())


def run_panels(workers):
    """our images against the registered panels of the paper's figs. 4, 5, 6 and 10."""
    from lowlight.enhance_ops import bilateral_filter, bilateral_gamma, equalize_rgb
    from lowlight.fusion import ratio_weights
    from lowlight.metrics.fullref import ssim
    from lowlight.color import to_uint8
    from lowlight.retinex import msrcr, msrcr_rtv
    if not (FIGURE_DIR / "fig10.png").exists():
        raise SystemExit(f"{FIGURE_DIR} is missing: extract figs. 4, 5, 6, 7 and 10 of Sun et al. (2022) there as fig4.png ... fig10.png")
    d = out_dir("reproduce_panels")
    with Tee(d / "log.txt"):
        rows = []
        low, _ = load_pair(VASE)
        structure = default_structure(low)
        he_low = equalize_rgb(low)

        fig5 = _figure("fig5")  # five columns, Gaussian surround above the RTV output
        w5 = (fig5.shape[1] - 6) / 5
        box = _register(fig5, to_uint8(255 * structure), int(3 + 2 * w5), 289, range(386, 394))
        x0, y0, w, h = box
        rows.append({"figure": "5, RTV panel", "candidate": "RTV lambda 0.01, sigma 3", "tone": _tone(fig5, box, to_uint8(255 * structure)),
                     "ssim": ssim(fig5[y0:y0 + h, x0:x0 + w], _resized(to_uint8(255 * structure), w, h))})

        fig4 = _figure("fig4")  # input, HE, WGIF
        a = _register(fig4, low, 2, 46, range(532, 540))
        b = _register(fig4, he_low, 597, 46, range(a[2], a[2] + 1))
        rows.append({"figure": "4, input", "candidate": "input", "tone": _tone(fig4, a, low)})
        rows.append({"figure": "4, HE", "candidate": "HE per channel", "tone": _tone(fig4, b, he_low)})
        c = (b[0] + (b[0] - a[0]), b[1], b[2], b[3])
        for name, cfg in CONFIGS.items():
            rows.append({"figure": "4, WGIF", "candidate": f"main layer, {name}", "tone": _tone(fig4, c, main_layer(low, cfg))})

        fig6 = _figure("fig6")  # input, MSRCR, HE, gamma, bilateral filter
        a = _register(fig6, low, 4, 45, range(386, 394))
        pitch = (fig6.shape[1] - 6) / 5
        boxes = {k: (int(round(a[0] + n * pitch)), a[1], a[2], a[3]) for n, k in enumerate("ABCDE")}
        rows.append({"figure": "6, input", "candidate": "input", "tone": _tone(fig6, boxes["A"], low)})
        first = {"chain: MSRCR of the RTV output": msrcr(to_uint8(255 * structure)),
                 "RTV as illumination, per channel": msrcr_rtv(low, structure),
                 "RTV as illumination, shared map": msrcr_rtv(low, structure, shared=True),
                 "MSRCR of the input, no RTV": msrcr(low)}
        for name, img in first.items():
            he = equalize_rgb(img)
            rows.append({"figure": "6, MSRCR", "candidate": name, "tone": _tone(fig6, boxes["B"], img)})
            rows.append({"figure": "6, HE", "candidate": name, "tone": _tone(fig6, boxes["C"], he)})
        he = equalize_rgb(first["RTV as illumination, shared map"])
        for name, img in (("no gamma step", he), ("gamma as printed", bilateral_gamma(he, 1.0)),
                          ("gamma, flipped exponent", bilateral_gamma(he, -1.0))):
            rows.append({"figure": "6, gamma", "candidate": name, "tone": _tone(fig6, boxes["D"], img)})
        for sigma in (75.0, 200.0):
            rows.append({"figure": "6, bilateral filter", "candidate": f"shared map, no gamma, sigma {sigma:g}",
                         "tone": _tone(fig6, boxes["E"], bilateral_filter(he, 9, sigma, sigma))})
        rows.append({"figure": "6, bilateral filter", "candidate": "compensation layer, study baseline (chain)",
                     "tone": _tone(fig6, boxes["E"], compensation_layer(low, structure, SunConfig()))})

        fig10 = _figure("fig10")  # ten rows; columns: input, SSR, MSR, MSRCR, Zhai, Wang, the paper's method
        cols, tops = [73, 339, 603, 868, 1133, 1398, 1663], [43, 255, 466, 678, 889, 1101, 1313, 1525, 1735, 1948]
        per = {}
        for k, image_id in enumerate(PAPER_IMAGES):
            low, _ = load_pair(image_id)
            a = _register(fig10, low, cols[0], tops[k], range(256, 266))
            dbox = _register(fig10, msrcr(low), cols[3], tops[k], range(a[2], a[2] + 1))
            g = (int(round(a[0] + 2 * (dbox[0] - a[0]))), int(round((a[1] + dbox[1]) / 2)), a[2], a[3])
            per.setdefault("input (column A)", []).append(_tone(fig10, a, low))
            per.setdefault("MSRCR (column D), an exact method", []).append(_tone(fig10, dbox, msrcr(low)))
            for name, cfg in CONFIGS.items():
                main = main_layer(low, cfg)
                comp = compensation_layer(low, default_structure(low, cfg), cfg)
                w, _, _ = optimise_weights(main, comp, cfg, seed=0)
                per.setdefault(f"output, {name}", []).append(_tone(fig10, g, fuse(main, comp, w, cfg.correction)))
                if cfg == PAPER:
                    for t in (0.3, 0.5, 0.7, 0.9):
                        per.setdefault(f"figure-supported layers, fixed t = {t}", []).append(
                            _tone(fig10, g, fuse(main, comp, ratio_weights(t), cfg.correction)))
            print(f"  fig. 10 row {k} done", flush=True)
        for name, v in per.items():
            rows.append({"figure": "10, ten images", "candidate": name, "tone": float(np.mean(v)), "tone_min": min(v),
                         "tone_max": max(v)})
        write_csv(d / "summary.csv", rows)
        print(format_table(["figure", "candidate", "tone difference"], [[r["figure"], r["candidate"], r["tone"]] for r in rows],
                           floatfmt="{:.2f}"))



# ---------------------------------------------------------------- why our AG is above table 5

# main-layer smoothing (WGIF radius, lambda) tried against table 5's AG; the first is PAPER's
WGIF_SETTINGS = ((16, 1 / 128), (16, 1 / 32), (16, 1 / 8), (4, 1 / 8), (4, 1 / 4), (4, 1 / 2), (2, 1 / 2))


def _gradient(img):
    """the per-pixel term of AG, mean over the channels."""
    x = np.asarray(img, dtype=np.float64)
    gy, gx = np.gradient(x, axis=(0, 1))
    return np.sqrt((gx * gx + gy * gy) / 2.0).mean(axis=2)


def _panel_ag(fig, box, margin=8):
    x0, y0, w, h = box
    return paper_metrics(fig[y0 + margin:y0 + h - margin, x0 + margin:x0 + w - margin])["AG"]


def _our_ag(img, box, margin=8):
    return paper_metrics(_resized(img, box[2], box[3])[margin:-margin, margin:-margin])["AG"]


def _sharpness_job(image_id):
    """one of the paper's ten images: where the gradient of PAPER's output sits, the main-layer smoothing
    sweep (fitness landscapes without and with AG, so that the AG weight can be refitted to fig. 7), and
    AG of the printed fig. 10 panels against ours at the panels' size."""
    from lowlight.enhance_ops import equalize_rgb
    from lowlight.filters import gaussian_blur
    from lowlight.color import to_uint8
    from lowlight.guided import wgif_rgb
    from lowlight.retinex import msrcr, ssr_log
    from experiments.reproduce import _stretch
    k = PAPER_IMAGES.index(image_id)
    low, high = load_pair(image_id)
    he = equalize_rgb(low)
    main = main_layer(low, PAPER)
    comp = compensation_layer(low, default_structure(low, PAPER), PAPER)
    w, _, _ = optimise_weights(main, comp, PAPER, seed=0)
    out = fuse(main, comp, w, PAPER.correction)
    ref = _gradient(high)
    flat = gaussian_blur(ref, 1.0) < np.median(gaussian_blur(ref, 1.0))  # the half of the scene with least detail
    g = _gradient(out)
    row = {"image": image_id, "AG_table5": TABLES["AG"]["paper"][k], "AG_output": paper_metrics(out)["AG"],
           "AG_main": paper_metrics(main)["AG"], "AG_comp": paper_metrics(comp)["AG"],
           "AG_he": paper_metrics(he)["AG"], "AG_reference": paper_metrics(high)["AG"],
           "t": float(w[0] / (w[0] + w[1])), "flat_share_output": float(g[flat].sum() / g.sum()),
           "flat_share_reference": float(ref[flat].sum() / ref.sum())}
    sweep = []
    for radius, lam in WGIF_SETTINGS:
        m = to_uint8(255.0 * wgif_rgb(he / 255.0, radius, lam, PAPER.wgif_smooth))
        f0, f1 = FusionObjective(m, comp, 0.0), FusionObjective(m, comp, 1.0)
        base = np.array([[f0((a, b)) for b in GRID] for a in GRID])  # [w main, w compensation]
        sweep.append((m, base, np.array([[f1((a, b)) for b in GRID] for a in GRID]) - base))
    fig10 = _figure("fig10")
    cols, tops = [73, 339, 603, 868, 1133, 1398, 1663], [43, 255, 466, 678, 889, 1101, 1313, 1525, 1735, 1948]
    a = _register(fig10, low, cols[0], tops[k], range(256, 266))
    ms = msrcr(low)
    dbox = _register(fig10, ms, cols[3], tops[k], range(a[2], a[2] + 1))
    step = dbox[0] - a[0]
    boxes = {"input": a, "SSR": (int(round(a[0] + step / 3)), a[1], a[2], a[3]), "MSRCR": dbox,
             "output": (int(round(a[0] + 2 * step)), int(round((a[1] + dbox[1]) / 2)), a[2], a[3])}
    ours = {"input": low, "SSR": _stretch(ssr_log(low.astype(np.float64) + 1.0, 100), False), "MSRCR": ms}
    row.update({f"panel_{n}": _panel_ag(fig10, b) for n, b in boxes.items()})
    row.update({f"ours_{n}": _our_ag(img, boxes[n]) for n, img in ours.items()})
    return row, sweep, comp, boxes["output"]


def run_sharpness(workers):
    """why AG of the figure-supported output is above the paper's table 5: where the gradient comes from,
    which setting lowers it, and how sharp the paper's own printed panels are."""
    from lowlight.color import to_uint8
    from lowlight.enhance_ops import equalize_rgb
    from lowlight.guided import wgif_rgb
    if not (FIGURE_DIR / "fig10.png").exists():
        raise SystemExit(f"{FIGURE_DIR} is missing: extract figs. 4, 5, 6, 7 and 10 of Sun et al. (2022) there as fig4.png ... fig10.png")
    d = out_dir("reproduce_sharpness")
    with Tee(d / "log.txt"):
        res = parallel_map(_sharpness_job, PAPER_IMAGES, workers, "sharpness")
        rows = [r[0] for r in res]
        fig10 = _figure("fig10")
        target = {m: np.array(TABLES[m]["paper"]) for m in ("SD", "IE", "AG")}
        table = []
        for n, (radius, lam) in enumerate(WGIF_SETTINGS):
            fits = []
            for k, r in enumerate(res):  # AG weight by least squares against fig. 7 (W1 = compensation layer)
                base, slope = r[1][n][1].T, r[1][n][2].T
                weight = float(((FIG7 - base) * slope).sum() / (slope * slope).sum())
                fits.append((float(np.sqrt(np.mean((base + weight * slope - FIG7) ** 2))), weight, k))
            rmse, weight, k = min(fits)
            got = {m: [] for m in ("SD", "IE", "AG")}
            tone, share, panel = [], [], []
            for j, r in enumerate(res):
                m, base, slope = r[1][n]
                land = base + weight * slope
                a, b = np.unravel_index(land.argmax(), land.shape)
                out = fuse(m, r[2], (GRID[a], GRID[b]), PAPER.correction)
                for key, v in paper_metrics(out).items():
                    got[key].append(v)
                share.append(GRID[a] / (GRID[a] + GRID[b]))
                tone.append(_tone(fig10, r[3], out))
                panel.append(_our_ag(out, r[3]) / rows[j]["ours_MSRCR"])
                if n == 0:
                    rows[j]["ours_output"] = _our_ag(out, r[3])
            err = {key: float(100 * np.mean(np.abs(np.array(v) - target[key]) / target[key])) for key, v in got.items()}
            fitted = res[k][1][n]
            table.append({"wgif_radius": radius, "wgif_lambda": lam, "ag_weight": weight, "fig7_rmse": rmse,
                          "fig7_image": PAPER_IMAGES[k], "fitness_max": float((fitted[1] + weight * fitted[2]).max()),
                          "AG": float(np.mean(got["AG"])), "AG_err_pct": err["AG"], "SD_err_pct": err["SD"],
                          "IE_err_pct": err["IE"], "t_mean": float(np.mean(share)), "fig10_tone": float(np.mean(tone)),
                          "fig10_output_over_msrcr": float(np.mean(panel))})
        write_csv(d / "per_image.csv", rows)
        write_csv(d / "wgif_sweep.csv", table)

        low, _ = load_pair(VASE)  # fig. 4: input, HE, WGIF
        he = equalize_rgb(low)
        fig4 = _figure("fig4")
        a = _register(fig4, low, 2, 46, range(532, 540))
        b = _register(fig4, he, 597, 46, range(a[2], a[2] + 1))
        c = (b[0] + (b[0] - a[0]), b[1], b[2], b[3])
        fig4_rows = [{"source": "paper's fig. 4", "wgif_over_he": _panel_ag(fig4, c) / _panel_ag(fig4, b)}]
        for radius, lam in WGIF_SETTINGS:
            m = to_uint8(255.0 * wgif_rgb(he / 255.0, radius, lam, PAPER.wgif_smooth))
            fig4_rows.append({"source": f"ours, radius {radius}, lambda {lam:g}", "wgif_over_he": _our_ag(m, c) / _our_ag(he, b)})
        write_csv(d / "fig4_wgif.csv", fig4_rows)

        mean = {key: float(np.mean([r[key] for r in rows])) for key in rows[0] if key != "image"}
        tab = {m: float(np.mean(TABLES["AG"][m])) for m in ("original", "SSR", "MSRCR", "paper")}
        ratios = [{"ratio to MSRCR": n, "paper's tables": tab[t] / tab["MSRCR"],
                   "paper's fig. 10 panels": float(np.mean([r[f"panel_{n}"] / r["panel_MSRCR"] for r in rows])),
                   "ours at panel size": float(np.mean([r[f"ours_{n}"] / r["ours_MSRCR"] for r in rows])),
                   "ours at full size": full / mean_full_msrcr}
                  for mean_full_msrcr in [tab["MSRCR"]]
                  for n, t, full in (("input", "original", tab["original"]), ("SSR", "SSR", tab["SSR"]),
                                     ("output", "paper", mean["AG_output"]))]
        write_csv(d / "panel_ratios.csv", ratios)
        print("mean AG over the ten images (full size)")
        print(format_table(["reference", "table 5", "our output", "main layer", "compensation", "HE of the input"],
                           [[mean["AG_reference"], mean["AG_table5"], mean["AG_output"], mean["AG_main"],
                             mean["AG_comp"], mean["AG_he"]]], floatfmt="{:.2f}"))
        print(f"share of the gradient in the flatter half of the scene: output {mean['flat_share_output']:.3f}, "
              f"reference {mean['flat_share_reference']:.3f}")
        print("\nmain-layer smoothing, AG weight refitted to fig. 7, weights from the fitness grid")
        print(format_table(list(table[0]), [list(r.values()) for r in table], floatfmt="{:.3f}"))
        print("\nfig. 4, AG of the WGIF panel over AG of the HE panel")
        print(format_table(["source", "ratio"], [[r["source"], r["wgif_over_he"]] for r in fig4_rows], floatfmt="{:.3f}"))
        print("\nAG relative to MSRCR, mean over the ten images")
        print(format_table(list(ratios[0]), [list(r.values()) for r in ratios], floatfmt="{:.3f}"))
