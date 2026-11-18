"""Check the headline numbers of the write-ups against the result files.

Each claim recomputes a number from results/ and names the text a file has to
contain (whitespace collapsed, so line breaks do not matter). The script lists
every claim and exits with an error if any is missing. Run it after re-running
an experiment, before rebuilding the PDFs:

    .venv/bin/python tools/check_claims.py

It covers the abstracts of the report and the paper, the paper's results, the
SICE Part 2 and noise switch sections of the report, the method table of the
README and the walkthrough. Claims in a file that is not present (the local
walkthrough, or the LaTeX sources in a clone without them) are skipped, and the
script names the files it skipped. The report's tables are generated from
results/ by src/experiments/report_tables.py."""

import csv
import json
import re
import statistics
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


@lru_cache(maxsize=None)
def _read(path):
    with open(RES / path, newline="") as f:
        return tuple(csv.DictReader(f))


def rows(path, **match):
    return [r for r in _read(path) if all(r.get(k) == v for k, v in match.items())]


def mean(path, key, **match):
    return statistics.mean(float(r[key]) for r in rows(path, **match))


def one(path, **match):
    found = rows(path, **match)
    if len(found) != 1:
        raise LookupError(f"{path} {match}: {len(found)} rows")
    return found[0]


def diff(path, **match):
    return float(one(path, **match)["mean_diff"])


def u(x, d=3):
    """a signed number as the report writes it (unicode minus)."""
    return f"{x:+.{d}f}".replace("-", "−")


def tex(x, d=3):
    """a signed number as the paper writes it."""
    return f"${x:+.{d}f}$"


def first_stage_cost():
    """SSIM lost from N's first stage to N's full pipeline (ABC seed 0), lowest and highest over the sets."""
    lol = [r for sp in ("eval15", "holdout") for r in rows(f"evaluate_noise/rerun_{sp}.csv", method="N", seed="0")]
    pipe = {r["image"]: float(r["SSIM"]) for r in lol + rows("cross_dataset_noise/rerun_per_image.csv", method="N")}
    pipe.update({r["image"]: float(r["SSIM"]) for r in rows("sice/per_image.csv", method="N", output="pipeline")})
    first = {r["image"]: float(r["SSIM"]) for r in rows("stage_ablation/per_image.csv", method="N", stage="MSRCR")}
    first.update({r["image"]: float(r["SSIM"]) for r in rows("sice/per_image.csv", method="N", output="MSRCR stage")})
    pipe.update({r["image"]: float(r["SSIM"]) for r in rows("sice2/per_image.csv", method="pipeline N (ABC)")})
    first.update({r["image"]: float(r["SSIM"]) for r in rows("sice2/per_image.csv", method="msrcr-n")})
    costs = []
    for prefixes in (("eval15", "our485"), ("v2real",), ("v2syn",), ("sice",), ("sice2",)):
        images = [i for i in first if i.split("/")[0] in prefixes]
        costs.append(statistics.mean(first[i] - pipe[i] for i in images))
    return min(costs), max(costs)


def noise_t_gain():
    """SSIM of N's layers at the noise-aware t minus ABC: (lowest, highest) on the real low-light sets and the
    largest shortfall on the clean ones."""
    def m(split, rule):
        return mean("fusion_analysis/per_image.csv", "SSIM", method="N", split=split, rule=rule)
    real = [m(s, "noise") - m(s, "ABC") for s in ("eval15", "holdout", "v2real")]
    clean = [m(s, "ABC") - m(s, "noise") for s in ("v2syn", "sice")]
    clean.append(sice2("pipeline N (ABC)", "SSIM") - sice2("pipeline-n", "SSIM"))
    return min(real), max(real), max(clean)


def n_vs_tuned_lol():
    v = sorted(abs(diff("stats_extension/comparisons.csv", setting="rerun", split=s, method="N", reference="tuned",
                        metric="LPIPS")) for s in ("eval15", "holdout"))
    return v[0], v[1]


def seconds(method):
    return float(one("runtime/stages.csv", stage=f"lowlight enhance --method {method}")["seconds"])


def command_mean(method, split, key):
    """mean of a command method on a set, as report_tables.command_rows reads it."""
    if method == "msrcr-auto":
        return switch_mean(method, split, key)
    if split == "sice2":
        return mean("sice2/per_image.csv", key, method=method)
    sources = {"msrcr-n": [("stage_ablation/per_image.csv", {"method": "N", "stage": "MSRCR"})],
               "pipeline-n": [("fusion_analysis/per_image.csv", {"method": "N", "rule": "noise"})],
               "sun2022": [("evaluate/rerun_eval15.csv", {"method": "default", "seed": "0"}),
                           ("evaluate/rerun_holdout.csv", {"method": "default"})],
               "sun2022-tuned": [("evaluate/rerun_eval15.csv", {"method": "tuned", "seed": "0"}),
                                 ("evaluate/rerun_holdout.csv", {"method": "tuned"})]}
    refs = {"he": "HE", "msrcr": "MSRCR", "lime": "LIME", "zero-dce": "Zero-DCE"}
    if method in refs:
        sources[method] = [("other_methods/per_image.csv", {"method": refs[method]})]
    values = [float(r[key]) for path, match in sources[method] for r in rows(path, **match)
              if r["image"].split("/")[0] in {"lol": ("eval15", "our485")}.get(split, (split,))]
    return statistics.mean(values)


def switch_mean(method, split, key):
    """fifth amendment: mean of msrcr-auto, msrcr-n, msrcr, lime or zero-dce on a test set (results/switch)."""
    return float(one("switch/means.csv", set=split, method=method)[key])


def switch_test(other, split, metric):
    return one("switch/comparisons.csv", comparison=f"msrcr-auto - {other}", set=split, metric=metric)


def switch_seconds(routed):
    return float(one("switch/runtime.csv", routed=routed)["seconds"])


def switch_skipped(split):
    return len(rows("switch/per_image.csv", split=split, routed="msrcr"))


def switch_gap():
    """lowest and highest share of the msrcr-n to MSRCR gap that msrcr-auto closes on the clean sets."""
    shares = []
    for split in ("v2syn", "sice", "sice2"):
        for key in ("SSIM", "LPIPS"):
            auto, n, plain = (switch_mean(m, split, key) for m in ("msrcr-auto", "msrcr-n", "msrcr"))
            if abs(plain - n) > 0.001:
                shares.append((auto - n) / (plain - n))
    return min(shares), max(shares)


def readme_row(method):
    if method == "msrcr-auto":
        return " | ".join([f"{switch_seconds('msrcr-n'):.1f} / {switch_seconds('msrcr'):.1f}"]
                          + [f"{command_mean(method, s, k):.3f}" for s in ("lol", "sice2") for k in ("SSIM", "LPIPS")])
    return " | ".join([f"{seconds(method):.1f}" if seconds(method) >= 0.1 else "< 0.1"]
                      + [f"{command_mean(method, s, k):.3f}" for s in ("lol", "sice2") for k in ("SSIM", "LPIPS")])


def sice2(method, key):
    return mean("sice2/per_image.csv", key, method=method)


def sice2_test(method, reference, metric):
    return one("stats_extension/sice2_comparisons.csv", method=method, reference=reference, metric=metric)


def sice2_diffs(method, reference, key):
    """per-shot differences on SICE Part 2, for comparisons outside the planned tests."""
    ref = {r["image"]: float(r[key]) for r in rows("sice2/per_image.csv", method=reference)}
    return [float(r[key]) - ref[r["image"]] for r in rows("sice2/per_image.csv", method=method)]


def lol_test(path, key, **match):
    """mean over the 115 LOL test images (eval15 and the holdout drawn from our485)."""
    return statistics.mean(float(r[key]) for r in rows(path, **match) if r["image"].split("/")[0] in ("eval15", "our485"))


def stages_e():
    """SSIM of E's pipeline on the LOL test images: first stage, the stages after it, main layer and final output."""
    ssim = {s: lol_test("stage_ablation/per_image.csv", "SSIM", method="E", stage=s) for s in ("MSRCR", "+HE", "+gamma", "+BF")}
    main = lol_test("stage_ablation/per_image.csv", "SSIM", method="tuned", stage="main")
    final = [r for split, extra in (("eval15", {"seed": "0"}), ("holdout", {}))
             for r in rows(f"evaluate_exposure/rerun_{split}.csv", method="E", **extra)]
    return ssim, main, {k: statistics.mean(float(r[k]) for r in final) for k in ("SSIM", "LPIPS")}


def claims():
    lo, hi = n_vs_tuned_lol()
    c_lo, c_hi = first_stage_cost()
    g_lo, g_hi, short = noise_t_gain()
    v2syn = diff("stats_extension/comparisons.csv", setting="rerun", split="v2syn", method="N", reference="tuned",
                 metric="LPIPS")
    sice = diff("stats_extension/sice_comparisons.csv", method="N", reference="tuned", metric="LPIPS")
    zd = {k: sice2_test("msrcr-n", "zero-dce", k) for k in ("SSIM", "LPIPS", "LOE")}
    fix = sice2_test("msrcr-n", "msrcr-n, previous estimate", "LPIPS")
    n_tuned = sice2_test("pipeline N (ABC)", "sun2022-tuned", "LPIPS")
    n_e = {k: sice2_test("pipeline N (ABC)", "pipeline E (ABC)", k) for k in ("SSIM", "LPIPS")}
    first = {k: sice2_diffs("msrcr-n", "pipeline N (ABC)", k) for k in ("SSIM", "LPIPS")}
    abstract, paper, noise_section = ("report/sections/abstract.tex", "report/paper.tex",
                                      "report/sections/noise.tex")
    out = [
        (abstract, "N against the tuned fixed lambda, LPIPS on LOL", f"({u(-lo)} to {u(-hi)} against"),
        (abstract, "N against the tuned fixed lambda, LPIPS on synthetic LOL-v2", f"{u(v2syn)} on synthetic LOL-v2"),
        (abstract, "N against the tuned fixed lambda, LPIPS on SICE Part 1", f"{u(sice)} on SICE Part~1"),
        (abstract, "SSIM the later stages cost", f"cost {c_lo:.2f} to {c_hi:.2f} SSIM"),
        (abstract, "noise-aware ratio against ABC on real images", f"raises SSIM by {g_lo:.2f} to {g_hi:.2f}"),
        (abstract, "noise-aware ratio against ABC on clean images", f"within {short:.3f} SSIM of ABC"),
        (abstract, "N against the tuned fixed lambda, LPIPS on SICE Part 2",
         f"{u(float(n_tuned['mean_diff']))} on the held-out Part~2"),
        (abstract, "time of the default (msrcr-auto)",
         f"takes {switch_seconds('msrcr-n'):.1f} s per image ({switch_seconds('msrcr'):.1f} s without RTV)"),
        (paper, "N against the tuned fixed lambda, LPIPS on LOL", f"{tex(-lo)} to {tex(-hi)}"),
        (paper, "N against the tuned fixed lambda, LPIPS on synthetic LOL-v2", f"{tex(v2syn)} on synthetic LOL-v2"),
        (paper, "N against the tuned fixed lambda, LPIPS on SICE Part 1", f"{tex(sice)} on SICE"),
        (paper, "N against the tuned fixed lambda, LPIPS on SICE Part 2",
         f"{tex(float(n_tuned['mean_diff']))} on the held-out Part~2"),
        (paper, "SICE Part 2 means of Zero-DCE and the default",
         f"SSIM {sice2('zero-dce', 'SSIM'):.3f}, LPIPS {sice2('zero-dce', 'LPIPS'):.3f} and LOE "
         f"{sice2('zero-dce', 'LOE'):.0f}, against {sice2('msrcr-n', 'SSIM'):.3f}, {sice2('msrcr-n', 'LPIPS'):.3f} "
         f"and {sice2('msrcr-n', 'LOE'):.0f}"),
        (paper, "SICE Part 2 test of the default against Zero-DCE",
         f"on {int(float(zd['SSIM']['losses']))} of 767 shots by SSIM and on {int(float(zd['LPIPS']['losses']))} "
         f"by LPIPS"),
        (paper, "the estimate fix on SICE Part 2", f"costs a negligible {float(fix['mean_diff']):.4f} LPIPS"),
        (noise_section, "SICE Part 2 test of the default against Zero-DCE",
         f"worse than Zero-DCE by {-float(zd['SSIM']['mean_diff']):.3f} SSIM (on "
         f"{int(float(zd['SSIM']['losses']))} of 767 shots), {float(zd['LPIPS']['mean_diff']):.3f} LPIPS (on "
         f"{int(float(zd['LPIPS']['losses']))}) and {float(zd['LOE']['mean_diff']):.0f} LOE"),
        (noise_section, "SICE Part 2 test of N against the tuned fixed RTV and E",
         f"lowers LPIPS by {-float(n_tuned['mean_diff']):.3f} (better on {int(float(n_tuned['wins']))}), and "
         f"against E by {float(n_e['SSIM']['mean_diff']):.3f} (on {int(float(n_e['SSIM']['wins']))}) and "
         f"{-float(n_e['LPIPS']['mean_diff']):.3f} (on {int(float(n_e['LPIPS']['wins']))})"),
        (noise_section, "SICE Part 2, the first stage against the full pipeline with N",
         f"(+{statistics.mean(first['SSIM']):.3f}, on {sum(d > 0 for d in first['SSIM'])} shots) but a slightly "
         f"higher LPIPS (+{statistics.mean(first['LPIPS']):.3f}, worse on {sum(d > 0 for d in first['LPIPS'])};"),
        (noise_section, "the estimate fix on SICE Part 2",
         f"LPIPS rises by {float(fix['mean_diff']):.4f} (worse on {int(float(fix['losses']))} shots, better on "
         f"{int(float(fix['wins']))})"),
    ]
    ssim, main, final = stages_e()
    noise = {r["sets"]: float(r["median"]) for r in _read("stats_extension/noise_levels.csv")}
    walk = "report/walkthrough/part2.tex"
    local = [
        (walk, "SSIM lost and regained by the stages after the first, E on LOL",
         f"HE then takes off {ssim['MSRCR'] - ssim['+HE']:.2f} SSIM and the gamma another "
         f"{ssim['+HE'] - ssim['+gamma']:.2f}; the bilateral filter gives {ssim['+BF'] - ssim['+gamma']:.2f} back, and "
         f"mixing with the main layer (SSIM {main:.2f}) brings the final output down to {final['SSIM']:.2f}"),
        (walk, "E's first stage and full pipeline on LOL",
         f"MSRCR of E's RTV output has SSIM {ssim['MSRCR']:.3f} and LPIPS "
         f"{lol_test('stage_ablation/per_image.csv', 'LPIPS', method='E', stage='MSRCR'):.3f}; E's full pipeline "
         f"{final['SSIM']:.3f} and {final['LPIPS']:.3f}"),
        (walk, "noise level of the synthetic LOL-v2 images",
         f"the computer-darkened LOL-v2 photos at {noise['LOL-v2 synthetic']:.3f}"),
        (walk, "SICE Part 2, the default against Zero-DCE",
         f"Zero-DCE beats it on {int(float(zd['SSIM']['losses']))} of the 767 photos by SSIM and on "
         f"{int(float(zd['LPIPS']['losses']))} by LPIPS"),
        (walk, "SICE Part 2, N against the tuned fixed lambda and E",
         f"its LPIPS is {-float(n_tuned['mean_diff']):.3f} better than with the tuned $\\lambda$ and "
         f"{-float(n_e['LPIPS']['mean_diff']):.3f} better than with E (on "
         f"{round(100 * float(n_tuned['wins']) / 767)} and {round(100 * float(n_e['LPIPS']['wins']) / 767)}\\% of the photos)"),
    ]
    for method in ("msrcr-auto", "msrcr-n", "pipeline-n", "sun2022", "sun2022-tuned", "he", "msrcr", "lime",
                   "zero-dce"):
        out.append(("README.md", f"README table row of {method}", readme_row(method)))
    return out + switch_claims(abstract, paper, noise_section, walk) + local + audit_claims()


def audit_claims():
    """the audit of the reproduction: the figure-supported pipeline against the command's default (LOL test)."""
    fig = one("paper_pipeline/means.csv", method="figure-supported pipeline (PAPER)")
    auto = one("paper_pipeline/means.csv", method="msrcr-auto")
    test = {k: one("paper_pipeline/comparisons.csv", method="msrcr-auto", metric=k) for k in ("SSIM", "LPIPS", "LOE")}
    rep = {r["config"]: r for r in _read("reproduce_figures/summary.csv")}
    base, paper_cfg = rep["study baseline (chain)"], rep["figure-supported (PAPER)"]
    readme = (f"SSIM {float(fig['SSIM']):.3f} and LPIPS {float(fig['LPIPS']):.3f}, the command's default (`msrcr-auto`) "
              f"{float(auto['SSIM']):.3f} and {float(auto['LPIPS']):.3f}, better on {int(float(test['SSIM']['wins']))} "
              f"and {int(float(test['LPIPS']['wins']))} images")
    section = "report/sections/reproduction.tex"
    return [
        ("README.md", "audit: figure-supported pipeline against msrcr-auto", readme),
        (section, "audit: msrcr-auto against the figure-supported pipeline",
         f"has a higher SSIM on {int(float(test['SSIM']['wins']))} images (${float(test['SSIM']['mean_diff']):+.3f}$) and a "
         f"lower LPIPS on {int(float(test['LPIPS']['wins']))} (${float(test['LPIPS']['mean_diff']):+.3f}$"),
        (section, "audit: LOE", f"and a higher LOE on {int(float(test['LOE']['losses']))}"),
        (section, "audit: table row of the baseline",
         f"{float(base['SD_rel_err_pct']):.1f}\\% & {float(base['IE_rel_err_pct']):.1f}\\% & "
         f"{float(base['AG_rel_err_pct']):.1f}\\% & {float(base['rmse_w1_comp']):.2f} & {int(float(base['main_edge']))} of 10"),
        (section, "audit: table row of the figure-supported setting",
         f"{float(paper_cfg['SD_rel_err_pct']):.1f}\\% & {float(paper_cfg['IE_rel_err_pct']):.1f}\\% & "
         f"{float(paper_cfg['AG_rel_err_pct']):.1f}\\% & {float(paper_cfg['rmse_w1_comp']):.2f} & "
         f"{int(float(paper_cfg['main_edge']))} of 10"),
        (section, "audit: fitness optimum on the fig. 7 image", f"is {float(paper_cfg['fitness_min']):.2f} against"),
    ] + repeat_claims()


def repeat_claims():
    """the proposal's study repeated on the figure-supported pipeline (results_paper/), docs/results.md section 26."""
    def read(path):
        with open(ROOT / "results_paper" / path, newline="") as f:
            return list(csv.DictReader(f))
    means = {(r["setting"], r["split"], r["method"]): r for r in read("stats/means.csv")}
    out = []
    for m, name in (("default", "paper's RTV"), ("tuned", "tuned fixed"), ("none", "no RTV"), ("D", "D")):
        cells = " | ".join(f"{float(means[('rerun', sp, m)]['SSIM']):.4f} / {float(means[('rerun', sp, m)]['LPIPS']):.4f}"
                           for sp in ("eval15", "holdout"))
        out.append(("docs/results.md", f"repeated study, re-run row of {name}", f"| {name} | {cells} |"))
    ext = {(r["lam"], r["sigma"]): float(r["SSIM"]) for r in read("grid_extension/summary.csv")}
    out.append(("docs/results.md", "repeated study, grid extension",
                f"{ext[('0.05', '6.0')]:.4f} at 0.05, {ext[('0.1', '6.0')]:.4f} at 0.1, {ext[('0.2', '6.0')]:.4f} at 0.2 "
                f"and {ext[('0.4', '6.0')]:.4f} at 0.4"))
    # section 27: the extensions on the same pipeline
    ext_means = {(r["set"], r["method"]): r for r in read("extension_summary/means.csv")}
    ext_tests = {(r["set"], r["method"], r["reference"], r["metric"]): r
                 for r in read("extension_summary/comparisons.csv")}
    for t in ext_tests.values():  # the counts copied from stats_extension are written as floats
        t["wins"], t["losses"] = int(float(t["wins"])), int(float(t["losses"]))
    for key, name in (("sice", "SICE Part 1"), ("sice2", "SICE Part 2")):
        cells = ", ".join(f"{label} {float(ext_means[(key, m)]['SSIM']):.4f} / {float(ext_means[(key, m)]['LPIPS']):.4f}"
                          for m, label in (("tuned", "tuned"), ("E", "E"), ("N", "N")))
        out.append(("docs/results.md", f"extensions repeated, {name} means", cells))
        for m in ("E", "N"):
            t = ext_tests[(key, m, "tuned", "SSIM")]
            out.append(("docs/results.md", f"extensions repeated, {name}, {m} against tuned",
                        f"{m} - tuned SSIM {float(t['mean_diff']):+.4f} ({t['wins']}/{t['losses']})"))
    for sp, label in (("holdout", "holdout"), ("v2syn", "LOL-v2 synthetic")):
        t = ext_tests[(sp, "E", "tuned", "SSIM")]
        out.append(("docs/results.md", f"extensions repeated, {label}, E against tuned",
                    f"E SSIM {float(t['mean_diff']):+.4f} ({t['wins']}/{t['losses']}"))
    for m, name in (("tuned", "tuned fixed"), ("E", "E"), ("N", "N")):
        cells = " | ".join(f"{float(ext_means[(sp, m)]['SSIM']):.4f} / {float(ext_means[(sp, m)]['LPIPS']):.4f}"
                           for sp in ("eval15", "holdout", "v2real", "v2syn"))
        out.append(("docs/results.md", f"extensions repeated, re-run row of {name}", f"| {name} | {cells} |"))
    out.append(("report/sections/reproduction.tex", "extensions repeated, N on both SICE parts",
                f"worse on {ext_tests[('sice', 'E', 'tuned', 'SSIM')]['losses']} and "
                f"{ext_tests[('sice', 'N', 'tuned', 'SSIM')]['losses']} of 115 shots"))
    out.append(("report/sections/reproduction.tex", "extensions repeated, SICE Part 2 counts",
                f"worse on {ext_tests[('sice2', 'E', 'tuned', 'SSIM')]['losses']} and "
                f"{ext_tests[('sice2', 'N', 'tuned', 'SSIM')]['losses']} of 767 shots"))
    # section 30: first stage, switch and fusion ratio
    first = {(r["set"], r["method"]): r for r in read("first_stage/means.csv")}
    out.append(("docs/results.md", "first stage, switch SSIM per set",
                ", ".join(f"{label} {float(first[(k, 'switch')]['SSIM']):.4f}"
                          for k, label in (("lol", "LOL"), ("v2real", "LOL-v2 real"), ("v2syn", "LOL-v2 synthetic"),
                                           ("sice", "SICE Part 1"), ("sice2", "SICE Part 2")))))
    ftest = {(r["set"], r["method"], r["reference"], r["metric"]): r for r in read("first_stage/comparisons.csv")}
    t = ftest[("lol", "first stage, tuned", "pipeline, tuned", "SSIM")]
    out.append(("docs/results.md", "first stage against the pipeline on LOL",
                f"SSIM {float(t['mean_diff']):+.4f} on LOL ({t['wins']}/{t['losses']})"))
    t = ftest[("v2syn", "first stage, tuned", "MSRCR", "SSIM")]
    out.append(("docs/results.md", "first stage against MSRCR on LOL-v2 synthetic",
                f"LOL-v2 synthetic {float(t['mean_diff']):+.4f} ({t['wins']}/{t['losses']})"))
    fus = {(r["split"], r["rule"], r["metric"]): r for r in read("stats_extension/fusion_comparisons.csv")
           if r["method"] == "tuned"}
    t = fus[("holdout", "noise", "SSIM")]
    out.append(("docs/results.md", "noise-aware ratio against ABC on the holdout",
                f"{float(t['mean_diff']):+.4f} (holdout, {int(float(t['wins']))}/{int(float(t['losses']))})"))
    t = fus[("sice", "noise", "SSIM")]
    out.append(("docs/results.md", "noise-aware ratio against ABC on SICE Part 1",
                f"{float(t['mean_diff']):+.4f} (SICE Part 1, {int(float(t['wins']))}/{int(float(t['losses']))})"))
    s2 = {(r["method"], r["rule"]): r for r in read("sice2_fusion/means.csv")}
    for rule in ("ABC", "fixed", "noise"):
        r = s2[("tuned", rule)]
        out.append(("docs/results.md", f"SICE Part 2 fusion, {rule} cell",
                    f"{float(r['SSIM']):.4f} / {float(r['LPIPS']):.4f} |"))
    r = s2[("tuned", "oracle")]
    out.append(("docs/results.md", "SICE Part 2 fusion, oracle row",
                f"| oracle t (per image) | | | | | | {float(r['SSIM']):.4f} / {float(r['LPIPS']):.4f} |"))
    s2t = {(r["method"], r["rule"], r["metric"]): r for r in read("sice2_fusion/comparisons.csv")}
    out.append(("docs/results.md", "SICE Part 2 fusion, noise-aware against ABC",
                " / ".join(f"{float(s2t[(m, 'noise', 'SSIM')]['mean_diff']):+.4f} "
                           f"({s2t[(m, 'noise', 'SSIM')]['wins']}/{s2t[(m, 'noise', 'SSIM')]['losses']})"
                           for m in ("default", "tuned", "E", "N"))))
    out.append(("docs/results.md", "SICE Part 2 fusion, oracle against ABC",
                "oracle " + " / ".join(f"{float(s2t[(m, 'oracle', 'SSIM')]['mean_diff']):+.4f}"
                                       for m in ("default", "tuned", "E", "N"))))
    # section 29: past the edge of the grids
    edge = {r["method"]: r for r in read("grid_edge/means.csv")}
    out.append(("docs/results.md", "grid edge, test means",
                ", ".join(f"{label} {float(edge[m]['SSIM']):.4f} / {float(edge[m]['LPIPS']):.4f} / {float(edge[m]['LOE']):.0f}"
                          for m, label in (("tuned", "tuned (0.05, 6)"), ("fixed*", "fixed 3.2"), ("E*", "E 3.2"),
                                           ("N*", "N 3.2")))))
    top = {(r["family"], float(r["lam"])): r for r in read("grid_edge/tune_summary.csv")}
    out.append(("docs/results.md", "grid edge, tune row of lambda 3.2",
                "| 3.2 | " + " | ".join(f"{float(top[(f, 3.2)]['SSIM']):.4f} / {float(top[(f, 3.2)]['LPIPS']):.4f}"
                                         for f in ("fixed", "E", "N")) + " |"))
    # section 28: the sharpness of the figure-supported output
    def plain(path):
        with open(ROOT / "results" / "reproduce_sharpness" / path, newline="") as f:
            return list(csv.DictReader(f))
    ratio = {r["ratio to MSRCR"]: {"panels": r["paper's fig. 10 panels"], "ours": r["ours at panel size"],
                                   "tables": r["paper's tables"]} for r in plain("panel_ratios.csv")}
    out.append(("docs/results.md", "sharpness, output panels against MSRCR panels",
                f"output panels {float(ratio['output']['panels']):.3f}, ours at panel size "
                f"{float(ratio['output']['ours']):.3f}, table 5 over table 4 "
                f"{float(ratio['output']['tables']):.3f}"))
    out.append(("docs/results.md", "sharpness, SSR control",
                f"SSR panels {float(ratio['SSR']['panels']):.3f}, ours at panel size "
                f"{float(ratio['SSR']['ours']):.3f}, tables {float(ratio['SSR']['tables']):.3f}"))
    sweep = {(r["wgif_radius"], round(1 / float(r["wgif_lambda"]))): r for r in plain("wgif_sweep.csv")}
    for (radius, inv), label in ((("16", 128), "16, 1/128 (PAPER)"), (("4", 4), "4, 1/4")):
        r = sweep[(radius, inv)]
        out.append(("docs/results.md", f"sharpness, WGIF {label}",
                    f"| {label} | {float(r['ag_weight']):.2f} | {float(r['fig7_rmse']):.2f} | {float(r['AG']):.2f} "
                    f"({float(r['AG_err_pct']):.1f}%) | {float(r['SD_err_pct']):.1f}% | {float(r['t_mean']):.2f} | "
                    f"{float(r['fig10_tone']):.1f} |"))
    out.append(("report/sections/reproduction.tex", "sharpness, panel ratios",
                f"the output column has {float(ratio['output']['panels']):.2f} times, our outputs at "
                f"the same size {float(ratio['output']['ours']):.2f} times"))
    return out


def switch_claims(abstract, paper, noise_section, walk):
    """the fifth amendment's numbers in the abstract, the report, the paper, the walkthrough and the README."""
    clean = [abs(float(switch_test("msrcr-n", k, "LPIPS")["mean_diff"])) for k in ("v2syn", "sice", "sice2")]
    noisy = max(abs(float(switch_test("msrcr-n", k, "SSIM")["mean_diff"])) for k in ("lol", "v2real"))
    lo, hi = switch_gap()
    gap = f"{round(100 * lo)} to {round(100 * hi)}\\% of the gap"
    sel = json.loads((RES / "switch" / "selected.json").read_text())
    share = {k: round(100 * switch_skipped(k) / len(rows("switch/per_image.csv", split=k)))
             for k in ("v2syn", "sice", "sice2")}
    return [
        (abstract, "the switch on clean and noisy test sets",
         f"lowers LPIPS by {min(clean):.3f} to {max(clean):.3f} on the clean test sets and costs at most "
         f"{noisy:.3f} SSIM on the noisy ones"),
        (noise_section, "the switch's threshold and tune SSIM",
         f"$\\tau = s_\\mathrm{{ref}} / 2 = {sel['tau']:.4f}$: {sel['tune']['msrcr-auto']['SSIM']:.3f}, against "
         f"{sel['tune']['msrcr-n']['SSIM']:.3f}"),
        (noise_section, "images the switch sends to MSRCR on the noisy sets",
         f"sends {switch_skipped('lol')} of 115 LOL-v1 and {switch_skipped('v2real')} of 91 LOL-v2 real images to MSRCR"),
        (noise_section, "the switch's LPIPS gains on the clean sets",
         f"lowers LPIPS by {clean[0]:.3f}, {clean[1]:.3f} and {clean[2]:.3f}"),
        (noise_section, "share of the gap to MSRCR", gap),
        ("report/sections/conclusion_body.tex", "share of the gap to MSRCR", gap),
        (paper, "share of the gap to MSRCR", gap),
        (paper, "share of clean inputs that skip RTV",
         f"for {min(share.values())} to {max(share.values())}\\% of the clean inputs, where it lowers LPIPS by "
         f"{min(clean):.3f} to {max(clean):.3f}"),
        (walk, "the default on LOL and LOL-v2 real",
         f"SSIM {switch_mean('msrcr-auto', 'lol', 'SSIM'):.3f} on the LOL test photos and "
         f"{switch_mean('msrcr-auto', 'v2real', 'SSIM'):.3f} on LOL-v2 real"),
        (walk, "share of the gap to MSRCR", f"{round(100 * lo)} to {round(100 * hi)}\\% of the gap"),
        ("README.md", "share of the gap to MSRCR", f"{round(100 * lo)} to {round(100 * hi)}% of the gap"),
    ]


def main():
    every = claims()
    # a file that is not here (the local walkthrough, or the LaTeX sources in a clone without them) is skipped
    absent = sorted({path for path, _, _ in every if not (ROOT / path).exists()})
    present = [c for c in every if c[0] not in absent]
    failed = 0
    for path, what, text in present:
        body = re.sub(r"\s+", " ", (ROOT / path).read_text())
        ok = re.sub(r"\s+", " ", text) in body
        failed += not ok
        print(f"{'ok  ' if ok else 'MISS'} {path}: {what}: {text}")
    if absent:
        print(f"skipped {len(every) - len(present)} claims in files that are not here: {', '.join(absent)}")
    print(f"{failed} of {len(present)} claims missing")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
