"""LaTeX tables for report/report.tex, written to report/tables/ straight from
the result files, so no number in a table is typed by hand."""

import json

import numpy as np

from experiments.common import RESULTS, ROOT, read_csv
from experiments.stats_extension import lol_rows, per_image, v2_rows
from experiments.stats_tables import holm, paired
from lowlight.metrics.suite import HIGHER_IS_BETTER

OUT = ROOT / "report" / "tables"
MAIN = ["PSNR", "SSIM", "LPIPS", "NIQE", "LOE"]
FMT = {"PSNR": "{:.2f}", "SSIM": "{:.4f}", "LPIPS": "{:.4f}", "NIQE": "{:.2f}", "LOE": "{:.0f}"}
DFMT = {"PSNR": "{:+.3f}", "SSIM": "{:+.4f}", "LPIPS": "{:+.4f}", "NIQE": "{:+.3f}", "LOE": "{:+.1f}"}
REFERENCE = ["input", "HE", "MSRCR", "LIME", "Zero-DCE"]
PIPELINE = ["default", "tuned", "none", "A", "B", "C", "C0", "D", "E0", "E", "EC0"]
LABEL = {"default": "paper's RTV (0.01, 3)", "tuned": "tuned fixed (0.001, 0.5)", "none": "no RTV",
         "A": "A illumination-adaptive", "B": "B texture-adaptive", "C": "C multi-scale",
         "C0": "C0 multi-scale, equal", "D": "D = C + B", "E0": "E0 exposure-norm., untuned",
         "E": "E exposure-normalised", "EC0": "E + C0", "input": "input", "HE": "HE", "MSRCR": "MSRCR",
         "LIME": "LIME", "Zero-DCE": "Zero-DCE"}


def _write(name, text):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(text)
    print(f"  wrote report/tables/{name}")


def _means(data, images, methods):
    return {m: {k: float(np.mean([data[m][i][k] for i in images])) for k in MAIN} for m in methods if m in data}


def _best(values, metric):
    vals = list(values)
    return max(vals) if HIGHER_IS_BETTER[metric] else min(vals)


def means_table(blocks, caption, label, methods_ref=REFERENCE, methods=PIPELINE, placement="tbp"):
    """blocks: [(title, data, images)], data from per_image(); one column group per block."""
    others = per_image(read_csv(RESULTS / "other_methods" / "per_image.csv"))
    cols = "l" + "r" * (len(MAIN) * len(blocks))
    head1 = " & ".join(f"\\multicolumn{{{len(MAIN)}}}{{c}}{{{t} (n = {len(imgs)})}}" for t, _, imgs in blocks)
    rules = " ".join(f"\\cmidrule(lr){{{2 + k * len(MAIN)}-{1 + (k + 1) * len(MAIN)}}}" for k in range(len(blocks)))
    arrows = {"PSNR": "$\\uparrow$", "SSIM": "$\\uparrow$", "LPIPS": "$\\downarrow$", "NIQE": "$\\downarrow$",
              "LOE": "$\\downarrow$"}
    head2 = " & ".join(f"{m} {arrows[m]}" for _ in blocks for m in MAIN)
    tables = []
    for _, data, images in blocks:
        ref = _means(others, images, methods_ref)
        pipe = _means(data, images, methods)
        tables.append((ref, pipe))
    lines = [f"\\begin{{table}}[{placement}]\n\\centering\\footnotesize\n\\caption{{{caption}}}\n\\label{{{label}}}",
             f"\\begin{{tabular}}{{@{{}}{cols}@{{}}}}\n\\toprule", f"& {head1} \\\\", rules, f"method & {head2} \\\\",
             "\\midrule"]
    for group, key in ((methods_ref, 0), (methods, 1)):
        for m in group:
            cells = []
            for ref, pipe in tables:
                src = (ref, pipe)[key]
                for metric in MAIN:
                    if m not in src or (m == "input" and metric == "LOE"):
                        cells.append("--" if m != "input" else "0")
                        continue
                    v = src[m][metric]
                    best_pipe = _best((p[metric] for p in pipe.values()), metric)
                    s = FMT[metric].format(v)
                    if key == 1 and v == best_pipe:
                        s = f"\\textbf{{{s}}}"
                    cells.append(s)
            lines.append(f"{LABEL[m]} & " + " & ".join(cells) + " \\\\")
        if key == 0:
            lines.append("\\midrule")
    lines += ["\\bottomrule\n\\end{tabular}\n\\end{table}\n"]
    return "\n".join(lines)


def paired_table(blocks, methods, reference, metrics, caption, label, placement="tbp"):
    """cells: mean difference (method minus reference), bold if Holm p < 0.05, images better/worse."""
    cols = "l" + "r" * (len(metrics) * len(blocks))
    head1 = " & ".join(f"\\multicolumn{{{len(blocks)}}}{{c}}{{{m}}}" for m in metrics)
    rules = " ".join(f"\\cmidrule(lr){{{2 + k * len(blocks)}-{1 + (k + 1) * len(blocks)}}}"
                     for k in range(len(metrics)))
    head2 = " & ".join(t for _ in metrics for t, _, _ in blocks)
    cells = {}
    for metric in metrics:
        for title, data, images in blocks:
            res = [paired([data[m][i][metric] for i in images], [data[reference][i][metric] for i in images],
                          HIGHER_IS_BETTER[metric]) for m in methods]
            for m, r, p in zip(methods, res, holm([r["p"] for r in res])):
                s = DFMT[metric].format(r["mean_diff"]).replace("-", "\u2212")
                s = f"\\textbf{{{s}}}" if p < 0.05 else s
                cells[(m, metric, title)] = f"{s} {{\\scriptsize({r['wins']}/{r['losses']})}}"
    lines = [f"\\begin{{table}}[{placement}]\n\\centering\\footnotesize\\setlength{{\\tabcolsep}}{{3pt}}\n"
             f"\\caption{{{caption}}}\n\\label{{{label}}}",
             f"\\begin{{tabular}}{{@{{}}{cols}@{{}}}}\n\\toprule", f"& {head1} \\\\", rules,
             f"method $-$ {LABEL[reference]} & {head2} \\\\", "\\midrule"]
    for m in methods:
        lines.append(f"{LABEL[m]} & " + " & ".join(cells[(m, metric, t)] for metric in metrics for t, _, _ in blocks)
                     + " \\\\")
    lines += ["\\bottomrule\n\\end{tabular}\n\\end{table}\n"]
    return "\n".join(lines)


def _lol_blocks(setting):
    rows = lol_rows(setting)
    blocks = []
    for split in ("eval15", "holdout"):
        data = per_image([r for r in rows if r["split"] == split])
        blocks.append((split, data, sorted(data["tuned"])))
    return blocks


def _v2_blocks(setting):
    rows = v2_rows(setting)
    names = {"v2real": "real", "v2syn": "synthetic"}  # the captions name LOL-v2
    blocks = []
    for split in ("v2real", "v2syn"):
        data = per_image([r for r in rows if r["split"] == split])
        blocks.append((names[split], data, sorted(data["tuned"])))
    return blocks


def sweep_table():
    rows = read_csv(RESULTS / "exposure_sweep" / "per_image.csv")
    gains = sorted({r["gain"] for r in rows})
    methods = ["default", "tuned", "C0", "E0", "E", "EC0"]
    lines = ["\\begin{table}[tbp]\n\\centering\\footnotesize",
             "\\caption{The pipeline on the 115 LOL test inputs multiplied by a gain (rounded and clipped to 8 bits), "
             "frozen weights; mean SSIM and LPIPS. Gain 1 is the original input.}",
             "\\label{tab:sweep}", "\\begin{tabular}{@{}l" + "r" * (2 * len(gains)) + "@{}}\n\\toprule",
             f"& \\multicolumn{{{len(gains)}}}{{c}}{{SSIM $\\uparrow$ at gain}} & "
             f"\\multicolumn{{{len(gains)}}}{{c}}{{LPIPS $\\downarrow$ at gain}} \\\\",
             f"\\cmidrule(lr){{2-{1 + len(gains)}}} \\cmidrule(lr){{{2 + len(gains)}-{1 + 2 * len(gains)}}}",
             "method & " + " & ".join(f"{g:g}" for g in gains * 2) + " \\\\", "\\midrule"]
    table = {(m, g, k): float(np.mean([r[k] for r in rows if r["method"] == m and r["gain"] == g]))
             for m in methods for g in gains for k in ("SSIM", "LPIPS")}
    for m in methods:
        cells = []
        for k in ("SSIM", "LPIPS"):
            for g in gains:
                v = table[(m, g, k)]
                best = _best((table[(x, g, k)] for x in methods), k)
                s = FMT[k].format(v)
                cells.append(f"\\textbf{{{s}}}" if v == best else s)
        lines.append(f"{LABEL[m]} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule\n\\end{tabular}\n\\end{table}\n"]
    return "\n".join(lines)


def fusion_table():
    rows = read_csv(RESULTS / "fusion_analysis" / "per_image.csv")
    fixed = json.loads((RESULTS / "fusion_analysis" / "selected.json").read_text())["fixed_t"]
    names = {"eval15": "eval15", "holdout": "holdout", "v2real": "LOL-v2 real", "v2syn": "LOL-v2 synth."}
    lines = ["\\begin{table}[tbp]\n\\centering\\footnotesize",
             "\\caption{Choosing the fusion ratio $t = w_1/(w_1 + w_2)$: ABC (re-run, seed 0), one fixed $t$ per method "
             "chosen on the tune set, and the per-image $t$ with the best SSIM (oracle). Bold: fixed $t$ differs "
             "from ABC with Holm $p < 0.05$; in brackets, images where fixed $t$ is better/worse than ABC.}",
             "\\label{tab:fusion}", "\\begin{tabular}{@{}llrrrrrrrr@{}}\n\\toprule",
             "& & & \\multicolumn{3}{c}{SSIM $\\uparrow$} & \\multicolumn{3}{c}{LPIPS $\\downarrow$} & \\\\",
             "\\cmidrule(lr){4-6} \\cmidrule(lr){7-9}",
             "set & method & fixed $t$ & ABC & fixed & oracle & ABC & fixed & oracle & ABC's mean $t$ \\\\",
             "\\midrule"]
    for split in ("eval15", "holdout", "v2real", "v2syn"):
        for m in ("tuned", "E", "EC0"):
            by = {}
            for r in rows:
                if r["split"] == split and r["method"] == m:
                    by.setdefault(r["rule"], {})[r["image"]] = r
            images = sorted(by["ABC"])
            res = {metric: paired([by["fixed"][i][metric] for i in images], [by["ABC"][i][metric] for i in images],
                                  HIGHER_IS_BETTER[metric]) for metric in ("SSIM", "LPIPS")}
            p_holm = dict(zip(res, holm([r["p"] for r in res.values()])))  # Holm over the two metrics
            cells = []
            for metric, r in res.items():
                s = FMT[metric].format(np.mean([by["fixed"][i][metric] for i in images]))
                s = f"\\textbf{{{s}}}" if p_holm[metric] < 0.05 else s
                cells += [FMT[metric].format(np.mean([by["ABC"][i][metric] for i in images])),
                          f"{s} {{\\scriptsize({r['wins']}/{r['losses']})}}",
                          FMT[metric].format(np.mean([by["oracle"][i][metric] for i in images]))]
            t_abc = np.mean([by["ABC"][i]["t"] for i in images])
            lines.append(f"{names[split]} & {LABEL[m]} & {fixed[m]:.2f} & " + " & ".join(cells) +
                         f" & {t_abc:.2f} \\\\")
        lines.append("\\addlinespace")
    lines[-1] = "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    return "\n".join(lines)


def ablation_table():
    rows = read_csv(RESULTS / "stage_ablation" / "per_image.csv")
    others = read_csv(RESULTS / "other_methods" / "per_image.csv")
    fa = read_csv(RESULTS / "fusion_analysis" / "per_image.csv")
    groups = [("LOL-v1 test", ("eval15", "holdout")), ("LOL-v2 real", ("v2real",)), ("LOL-v2 synthetic", ("v2syn",))]
    metrics = ["PSNR", "SSIM", "LPIPS", "LOE"]
    arrows = {"PSNR": "$\\uparrow$", "SSIM": "$\\uparrow$", "LPIPS": "$\\downarrow$", "LOE": "$\\downarrow$"}

    def mean(sel, k):
        return float(np.mean([r[k] for r in sel])) if sel else float("nan")

    def other(name):
        return lambda s: [r for r in others if r["split"] in s and r["method"] == name]

    def stage(method, st):
        return lambda s: [r for r in rows if r["split"] in s and r["method"] == method and r["stage"] == st]

    def fused(method, rule):
        return lambda s: [r for r in fa if r["split"] in s and r["method"] == method and r["rule"] == rule]

    sections = [
        ("reference methods", [("HE of the input", other("HE")), ("MSRCR of the input", other("MSRCR")),
                               ("LIME", other("LIME")), ("Zero-DCE", other("Zero-DCE"))]),
        ("pipeline, tuned fixed RTV", [("MSRCR of the RTV output", stage("tuned", "MSRCR")),
                                       ("\\quad + HE", stage("tuned", "+HE")),
                                       ("\\quad + bilateral gamma", stage("tuned", "+gamma")),
                                       ("\\quad + bilateral filter $= C$", stage("tuned", "+BF")),
                                       ("main layer $M$ (HE, WGIF)", stage("tuned", "main")),
                                       ("fused output, ABC", fused("tuned", "ABC")),
                                       ("fused output, fixed $t$", fused("tuned", "fixed"))]),
        ("pipeline, variant E", [("MSRCR of the RTV output", stage("E", "MSRCR")),
                                 ("\\quad + HE", stage("E", "+HE")),
                                 ("\\quad + bilateral gamma", stage("E", "+gamma")),
                                 ("\\quad + bilateral filter $= C$", stage("E", "+BF")),
                                 ("fused output, ABC", fused("E", "ABC")),
                                 ("fused output, fixed $t$", fused("E", "fixed"))]),
    ]
    width = len(metrics)
    lines = ["\\begin{table}[tbp]\n\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}",
             "\\caption{Quality after each stage of the pipeline. Indented rows apply the named step to the row "
             "above; the main layer does not depend on RTV. Fused outputs: ABC re-run (seed 0) or the fixed ratio "
             "$t$ chosen on the tune set (Section~\\ref{sec:fusion}). Bold: best in the column.}",
             "\\label{tab:ablation}", "\\begin{tabular}{@{}l" + "r" * (width * len(groups)) + "@{}}\n\\toprule",
             "& " + " & ".join(f"\\multicolumn{{{width}}}{{c}}{{{g}}}" for g, _ in groups) + " \\\\",
             " ".join(f"\\cmidrule(lr){{{2 + width * k}-{1 + width * (k + 1)}}}" for k in range(len(groups))),
             "image & " + " & ".join(f"{m} {arrows[m]}" for _ in groups for m in metrics) + " \\\\", "\\midrule"]
    # rows are keyed by position: the two pipeline sections reuse the same row names
    values = [[[mean(fn(s), k) for _, s in groups for k in metrics] for _, fn in block] for _, block in sections]
    cols = list(zip(*[row for block in values for row in block]))
    for (title, block), block_values in zip(sections, values):
        lines.append(f"\\multicolumn{{{1 + width * len(groups)}}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\")
        for (name, _), row in zip(block, block_values):
            cells = []
            for j, v in enumerate(row):
                metric = metrics[j % width]
                s = FMT[metric].format(v)
                cells.append(f"\\textbf{{{s}}}" if v == _best(cols[j], metric) else s)
            lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule\n\\end{tabular}\n\\end{table}\n"]
    return "\n".join(lines)


def tune_table():
    grid = read_csv(RESULTS / "tune_exposure" / "summary.csv")
    lines = ["\\begin{table}[htbp]\n\\centering\\footnotesize",
             "\\caption{Tuning variant E on the 40 tune images (frozen weights). $\\lambda_0$ and $\\sigma_0$ "
             "refer to an input normalised to mean $\\max(R,G,B) = 0.5$. Bold: selected by mean SSIM.}",
             "\\label{tab:tuneE}", "\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule",
             "setting & PSNR & SSIM & LPIPS & NIQE & LOE \\\\", "\\midrule"]
    sel = json.loads((RESULTS / "tune_exposure" / "selected.json").read_text())
    chosen = f"E_{sel['E']['lam']:g}_{sel['E']['sigma']:g}"
    order = sorted((r for r in grid if r["method"].startswith("E_")),
                   key=lambda r: (float(r["method"].split("_")[1]), float(r["method"].split("_")[2])))
    order += [r for r in grid if r["method"].startswith("EC0_")]
    for r in order:
        if r["method"].startswith("E_"):
            _, lam, sig = r["method"].split("_")
            name = f"E, $\\lambda_0 = {lam}$, $\\sigma_0 = {sig}$"
        else:
            name = f"E + C0, $\\rho = {r['method'].split('_')[1].split('@')[0]}$"
        cells = " & ".join(FMT[k].format(r[k]) for k in MAIN)
        if r["method"] == chosen:
            name, cells = f"\\textbf{{{name}}}", " & ".join(f"\\textbf{{{FMT[k].format(r[k])}}}" for k in MAIN)
        lines.append(f"{name} & {cells} \\\\")
    lines += ["\\bottomrule\n\\end{tabular}\n\\end{table}\n"]
    return "\n".join(lines)


def tune_variants_table():
    rows = read_csv(RESULTS / "tune_variants" / "summary.csv")
    sel = json.loads((RESULTS / "tune_variants" / "selected.json").read_text())
    lines = ["\\begin{table}[htbp]\n\\centering\\footnotesize",
             "\\caption{Tuning variants A to D on the 40 tune images (frozen weights) at the two operating points. "
             "C0 rows reuse C's three RTV runs with equal weights.}",
             "\\label{tab:tuneAD}", "\\begin{tabular}{@{}llrrrrr@{}}\n\\toprule",
             "base $(\\lambda, \\sigma)$ & method & PSNR & SSIM & LPIPS & NIQE & LOE \\\\", "\\midrule"]
    fixed = {(r["lam"], r["sigma"]): r for r in read_csv(RESULTS / "grid" / "summary.csv")}
    for lam, sig in ((sel["tuned"]["lam"], sel["tuned"]["sigma"]), (0.01, 3.0)):
        op = f"@{lam:g},{sig:g}"
        f = fixed[(lam, sig)]
        lines.append(f"({lam:g}, {sig:g}) & fixed & " + " & ".join(FMT[k].format(f[k]) for k in MAIN) + " \\\\")
        order = {"A": 0, "B": 1, "C": 2, "C0": 3, "D": 4}
        here = [r for r in rows if r["method"].endswith(op)]
        here.sort(key=lambda r: (order[r["method"].split("_")[0]], float(r["method"].split("@")[0].split("_")[1])))
        for r in here:
            kind, par = r["method"].split("@")[0].split("_")
            symbol = "$\\kappa$" if kind in ("A", "B") else "$\\rho$"
            name = f"{kind}, {symbol} = {par}"
            lines.append(f" & {name} & " + " & ".join(FMT[k].format(r[k]) for k in MAIN) + " \\\\")
        lines.append("\\addlinespace")
    lines[-1] = "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    return "\n".join(lines)


def run(workers):
    print("report tables:")
    _write("tune_ad.tex", tune_variants_table())
    methods = ["default", "none", "A", "B", "C", "C0", "D", "E0", "E", "EC0"]
    for setting in ("rerun", "frozen"):
        place = "tbp" if setting == "rerun" else "htbp"
        blocks = _lol_blocks(setting)
        what = "ABC re-run per method (eval15: mean of 5 seeds)" if setting == "rerun" else \
            "frozen ABC weights of the paper's pipeline"
        _write(f"lol_means_{setting}.tex", means_table(
            blocks, f"Mean metrics on the LOL test sets, {what}. Reference methods (top) have no fusion step. "
            "Bold: best pipeline variant.", f"tab:lol_means_{setting}", placement=place))
        _write(f"lol_paired_{setting}.tex", paired_table(
            blocks, methods, "tuned", ["SSIM", "LPIPS", "LOE"],
            f"Paired differences against the tuned fixed RTV on the LOL test sets, {what}. Bold: Holm-adjusted "
            "Wilcoxon $p < 0.05$; in brackets, images better/worse.", f"tab:lol_paired_{setting}", placement=place))
    v2methods = ["default", "none", "C0", "E0", "E", "EC0"]
    for setting in ("rerun", "frozen"):
        place = "tbp" if setting == "rerun" else "htbp"
        blocks = _v2_blocks(setting)
        what = "ABC run per method (seed 0)" if setting == "rerun" else "frozen weights of the paper's pipeline"
        _write(f"v2_means_{setting}.tex", means_table(
            blocks, f"Mean metrics on LOL-v2, with every setting chosen on LOL-v1; {what}. Bold: best pipeline "
            "variant.", f"tab:v2_means_{setting}", methods=["default", "tuned"] + v2methods[1:], placement=place))
        _write(f"v2_paired_{setting}.tex", paired_table(
            blocks, v2methods, "tuned", ["SSIM", "LPIPS", "LOE"],
            f"Paired differences against the tuned fixed RTV on LOL-v2, {what}. Bold: Holm-adjusted Wilcoxon "
            "$p < 0.05$; in brackets, images better/worse.", f"tab:v2_paired_{setting}", placement=place))
    _write("sweep.tex", sweep_table())
    _write("fusion.tex", fusion_table())
    _write("ablation.tex", ablation_table())
    _write("tune_e.tex", tune_table())
