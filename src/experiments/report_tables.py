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
PIPELINE = ["default", "tuned", "none", "A", "B", "C", "C0", "D", "E0", "E", "EC0", "N", "NC0"]
LABEL = {"default": "paper's RTV (0.01, 3)", "tuned": "tuned fixed (0.001, 0.5)", "none": "no RTV",
         "A": "A illumination-adaptive", "B": "B texture-adaptive", "C": "C multi-scale",
         "C0": "C0 multi-scale, equal", "D": "D = C + B", "E0": "E0 exposure-norm., untuned",
         "E": "E exposure-normalised", "EC0": "E + C0", "N": "N noise-aware", "NC0": "N + C0",
         "input": "input", "HE": "HE", "MSRCR": "MSRCR",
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
    methods = ["default", "tuned", "C0", "E0", "E", "EC0", "N"]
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
    names = {"eval15": "eval15", "holdout": "holdout", "v2real": "LOL-v2 real", "v2syn": "LOL-v2 synth.",
             "sice": "SICE Part 1"}
    rules = ("ABC", "fixed", "noise", "oracle")
    lines = ["\\begin{table}[tbp]\n\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}",
             "\\caption{Choosing the fusion ratio $t = w_1/(w_1 + w_2)$: ABC (re-run, seed 0); one fixed $t$ per method "
             "chosen on the tune set; the noise-aware $t$ of Section~\\ref{sec:noise}, fitted on the tune set; and "
             "the per-image $t$ with the best SSIM (oracle, an upper bound). Bold: differs from ABC with Holm "
             "$p < 0.05$ (over the four tests of a row); in brackets, images better/worse than with ABC.}",
             "\\label{tab:fusion}", "\\begin{tabular}{@{}ll" + "r" * 8 + "@{}}\n\\toprule",
             "& & \\multicolumn{4}{c}{SSIM $\\uparrow$} & \\multicolumn{4}{c}{LPIPS $\\downarrow$} \\\\",
             "\\cmidrule(lr){3-6} \\cmidrule(lr){7-10}",
             "set & method & " + " & ".join(["ABC", "fixed $t$", "noise $t$", "oracle"] * 2) + " \\\\", "\\midrule"]
    for split in names:
        for m in ("tuned", "N", "NC0"):
            by = {}
            for r in rows:
                if r["split"] == split and r["method"] == m:
                    by.setdefault(r["rule"], {})[r["image"]] = r
            if any(rule not in by for rule in rules):
                continue
            images = sorted(by["ABC"])
            tests = {(rule, metric): paired([by[rule][i][metric] for i in images],
                                            [by["ABC"][i][metric] for i in images], HIGHER_IS_BETTER[metric])
                     for rule in ("fixed", "noise") for metric in ("SSIM", "LPIPS")}
            p_holm = dict(zip(tests, holm([t["p"] for t in tests.values()])))
            cells = []
            for metric in ("SSIM", "LPIPS"):
                for rule in rules:
                    s = FMT[metric].format(np.mean([by[rule][i][metric] for i in images]))
                    if rule in ("fixed", "noise"):
                        t = tests[(rule, metric)]
                        s = f"\\textbf{{{s}}}" if p_holm[(rule, metric)] < 0.05 else s
                        s += f" {{\\tiny({t['wins']}/{t['losses']})}}"
                    cells.append(s)
            lines.append(f"{names[split]} & {LABEL[m]} & " + " & ".join(cells) + " \\\\")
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
                                       ("fused output, fixed $t$", fused("tuned", "fixed")),
                                       ("fused output, noise-aware $t$", fused("tuned", "noise"))]),
        ("pipeline, variant E", [("MSRCR of the RTV output", stage("E", "MSRCR")),
                                 ("\\quad + HE", stage("E", "+HE")),
                                 ("\\quad + bilateral gamma", stage("E", "+gamma")),
                                 ("\\quad + bilateral filter $= C$", stage("E", "+BF")),
                                 ("fused output, ABC", fused("E", "ABC")),
                                 ("fused output, fixed $t$", fused("E", "fixed")),
                                 ("fused output, noise-aware $t$", fused("E", "noise"))]),
        ("pipeline, variant N", [("MSRCR of the RTV output", stage("N", "MSRCR")),
                                 ("\\quad + HE", stage("N", "+HE")),
                                 ("\\quad + bilateral gamma", stage("N", "+gamma")),
                                 ("\\quad + bilateral filter $= C$", stage("N", "+BF")),
                                 ("fused output, ABC", fused("N", "ABC")),
                                 ("fused output, fixed $t$", fused("N", "fixed")),
                                 ("fused output, noise-aware $t$", fused("N", "noise"))]),
    ]
    width = len(metrics)
    lines = ["\\begin{table}[tbp]\n\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}",
             "\\caption{Quality after each stage of the pipeline. Indented rows apply the named step to the row "
             "above; the main layer does not depend on RTV. Fused outputs: ABC re-run (seed 0), the fixed ratio "
             "$t$ chosen on the tune set (Section~\\ref{sec:fusion}) or the noise-aware $t$ "
             "(Section~\\ref{sec:noise}). Bold: best in the column.}",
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


def sice_table():
    rows = read_csv(RESULTS / "sice" / "per_image.csv")
    groups = [("pipeline, ABC run per method", "pipeline", ["default", "tuned", "E", "N"]),
              ("MSRCR of the RTV output", "MSRCR stage", ["tuned", "E", "N"]),
              ("reference methods", "reference", ["HE", "MSRCR", "LIME", "Zero-DCE"])]
    n = len({r["image"] for r in rows})
    lines = ["\\begin{table}[tbp]\n\\centering\\footnotesize",
             f"\\caption{{SICE Part 1: {n} real under-exposed shots of 47 scenes, area-downscaled to a 600-pixel long "
             "side; every setting chosen on LOL, nothing tuned on SICE. Bold: best in the column.}",
             "\\label{tab:sice}", "\\begin{tabular}{@{}l" + "r" * len(MAIN) + "@{}}\n\\toprule",
             "method & " + " & ".join(MAIN) + " \\\\", "\\midrule"]
    values = []
    for title, kind, methods in groups:
        for m in methods:
            sel = [r for r in rows if r["output"] == kind and r["method"] == m]
            values.append((title, m, [float(np.mean([r[k] for r in sel])) for k in MAIN]))
    cols = list(zip(*[v for _, _, v in values]))
    current = None
    for title, m, vals in values:
        if title != current:
            lines.append(f"\\multicolumn{{{1 + len(MAIN)}}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\")
            current = title
        cells = []
        for j, v in enumerate(vals):
            s_ = FMT[MAIN[j]].format(v)
            cells.append(f"\\textbf{{{s_}}}" if v == _best(cols[j], MAIN[j]) else s_)
        lines.append(f"\\quad {LABEL.get(m, m)} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule\n\\end{tabular}\n\\end{table}\n"]
    return "\n".join(lines)


COMMAND = ["sun2022", "sun2022-tuned", "pipeline-n", "msrcr-n", "msrcr-auto", "he", "msrcr", "lime", "zero-dce"]
COMMAND_SETS = [("LOL-v1 test", ("eval15", "holdout")), ("LOL-v2 real", ("v2real",)),
                ("LOL-v2 synth.", ("v2syn",)), ("SICE Part 1", ("sice",)), ("SICE Part 2", ("sice2",))]


def command_rows():
    """per-image rows of every method of the lowlight command on every test set, from the experiments
    that ran the same code (ABC with seed 0, as the command runs it)."""
    out = []

    def add(method, rows, split=None):
        out.extend({"method": method, "image": r["image"], "split": split or r["split"], **{k: r[k] for k in MAIN}}
                   for r in rows)

    abc = [r for split in ("eval15", "holdout") for r in read_csv(RESULTS / "evaluate" / f"rerun_{split}.csv")
           if r["seed"] == 0] + read_csv(RESULTS / "cross_dataset" / "rerun_per_image.csv")
    sice = read_csv(RESULTS / "sice" / "per_image.csv")
    stages = read_csv(RESULTS / "stage_ablation" / "per_image.csv")
    others = read_csv(RESULTS / "other_methods" / "per_image.csv")
    for name, m in (("sun2022", "default"), ("sun2022-tuned", "tuned")):
        add(name, [r for r in abc if r["method"] == m])
        add(name, [r for r in sice if r["method"] == m and r["output"] == "pipeline"], "sice")
    add("pipeline-n", [r for r in read_csv(RESULTS / "fusion_analysis" / "per_image.csv")
                       if r["method"] == "N" and r["rule"] == "noise"])
    add("msrcr-n", [r for r in stages if r["method"] == "N" and r["stage"] == "MSRCR"])
    add("msrcr-n", [r for r in sice if r["method"] == "N" and r["output"] == "MSRCR stage"], "sice")
    for name, m in (("he", "HE"), ("msrcr", "MSRCR"), ("lime", "LIME"), ("zero-dce", "Zero-DCE")):
        add(name, [r for r in others if r["method"] == m])
        add(name, [r for r in sice if r["method"] == m and r["output"] == "reference"], "sice")
    path2 = RESULTS / "sice2" / "per_image.csv"
    if path2.exists():  # run through lowlight.api, method names as in the command
        rows2 = read_csv(path2)
        for name in COMMAND:
            add(name, [r for r in rows2 if r["method"] == name], "sice2")
    for r in _switch_rows():  # fifth amendment, run through lowlight.api on every test set
        add("msrcr-auto", [r], _switch_split(r["image"]))
    return out


def _switch_rows():
    path = RESULTS / "switch" / "per_image.csv"
    return read_csv(path) if path.exists() else []


def _switch_split(image_id):
    return {"our485": "holdout"}.get(image_id.split("/")[0], image_id.split("/")[0])


def command_table(default):
    rows = command_rows()
    metrics = ["SSIM", "LPIPS", "LOE"]
    sets = [(t, sp) for t, sp in COMMAND_SETS  # only collections on which every method has been run
            if all(any(r["split"] in sp and r["method"] == m for r in rows) for m in COMMAND)]
    arrows = {"SSIM": "$\\uparrow$", "LPIPS": "$\\downarrow$", "NIQE": "$\\downarrow$", "LOE": "$\\downarrow$"}
    mean = {}
    for name in COMMAND:
        for title, splits_ in sets:
            sel = [r for r in rows if r["method"] == name and r["split"] in splits_]
            mean[(name, title)] = {k: float(np.mean([r[k] for r in sel])) for k in metrics}
            mean[(name, title)]["n"] = len(sel)
    seconds = {r["stage"].split()[-1]: r["seconds"] for r in read_csv(RESULTS / "runtime" / "stages.csv")
               if r["stage"].startswith("lowlight enhance")}
    switch_time = {r["routed"]: r["seconds"] for r in read_csv(RESULTS / "switch" / "runtime.csv")}
    sizes = {title: {mean[(name, title)]["n"] for name in COMMAND} for title, _ in sets}
    if any(len(v) != 1 for v in sizes.values()):
        raise RuntimeError(f"methods were scored on different images: {sizes}")
    head1 = " & ".join(f"\\multicolumn{{{len(metrics)}}}{{c}}{{{t} (n = {sizes[t].pop()})}}" for t, _ in sets)
    rules = " ".join(f"\\cmidrule(lr){{{3 + k * len(metrics)}-{2 + (k + 1) * len(metrics)}}}"
                     for k in range(len(sets)))
    lines = ["\\begin{table}[tbp]\n\\centering\\scriptsize\\setlength{\\tabcolsep}{2pt}",
             "\\caption{Every method of the \\texttt{lowlight} command on every test set (means; ABC with seed 0, as "
             f"the command runs it): \\texttt{{sun2022}}, the reproduced pipeline with the paper's RTV; "
             "\\texttt{sun2022-tuned}, with the tuned fixed RTV; \\texttt{pipeline-n}, with N and the noise-aware "
             "fusion ratio; \\texttt{msrcr-n}, its first stage alone; \\texttt{msrcr-auto}, \\texttt{msrcr-n} or, "
             "for inputs whose noise is below the threshold, MSRCR of the input; and the four reference methods. "
             f"The default, \\texttt{{{default}}}, was selected on the mixed tune set of the fifth amendment. Zero-DCE "
             "was trained on SICE Part~1, from which our Part 1 shots come; Part 2 is held out for every method. "
             "Time: seconds for one $600 \\times 400$ image, one process (\\texttt{msrcr-auto}: on an image that "
             "keeps RTV / one that skips it). Bold: best in the column.}",
             "\\label{tab:command}",
             "\\begin{tabular}{@{}lr" + "r" * len(metrics) * len(sets) + "@{}}\n\\toprule",
             f"& & {head1} \\\\", rules,
             "method & time & " + " & ".join(f"{m}{arrows[m]}" for _ in sets for m in metrics) + " \\\\",
             "\\midrule"]
    for name in COMMAND:
        cells = []
        for title, _ in sets:
            for k in metrics:
                v = mean[(name, title)][k]
                s_ = FMT[k].format(v)
                best = _best((mean[(other, title)][k] for other in COMMAND), k)
                cells.append(f"\\textbf{{{s_}}}" if v == best else s_)
        if name == "msrcr-auto":
            time = f"{switch_time['msrcr-n']:.1f} / {switch_time['msrcr']:.1f}"
        else:
            time = f"{seconds[name]:.1f}" if seconds[name] >= 0.1 else "$<$0.1"
        lines.append(f"\\texttt{{{name}}} & {time} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule\n\\end{tabular}\n\\end{table}\n"]
    return "\n".join(lines)


PAPER_SETS = [("LOL-v1 test", ("eval15", "our485")), ("LOL-v2 real", ("v2real",)),
              ("LOL-v2 synth.", ("v2syn",)), ("SICE Part 1", ("sice",)), ("SICE Part 2", ("sice2",))]
# SICE Part 2 rows (experiments.sice2) for the paper table's method keys
PAPER_SICE2 = {"default": "sun2022", "tuned": "sun2022-tuned", "E": "pipeline E (ABC)", "N": "pipeline N (ABC)",
               "pipeline-n": "pipeline-n", "msrcr-n": "msrcr-n", "MSRCR": "msrcr", "LIME": "lime",
               "Zero-DCE": "zero-dce"}


def paper_rows():
    """per-image SSIM and LPIPS of the methods in the short paper's main table (ABC seed 0)."""
    out = []

    def add(name, rows):
        out.extend({"name": name, "set": r["image"].split("/")[0], "SSIM": r["SSIM"], "LPIPS": r["LPIPS"]}
                   for r in rows)

    rerun = [r for st in ("evaluate", "evaluate_exposure", "evaluate_noise") for split in ("eval15", "holdout")
             for r in read_csv(RESULTS / st / f"rerun_{split}.csv") if r["seed"] == 0]
    rerun += [r for st in ("cross_dataset", "cross_dataset_noise")
              for r in read_csv(RESULTS / st / "rerun_per_image.csv")]
    sice = read_csv(RESULTS / "sice" / "per_image.csv")
    for m in ("default", "tuned", "C0", "E", "N", "NC0"):
        add(m, [r for r in rerun if r["method"] == m])
        add(m, [r for r in sice if r["method"] == m and r["output"] == "pipeline"])
    add("pipeline-n", [r for r in read_csv(RESULTS / "fusion_analysis" / "per_image.csv")
                       if r["method"] == "N" and r["rule"] == "noise"])
    add("msrcr-n", [r for r in read_csv(RESULTS / "stage_ablation" / "per_image.csv")
                    if r["method"] == "N" and r["stage"] == "MSRCR"])
    add("msrcr-n", [r for r in sice if r["method"] == "N" and r["output"] == "MSRCR stage"])
    for m in ("MSRCR", "LIME", "Zero-DCE"):
        add(m, [r for r in read_csv(RESULTS / "other_methods" / "per_image.csv") if r["method"] == m])
        add(m, [r for r in sice if r["method"] == m and r["output"] == "reference"])
    path2 = RESULTS / "sice2" / "per_image.csv"
    if path2.exists():
        rows2 = read_csv(path2)
        for key, name in PAPER_SICE2.items():
            add(key, [r for r in rows2 if r["method"] == name])
    add("msrcr-auto", _switch_rows())
    return out


def paper_table():
    rows = paper_rows()
    sets = [(t, sp) for t, sp in PAPER_SETS if any(r["set"] in sp for r in rows)]
    groups = [("pipeline, ABC run per method", ["default", "tuned", "C0", "E", "N", "NC0"]),
              ("pipeline with N, fusion ratio from the noise level", ["pipeline-n"]),
              ("first stage only: MSRCR of N's RTV output", ["msrcr-n"]),
              ("the same, RTV skipped below a noise threshold", ["msrcr-auto"]),
              ("reference methods", ["MSRCR", "LIME", "Zero-DCE"])]
    label = {**LABEL, "pipeline-n": "N, noise-aware $t$", "msrcr-n": "MSRCR of N",
             "msrcr-auto": "MSRCR of N or of the input"}
    mean, size = {}, {}
    for _, names in groups:
        for m in names:
            for title, splits_ in sets:
                sel = [r for r in rows if r["name"] == m and r["set"] in splits_]
                if sel:
                    mean[(m, title)] = {k: float(np.mean([r[k] for r in sel])) for k in ("SSIM", "LPIPS")}
                    size.setdefault(title, set()).add(len(sel))
    if any(len(v) != 1 for v in size.values()):
        raise RuntimeError(f"methods were scored on different images: {size}")
    lines = ["\\begin{table}[tbp]\n\\centering\\footnotesize",
             "\\caption{Mean SSIM and LPIPS on the test collections; every setting chosen on the 40 LOL tune "
             "images, the noise threshold on these and 40 clean LOL-v2 synthetic training pairs. Pipelines: ABC with "
             "seed 0; C0 and N+C0 were not run on SICE. Zero-DCE was trained on SICE "
             "Part~1, from which our Part 1 shots come; Part 2 is held out for every method. Bold: best in the "
             "column.}",
             "\\label{tab:paper_main}",
             "\\begin{tabular}{@{}l" + "rr" * len(sets) + "@{}}\n\\toprule",
             "& " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{t} ({size[t].pop()})}}" for t, _ in sets) + " \\\\",
             " ".join(f"\\cmidrule(lr){{{2 + 2 * k}-{3 + 2 * k}}}" for k in range(len(sets))),
             "method & " + " & ".join("SSIM$\\uparrow$ & LPIPS$\\downarrow$" for _ in sets) + " \\\\",
             "\\midrule"]
    for title, names in groups:
        lines.append(f"\\multicolumn{{{1 + 2 * len(sets)}}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\")
        for m in names:
            cells = []
            for t, _ in sets:
                for k in ("SSIM", "LPIPS"):
                    if (m, t) not in mean:
                        cells.append("--")
                        continue
                    v = mean[(m, t)][k]
                    best = _best((x[k] for (mm, tt), x in mean.items() if tt == t), k)
                    s_ = FMT[k].format(v)
                    cells.append(f"\\textbf{{{s_}}}" if v == best else s_)
            lines.append(f"\\quad {label[m]} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule\n\\end{tabular}\n\\end{table}\n"]
    return "\n".join(lines)


SWITCH_SETS = [("lol", "LOL-v1 test"), ("v2real", "LOL-v2 real"), ("v2syn", "LOL-v2 synth."), ("sice", "SICE Part 1"),
               ("sice2", "SICE Part 2")]


def switch_table():
    """fifth amendment: routing of msrcr-auto, its means next to msrcr-n and MSRCR of the input, and the
    planned paired tests against msrcr-n."""
    rows = read_csv(RESULTS / "switch" / "per_image.csv")
    means = {(r["set"], r["method"]): r for r in read_csv(RESULTS / "switch" / "means.csv")}
    tests = {(r["set"], r["metric"]): r for r in read_csv(RESULTS / "switch" / "comparisons.csv")
             if r["comparison"] == "msrcr-auto - msrcr-n"}
    lines = ["\\begin{table}[tbp]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}",
             "\\caption{Skipping RTV below a noise threshold ($\\tau = 0.0154$, chosen on the mixed tune set). "
             "Skipped: images sent to MSRCR of the input. Means of \\texttt{msrcr-n} (MSRCR of N's RTV output), "
             "\\texttt{msrcr-auto} and MSRCR of the input, and the paired difference \\texttt{msrcr-auto} minus "
             "\\texttt{msrcr-n} (in brackets: images better/worse; bold: Holm-adjusted Wilcoxon $p < 0.05$ over "
             "the five sets).}",
             "\\label{tab:switch}",
             "\\begin{tabular}{@{}lrrrrrrrrrr@{}}\n\\toprule",
             "& & & \\multicolumn{2}{c}{\\texttt{msrcr-n}} & \\multicolumn{2}{c}{\\texttt{msrcr-auto}} & "
             "\\multicolumn{2}{c}{MSRCR} & \\multicolumn{2}{c}{difference} \\\\",
             "\\cmidrule(lr){4-5} \\cmidrule(lr){6-7} \\cmidrule(lr){8-9} \\cmidrule(lr){10-11}",
             "set & n & skipped & SSIM & LPIPS & SSIM & LPIPS & SSIM & LPIPS & SSIM & LPIPS \\\\",
             "\\midrule"]
    for key, title in SWITCH_SETS:
        sel = [r for r in rows if r["split"] == key]
        cells = [title, str(len(sel)), str(sum(r["routed"] == "msrcr" for r in sel))]
        for m in ("msrcr-n", "msrcr-auto", "msrcr"):
            cells += [FMT[k].format(means[(key, m)][k]) for k in ("SSIM", "LPIPS")]
        for k in ("SSIM", "LPIPS"):
            t = tests[(key, k)]
            d = _minus(float(t["mean_diff"]) if abs(float(t["mean_diff"])) >= 5e-5 else 0.0)
            d = d if d.startswith("\u2212") else "+" + d
            d = f"\\textbf{{{d}}}" if float(t["p_holm"]) < 0.05 else d
            cells.append(f"{d} ({int(t['wins'])}/{int(t['losses'])})")
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule\n\\end{tabular}\n\\end{table}\n"]
    return "\n".join(lines)


def _minus(x, d=4):
    return f"{x:.{d}f}".replace("-", "\u2212")


def drop_table(csv_name, families, names, caption, label):
    """quality lost from the brightest to the darkest shot of a scene or sequence (stats_extension)."""
    rows = read_csv(RESULTS / "stats_extension" / csv_name)
    by = {(r["metric"], r["method"]): r for r in rows}
    lines = ["\\begin{table}[tbp]\n\\centering\\footnotesize", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\begin{tabular}{@{}lrrrr@{}}\n\\toprule",
             "& \\multicolumn{2}{c}{SSIM} & \\multicolumn{2}{c}{LPIPS} \\\\",
             "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}",
             "method & drop & difference & drop & difference \\\\", "\\midrule"]
    for ref, methods in families:
        if ("SSIM", methods[0]) not in by:
            continue
        lines.append(f"{names[ref]} & {_minus(by[('SSIM', methods[0])]['reference_mean_drop'])} & & "
                     f"{_minus(by[('LPIPS', methods[0])]['reference_mean_drop'])} & \\\\")
        for m in methods:
            cells = []
            for metric in ("SSIM", "LPIPS"):
                r = by[(metric, m)]
                d = f"{r['mean_diff']:+.4f}".replace("-", "\u2212")
                d = f"\\textbf{{{d}}}" if r["p_holm"] < 0.05 else d
                cells += [_minus(r["mean_drop"]), f"{d} {{\\scriptsize({int(r['wins'])}/{int(r['losses'])})}}"]
            lines.append(f"\\quad {names[m]} & " + " & ".join(cells) + " \\\\")
        lines.append("\\addlinespace")
    lines[-1] = "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    return "\n".join(lines)


DROP_NOTE = ("(mean over {what}; positive is worse when darker). Differences are against the first row of each "
             "block; bold: Holm $p < 0.05$ within the block; in brackets, {what} with a smaller/larger drop.")


def sice_drop_table():
    n = int(read_csv(RESULTS / "stats_extension" / "sice_exposure_drop.csv")[0]["n_scenes"])
    names = {"default": LABEL["default"], "tuned": LABEL["tuned"], "E": LABEL["E"], "N": LABEL["N"],
             "MSRCR(N)": "first stage: MSRCR of N", "MSRCR": "MSRCR of the input", "HE": "HE", "LIME": "LIME",
             "Zero-DCE": "Zero-DCE"}
    return drop_table("sice_exposure_drop.csv", (("tuned", ("default", "E", "N")),
                                                 ("MSRCR(N)", ("MSRCR", "HE", "LIME", "Zero-DCE"))), names,
                      f"SICE Part 1, {n} scenes with two or more kept shots: quality lost from the brightest to the "
                      "darkest kept shot of a scene " + DROP_NOTE.format(what="scenes"), "tab:sice_drop")


def sice2_drop_table():
    rows = read_csv(RESULTS / "stats_extension" / "sice2_exposure_drop.csv")
    names = {"sun2022": LABEL["default"], "sun2022-tuned": LABEL["tuned"], "pipeline E (ABC)": LABEL["E"],
             "pipeline N (ABC)": LABEL["N"], "msrcr-n": "first stage: MSRCR of N", "msrcr": "MSRCR of the input",
             "he": "HE", "lime": "LIME", "zero-dce": "Zero-DCE"}
    return drop_table("sice2_exposure_drop.csv", (("sun2022-tuned", ("sun2022", "pipeline E (ABC)", "pipeline N (ABC)")),
                                                  ("msrcr-n", ("msrcr", "he", "lime", "zero-dce"))), names,
                      f"SICE Part 2, {int(rows[0]['n_scenes'])} sequences, a median exposure ratio of "
                      f"{rows[0]['median_exposure_ratio']:.2f}: quality lost from the brightest to the darkest "
                      "selected shot " + DROP_NOTE.format(what="sequences"), "tab:sice2_drop")


SICE2_GROUPS = [("pipelines with ABC (seed 0)", [("sun2022", LABEL["default"]), ("sun2022-tuned", LABEL["tuned"]),
                                                 ("pipeline E (ABC)", LABEL["E"]), ("pipeline N (ABC)", LABEL["N"])]),
                ("pipeline with N, fusion ratio from the noise level", [("pipeline-n", "N, noise-aware $t$")]),
                ("first stage only: MSRCR of the RTV output", [("first stage tuned", LABEL["tuned"]),
                                                               ("first stage E", LABEL["E"]),
                                                               ("msrcr-n", "N (the command's default)"),
                                                               ("msrcr-n, previous estimate", "N, estimate before the fix")]),
                ("reference methods", [("he", "HE"), ("msrcr", "MSRCR"), ("lime", "LIME"), ("zero-dce", "Zero-DCE")])]


def sice2_table():
    rows = read_csv(RESULTS / "sice2" / "per_image.csv")
    n = len({r["image"] for r in rows})
    lines = ["\\begin{table}[tbp]\n\\centering\\footnotesize",
             f"\\caption{{SICE Part 2, the held-out multi-exposure test: {n} shots of "
             f"{len({r['sequence'] for r in rows})} sequences selected by Zero-DCE's test rule, area-downscaled to a "
             "600-pixel long side. Nothing was tuned on SICE, and neither our methods nor Zero-DCE were trained on "
             "Part 2. Bold: best in the column.}", "\\label{tab:sice2}",
             "\\begin{tabular}{@{}l" + "r" * len(MAIN) + "@{}}\n\\toprule",
             "method & " + " & ".join(MAIN) + " \\\\", "\\midrule"]
    values = []
    for title, methods in SICE2_GROUPS:
        for m, name in methods:
            sel = [r for r in rows if r["method"] == m]
            if sel:
                values.append((title, name, [float(np.mean([r[k] for r in sel])) for k in MAIN]))
    cols = list(zip(*[v for _, _, v in values]))
    current = None
    for title, name, vals in values:
        if title != current:
            lines.append(f"\\multicolumn{{{1 + len(MAIN)}}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\")
            current = title
        cells = []
        for j, v in enumerate(vals):
            s_ = FMT[MAIN[j]].format(v)
            cells.append(f"\\textbf{{{s_}}}" if v == _best(cols[j], MAIN[j]) else s_)
        lines.append(f"\\quad {name} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule\n\\end{tabular}\n\\end{table}\n"]
    return "\n".join(lines)


def noise_fix_table():
    rows = read_csv(RESULTS / "noise_fix" / "compare.csv")
    names = {"tune": "tune", "eval15": "eval15", "holdout": "holdout", "v2real": "LOL-v2 real",
             "v2syn": "LOL-v2 synth.", "sice": "SICE Part 1"}
    lines = ["\\begin{table}[tbp]\n\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}",
             "\\caption{N's outputs before and after the noise estimate left out fully clipped windows (fourth "
             "amendment): mean over each set, and the paired difference after minus before on the images whose estimate "
             "moved by more than 1\\% (bold: Holm $p < 0.05$; in brackets, images better/worse).}",
             "\\label{tab:noise_fix}", "\\begin{tabular}{@{}llrrrrrrr@{}}\n\\toprule",
             "& & & \\multicolumn{3}{c}{SSIM} & \\multicolumn{3}{c}{LPIPS} \\\\",
             "\\cmidrule(lr){4-6} \\cmidrule(lr){7-9}",
             "output & set & moved & before & after & moved: after $-$ before & before & after & moved: after $-$ before "
             "\\\\", "\\midrule"]
    by = {(r["output"], r["set"], r["metric"]): r for r in rows}
    for output in ("first stage N", "pipeline N (ABC)", "pipeline N, noise-aware t"):
        for key, name in names.items():
            if (output, key, "SSIM") not in by:
                continue
            cells = []
            for metric in ("SSIM", "LPIPS"):
                r = by[(output, key, metric)]
                diff = "--"
                if r.get("moved_p_holm", "") != "":
                    d = f"{r['moved_mean_diff']:+.4f}".replace("-", "\u2212")
                    d = f"\\textbf{{{d}}}" if r["moved_p_holm"] < 0.05 else d
                    diff = f"{d} {{\\tiny({int(r['moved_wins'])}/{int(r['moved_losses'])})}}"
                cells += [FMT[metric].format(r["before"]), FMT[metric].format(r["after"]), diff]
            lines.append(f"{output.replace(', noise-aware t', ', noise-aware $t$')} & {name} & "
                         f"{int(by[(output, key, 'SSIM')]['n_moved'])} & " + " & ".join(cells) + " \\\\")
        lines.append("\\addlinespace")
    lines[-1] = "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    return "\n".join(lines)


def tune_noise_table():
    rows = read_csv(RESULTS / "tune_noise" / "summary.csv")
    sel = json.loads((RESULTS / "tune_noise" / "selected.json").read_text())
    e = {r["method"]: r for r in read_csv(RESULTS / "tune_exposure" / "summary.csv")}
    lam, sig = sel["N"]["lam"], sel["N"]["sigma"]
    lines = ["\\begin{table}[htbp]\n\\centering\\footnotesize",
             f"\\caption{{Tuning variant N on the 40 tune images (frozen weights), at E's $(\\lambda_0, \\sigma_0) = "
             f"({lam:g}, {sig:g})$ with $s_{{\\mathrm{{ref}}}} = {sel['sigma_ref']:.4f}$, the median noise of the "
             "normalised tune inputs. $\\gamma = 0$ is variant E. Bold: selected by mean SSIM.}",
             "\\label{tab:tuneN}", "\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule",
             "setting & PSNR & SSIM & LPIPS & NIQE & LOE \\\\", "\\midrule"]
    entries = [("E ($\\gamma = 0$)", e[f"E_{lam:g}_{sig:g}"])]
    entries += [(f"N, $\\gamma = {r['method'].split('_')[1]}$", r) for r in rows if r["method"].startswith("N_")]
    entries += [("N + C0", r) for r in rows if r["method"] == "NC0"]
    for name, r in entries:
        cells = " & ".join(FMT[k].format(r[k]) for k in MAIN)
        if name.startswith(f"N, $\\gamma = {sel['N']['gamma']:g}$"):
            name = f"\\textbf{{{name}}}"
            cells = " & ".join(f"\\textbf{{{FMT[k].format(r[k])}}}" for k in MAIN)
        lines.append(f"{name} & {cells} \\\\")
    lines += ["\\bottomrule\n\\end{tabular}\n\\end{table}\n"]
    return "\n".join(lines)


def run(workers):
    print("report tables:")
    if (RESULTS / "sice" / "per_image.csv").exists():
        _write("sice.tex", sice_table())
    if (RESULTS / "stats_extension" / "sice_exposure_drop.csv").exists():
        _write("sice_drop.tex", sice_drop_table())
    if (RESULTS / "sice2" / "per_image.csv").exists():
        _write("sice2.tex", sice2_table())
    if (RESULTS / "stats_extension" / "sice2_exposure_drop.csv").exists():
        _write("sice2_drop.tex", sice2_drop_table())
    if (RESULTS / "noise_fix" / "compare.csv").exists():
        _write("noise_fix.tex", noise_fix_table())
    if (RESULTS / "tune_noise" / "summary.csv").exists():
        _write("tune_n.tex", tune_noise_table())
    if (RESULTS / "switch" / "per_image.csv").exists():
        _write("switch.tex", switch_table())
        default = json.loads((RESULTS / "switch" / "selected.json").read_text())["default"]
        _write("command.tex", command_table(default))
        _write("paper_main.tex", paper_table())
    _write("tune_ad.tex", tune_variants_table())
    methods = ["default", "none", "A", "B", "C", "C0", "D", "E0", "E", "EC0", "N", "NC0"]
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
    v2methods = ["default", "none", "C0", "E0", "E", "EC0", "N", "NC0"]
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
