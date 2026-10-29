"""Reproduce Sun et al. (2022) on the ten images of its tables 3 to 5.

For every image: run the pipeline with the default RTV settings and ABC
(seed 0) under both readings of the compensation layer (chain: MSRCR on the
RTV output; surround: RTV as the MSRCR surround of the input), with the
printed and the flipped bilateral gamma exponent (chain only), and measure
SD/IE/AG of the output under the three readings of the undefined "intensity
correction". ABC is checked against a dense 101 x 101 grid of the same
fitness. Also checks tables 1-2 (IE/SD of the RTV output and of the
Gaussian surround) and the classic SSR/MSR/MSRCR columns of tables 3-5."""

from dataclasses import replace

import numpy as np

from experiments.common import Tee, format_table, out_dir, parallel_map, write_csv
from experiments.paper_tables import TABLES
from lowlight.color import to_uint8
from lowlight.data import PAPER_IMAGES, load_pair, write_rgb
from lowlight.fusion import CORRECTIONS, FusionObjective, fuse
from lowlight.metrics.paper import ie, paper_metrics, sd
from lowlight.pipeline import SunConfig, compensation_layer, default_structure, main_layer, optimise_weights
from lowlight.retinex import gaussian_surround, msr_log, msrcr, simplest_color_balance, ssr_log

NAME = "reproduce_paper10"
GRID = np.linspace(0.0, 1.0, 101)
# (reading, gamma sign) combinations that get a full ABC run
SETTINGS = (("chain", 1.0), ("chain", -1.0), ("surround", 1.0))
# tables 1-2 of the paper: IE / SD of the RTV output and of a Gaussian surround
TABLE12 = {"our485/26": (5.3596, 16.5436, 4.3554, 6.7948), "our485/40": (5.0936, 17.9734, 4.5457, 10.8175),
           "our485/59": (4.7888, 8.8170, 4.0200, 5.7387), "our485/80": (4.7038, 8.1452, 3.2400, 2.7720),
           "our485/112": (4.7922, 9.0849, 2.9727, 2.7177)}


def _key(reading, sign):
    return f"{reading}{'+' if sign > 0 else '-'}"


def _stretch(log_img, balance):
    lo = log_img.min(axis=(0, 1), keepdims=True)
    hi = log_img.max(axis=(0, 1), keepdims=True)
    out = np.clip((log_img - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    return simplest_color_balance(out, 0.01, 0.99) if balance else out


def run_one(image_id):
    low, _ = load_pair(image_id)
    cfg = SunConfig()
    tag = image_id.replace("/", "_")
    d = out_dir(NAME) / "images"
    d.mkdir(exist_ok=True)
    row = {"image": image_id}

    structure = default_structure(low, cfg)
    s8 = to_uint8(255.0 * structure)
    row["rtv_IE"], row["rtv_SD"] = ie(s8), sd(s8)
    g8 = to_uint8(gaussian_surround(low.astype(np.float64), 100))
    row["gauss100_IE"], row["gauss100_SD"] = ie(g8), sd(g8)
    write_rgb(d / f"{tag}_low.png", low)
    write_rgb(d / f"{tag}_rtv.png", s8)

    main = main_layer(low, cfg)
    write_rgb(d / f"{tag}_main.png", main)
    for reading, sign in SETTINGS:
        key = _key(reading, sign)
        comp = compensation_layer(low, structure, replace(cfg, reading=reading, gamma_sign=sign))
        w, best, info = optimise_weights(main, comp, cfg, seed=0)
        row[f"{key}_w1"], row[f"{key}_w2"], row[f"{key}_fitness"] = float(w[0]), float(w[1]), best
        hist = np.asarray(info["history"])
        row[f"{key}_abc_iter"] = int(np.argmax(hist >= hist[-1] - 1e-9)) + 1
        for corr in CORRECTIONS:
            out = fuse(main, comp, w, corr)
            for metric, value in paper_metrics(out).items():
                row[f"{key}_{corr}_{metric}"] = value
        if key == "chain+":
            objective = FusionObjective(main, comp)
            grid = np.array([[objective((a, b)) for b in GRID] for a in GRID])
            k = np.unravel_index(np.argmax(grid), grid.shape)
            row["grid_w1"], row["grid_w2"], row["grid_fitness"] = GRID[k[0]], GRID[k[1]], grid[k]
            np.save(d / f"{tag}_fitness_grid.npy", grid)
            write_rgb(d / f"{tag}_comp.png", comp)
            for corr in CORRECTIONS:
                write_rgb(d / f"{tag}_out_{corr}.png", fuse(main, comp, w, corr))
        if key == "surround+":
            write_rgb(d / f"{tag}_comp_surround.png", comp)

    img_f = low.astype(np.float64) + 1.0
    checks = {"MSRCR": msrcr(low),
              "SSR_stretch": _stretch(ssr_log(img_f, 100), False),
              "MSR_stretch": _stretch(msr_log(img_f, (15, 80, 250)), False)}
    for name, img in checks.items():
        for metric, value in paper_metrics(img).items():
            row[f"{name}_{metric}"] = value
    write_rgb(d / f"{tag}_msrcr.png", checks["MSRCR"])
    return row


def summarise(rows, d):
    n = len(rows)
    lines = ["pipeline output vs the paper's tables 3-5 ('method of this paper'), mean over the 10 images"]
    header = ["reading", "gamma", "correction", "metric", "ours", "paper", "mean |diff|", "max |diff|"]
    table = []
    for reading, sign in SETTINGS:
        key = _key(reading, sign)
        for corr in CORRECTIONS:
            for metric in ("SD", "IE", "AG"):
                ours = np.array([r[f"{key}_{corr}_{metric}"] for r in rows])
                paper = np.array(TABLES[metric]["paper"][:n])
                diff = np.abs(ours - paper)
                table.append([reading, "printed" if sign > 0 else "flipped", corr, metric, float(ours.mean()),
                              float(paper.mean()), float(diff.mean()), float(diff.max())])
    lines.append(format_table(header, table))

    lines.append("\nclassic baselines vs the paper's columns (rows with a difference > 1e-3 are listed)")
    table = []
    for name, ref in (("MSRCR", "MSRCR"), ("SSR_stretch", "SSR"), ("MSR_stretch", "MSR")):
        for metric in ("SD", "IE", "AG"):
            ours = np.array([r[f"{name}_{metric}"] for r in rows])
            paper = np.array(TABLES[metric][ref][:n])
            off = [f"row {k}: {ours[k]:.4f} vs {paper[k]}" for k in range(n) if abs(ours[k] - paper[k]) > 1e-3]
            table.append([name, metric, float(np.abs(ours - paper).max() if not off else 0.0) if not off else "-",
                          "; ".join(off) or "all rows match to 1e-3"])
    lines.append(format_table(["ours", "metric", "max |diff|", "mismatching rows"], table))

    lines.append("\ntables 1-2: IE / SD of the RTV output (lambda 0.01, sigma 3) and of the sigma-100 Gaussian surround")
    table = []
    for r in rows:
        if r["image"] in TABLE12:
            p = TABLE12[r["image"]]
            table.append([r["image"], r["rtv_IE"], p[0], r["rtv_SD"], p[1], r["gauss100_IE"], p[2],
                          r["gauss100_SD"], p[3]])
    lines.append(format_table(["image", "rtv IE", "paper", "rtv SD", "paper", "gauss IE", "paper", "gauss SD",
                               "paper"], table))

    lines.append("\nABC (seed 0, chain reading) vs the best point of a 101 x 101 grid of the same fitness")
    table = [[r["image"], r["chain+_w1"], r["chain+_w2"], r["chain+_fitness"], r["grid_w1"], r["grid_w2"],
              r["grid_fitness"], r["chain+_abc_iter"]] for r in rows]
    lines.append(format_table(["image", "abc w1", "abc w2", "abc fit", "grid w1", "grid w2", "grid fit",
                               "last gain at iter"], table))
    text = "\n".join(lines)
    (d / "summary.txt").write_text(text + "\n")
    print(text)


def run(workers):
    d = out_dir(NAME)
    with Tee(d / "log.txt"):
        print(f"{NAME}: {len(PAPER_IMAGES)} images, {workers} workers")
        rows = parallel_map(run_one, PAPER_IMAGES, workers, NAME)
        write_csv(d / "per_image.csv", rows)
        summarise(rows, d)
