"""Figures and image panels for report/report.tex and report/paper.tex.

Every plot has at most two panels side by side, and photographs are written as
separate files so the LaTeX source places at most two per row. Plots follow
figures.py: one sans-serif font, dark ink, greys for the reference methods and
one accent colour (in three line styles) for the exposure-normalised variants;
lines are labelled directly, so colour never carries identity alone."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from experiments.common import RESULTS, ROOT, read_csv  # noqa: E402
from experiments.figures import ACCENT, INK, MUTED, SEQ  # noqa: E402  (also sets rcParams)
from experiments.paper_tables import TABLES  # noqa: E402
from lowlight.color import to_uint8  # noqa: E402
from lowlight.data import PAPER_IMAGES, load_pair, read_rgb  # noqa: E402
from lowlight.enhance_ops import bilateral_filter, bilateral_gamma, equalize_rgb  # noqa: E402
from lowlight.filters import box_mean  # noqa: E402
from lowlight.metrics.paper import ag, ie, sd  # noqa: E402
from lowlight.metrics.suite import HIGHER_IS_BETTER  # noqa: E402
from lowlight.pipeline import SunConfig, main_layer, optimise_weights  # noqa: E402
from lowlight.fusion import fuse, noise_aware_ratio  # noqa: E402
from lowlight.retinex import msrcr  # noqa: E402
from lowlight.variants import structure  # noqa: E402

OUT = ROOT / "report" / "figures"
LIGHT = "#9dbbe3"
# (colour, line style, marker) per method; greys for references, the accent for E variants
STYLE = {"default": ("#9a9a9a", "--", "s"), "tuned": (INK, "-", "o"), "C0": ("#5e5e5e", ":", "^"),
         "none": ("#bdbdbd", "-.", "x"), "E0": (LIGHT, "--", "D"), "E": (ACCENT, "-", "o"),
         "EC0": ("#0d3a6e", "-.", "v"), "N": (ACCENT, ":", "s")}
NAMES = {"default": "paper (0.01, 3)", "tuned": "tuned fixed", "none": "no RTV", "C0": "C0", "E0": "E0 (no tuning)",
         "E": "E", "EC0": "E + C0", "N": "N (noise-aware)"}


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print(f"  wrote report/figures/{name}")


def _photo(img, name, quality=92):
    path = OUT / "photos" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(img, dtype=np.uint8)).save(path, quality=quality)


def _per_image(rows, metric):
    out = {}
    for r in rows:
        out.setdefault(r["method"], {}).setdefault(r["image"], []).append(r[metric])
    return {m: {i: float(np.mean(v)) for i, v in d.items()} for m, d in out.items()}


def _lol_rows(setting):
    from experiments.stats_extension import lol_rows
    return lol_rows(setting)


# ---------------------------------------------------------------- reproduction

def fig_reproduction():
    rows = {r["image"]: r for r in read_csv(RESULTS / "reproduce_paper10" / "per_image.csv")}
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={"wspace": 0.35})
    ax = axes[0]
    groups = [("input", "original", None), ("SSR", "SSR", "SSR_stretch"), ("MSR", "MSR", "MSR_stretch"),
              ("MSRCR", "MSRCR", "MSRCR")]
    rng = np.random.default_rng(0)
    for k, (label, col, key) in enumerate(groups):
        diffs = []
        for metric, fn in (("SD", sd), ("IE", ie), ("AG", ag)):
            paper = TABLES[metric][col]
            for n, image_id in enumerate(PAPER_IMAGES):
                ours = fn(load_pair(image_id)[0]) if key is None else rows[image_id][f"{key}_{metric}"]
                diffs.append(abs(ours - paper[n]))
        d = np.maximum(np.array(diffs), 1e-6)
        ax.scatter(k + rng.uniform(-0.18, 0.18, d.size), d, s=10, color=ACCENT, alpha=0.75, linewidth=0)
        ax.text(k, 30, f"{int((d <= 1e-3).sum())}/{d.size}", ha="center", fontsize=7.5)
    ax.axhline(1e-3, color=MUTED, lw=0.8, ls="--")
    ax.set_yscale("log")
    ax.set_ylim(5e-7, 100)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_ylabel("|ours - paper|")
    ax.set_title("(a) table entries, ten images x SD, IE, AG", loc="left")
    ax.text(3.45, 1.4e-3, "1e-3", fontsize=6.5, color=MUTED, va="bottom", ha="right")
    ax = axes[1]
    for k, metric in enumerate(("SD", "IE", "AG")):
        ours = np.array([rows[i][f"chain+_normalize_{metric}"] for i in PAPER_IMAGES])
        ratio = ours / np.array(TABLES[metric]["paper"])
        ax.scatter(k + rng.uniform(-0.15, 0.15, ratio.size), ratio, s=12, color=ACCENT, alpha=0.8, linewidth=0)
        ax.plot([k - 0.25, k + 0.25], [ratio.mean()] * 2, color=INK, lw=1.6)
        ax.text(k + 0.28, ratio.mean(), f"{ratio.mean():.2f}", va="center", fontsize=7)
    ax.axhline(1.0, color=MUTED, lw=0.8, ls="--")
    ax.set_xticks(range(3), ["SD", "IE", "AG"])
    ax.set_xlim(-0.5, 2.8)
    ax.set_ylabel("ours / paper")
    ax.set_title("(b) full pipeline, per image (line = mean)", loc="left")
    for a in axes:
        a.grid(True, axis="y")
    _save(fig, "reproduction.pdf")


def photos_pipeline_stages(image_id="our485/59"):
    cfg = SunConfig()
    low, high = load_pair(image_id)
    s8 = to_uint8(255.0 * structure(low, {"kind": "fixed", "lam": 0.01, "sigma": 3.0}))
    m = msrcr(s8)
    he = equalize_rgb(m)
    gam = bilateral_gamma(he)
    comp = bilateral_filter(gam)
    main = main_layer(low, cfg)
    w, _, _ = optimise_weights(main, comp, cfg, seed=0)
    out = fuse(main, comp, w, cfg.correction)
    panels = {"input": low, "rtv": s8, "msrcr": m, "comp_he": he, "comp_gamma": gam, "comp": comp,
              "main_he": equalize_rgb(low), "main": main, "output": out, "reference": high,
              "input_x4": to_uint8(4.0 * low), "rtv_x4": to_uint8(4.0 * s8)}
    for name, img in panels.items():
        _photo(img, f"stages_{name}.jpg")
    (OUT / "photos" / "stages_weights.txt").write_text(f"{w[0]:.3f} {w[1]:.3f}\n")
    print(f"  wrote report/figures/photos/stages_*.jpg (w = {w[0]:.3f}, {w[1]:.3f})")


# ---------------------------------------------------------------- sensitivity

def fig_sensitivity():
    rows = [r for r in read_csv(RESULTS / "grid" / "summary.csv") if r["lam"] > 0]
    tuned = json.loads((RESULTS / "grid" / "selected.json").read_text())["tuned"]
    lams = sorted({r["lam"] for r in rows})
    sigmas = sorted({r["sigma"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.1), gridspec_kw={"wspace": 0.3})
    for ax, metric, fmt in zip(axes, ("SSIM", "LPIPS"), ("{:.3f}", "{:.3f}")):
        grid = np.array([[next(r[metric] for r in rows if r["lam"] == lam and r["sigma"] == sig) for lam in lams]
                         for sig in sigmas])
        higher = HIGHER_IS_BETTER[metric]
        im = ax.imshow(grid, cmap=SEQ if higher else SEQ + "_r", aspect="auto", origin="lower")
        span = max(grid.max() - grid.min(), 1e-12)
        for i in range(len(sigmas)):
            for j in range(len(lams)):
                v = grid[i, j]
                dark = (v - grid.min()) / span if higher else (grid.max() - v) / span
                ax.text(j, i, fmt.format(v)[1:], ha="center", va="center", fontsize=5.4,
                        color="white" if dark > 0.6 else INK)
        for lam, sig, marker in ((0.01, 3.0, "s"), (tuned["lam"], tuned["sigma"], "o")):
            for colour, width in (("white", 3.2), (INK, 1.4)):  # a dark ring with a white halo shows on every cell
                ax.scatter(lams.index(lam), sigmas.index(sig), s=150, marker=marker, facecolor="none",
                           edgecolor=colour, linewidth=width)
        ax.set_xticks(range(len(lams)), [f"{v:g}" for v in lams], fontsize=6.5, rotation=45)
        ax.set_yticks(range(len(sigmas)), [f"{v:g}" for v in sigmas], fontsize=6.5)
        ax.set_xlabel("lambda")
        ax.set_ylabel("sigma")
        ax.set_title(f"mean {metric} ({'higher' if higher else 'lower'} is better)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02).ax.tick_params(labelsize=6)
    _save(fig, "sensitivity.pdf")


# ---------------------------------------------------------------- exposure

def fig_rtv_exposure():
    rows = read_csv(RESULTS / "rtv_exposure" / "per_image.csv")
    sets = read_csv(RESULTS / "rtv_exposure" / "set_brightness.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), gridspec_kw={"wspace": 0.32})
    ax = axes[0]
    for m in ("default", "tuned", "E0", "E"):
        gains = sorted({r["gain"] for r in rows if r["method"] == m})
        x = [np.median([r["brightness"] for r in rows if r["method"] == m and r["gain"] == g]) for g in gains]
        y = [np.median([r["kept_variation"] for r in rows if r["method"] == m and r["gain"] == g]) for g in gains]
        c, ls, mk = STYLE[m]
        ax.plot(x, y, color=c, ls=ls, marker=mk, ms=3.5, lw=1.5, label=NAMES[m])
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    ax.set_xscale("log")
    ax.set_xlim(0.006, 0.8)
    ax.set_xlabel("mean max(R, G, B) of the scaled input")
    ax.set_ylabel("variation kept by RTV (median)")
    ax.set_title("(a) one image set, scaled by 1/8 ... 8", loc="left")
    ax.grid(True)
    ax = axes[1]
    order = [("tune", "LOL-v1 tune"), ("eval15", "LOL-v1 eval15"), ("holdout", "LOL-v1 holdout"),
             ("v2real", "LOL-v2 real"), ("v2syn", "LOL-v2 synthetic")]
    for k, (key, name) in enumerate(order):
        v = np.array([r["low"] for r in sets if r["set"] == key])
        ax.scatter(v, np.full(v.size, k) + np.random.default_rng(k).uniform(-0.2, 0.2, v.size), s=6,
                   color=ACCENT if key.startswith("v2") else MUTED, alpha=0.7, linewidth=0)
        ax.plot([np.median(v)] * 2, [k - 0.32, k + 0.32], color=INK, lw=1.4)
    normal = np.median([r["normal"] for r in sets])
    ax.axvline(normal, color=INK, lw=0.8, ls="--")
    ax.text(normal * 1.06, -0.45, "median of the\nnormal-light\nreferences", fontsize=6.5, va="top")
    ax.set_xscale("log")
    ax.set_xlim(0.006, 2.5)
    ax.set_yticks(range(len(order)), [n for _, n in order], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("mean max(R, G, B) of the low-light input")
    ax.set_title("(b) exposure of each test set (line = median)", loc="left")
    ax.grid(True, axis="x")
    _save(fig, "rtv_exposure.pdf")


def photos_rtv_exposure(image_id="eval15/1"):
    """RTV output of the same dark input under the paper's fixed lambda and E."""
    chosen = json.loads((RESULTS / "tune_exposure" / "selected.json").read_text())
    low, _ = load_pair(image_id)
    gain = 255.0 / max(np.percentile(low, 99.5), 1.0)
    for name, spec in (("default", {"kind": "fixed", "lam": 0.01, "sigma": 3.0}), ("E0", chosen["E0"])):
        _photo(to_uint8(255.0 * gain * structure(low, spec)), f"rtvexp_{name}.jpg")
    _photo(to_uint8(low.astype(np.float64) * gain), "rtvexp_input.jpg")


def fig_exposure_sweep():
    rows = read_csv(RESULTS / "exposure_sweep" / "per_image.csv")
    methods = ("default", "tuned", "C0", "E0", "E", "EC0", "N")
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), gridspec_kw={"wspace": 0.32})
    for ax, metric in zip(axes, ("SSIM", "LPIPS")):
        for m in methods:
            gains = sorted({r["gain"] for r in rows if r["method"] == m})
            y = [np.mean([r[metric] for r in rows if r["method"] == m and r["gain"] == g]) for g in gains]
            c, ls, mk = STYLE[m]
            ax.plot(gains, y, color=c, ls=ls, marker=mk, ms=3.5, lw=1.5, label=NAMES[m])
        ax.set_xscale("log", base=2)
        ax.set_xticks([0.5, 0.71, 1, 1.41, 2], ["0.5", "0.71", "1", "1.41", "2"])
        ax.set_xlim(0.45, 2.2)
        ax.axvline(1.0, color=MUTED, lw=0.8, ls="--")
        ax.set_xlabel("gain applied to the low-light input")
        ax.set_ylabel(f"mean {metric} ({'higher' if HIGHER_IS_BETTER[metric] else 'lower'} is better)")
        ax.grid(True)
    axes[0].set_title("(a) SSIM", loc="left")
    axes[1].set_title("(b) LPIPS", loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=7, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02))
    _save(fig, "exposure_sweep.pdf")


# ---------------------------------------------------------------- paired differences

def _strip(ax, diffs, labels, title, ylabel, ylim=None):
    """per-image differences (grey), mean and 95% bootstrap interval (blue). With ylim, points outside
    are drawn as triangles on the edge."""
    rng = np.random.default_rng(0)
    for k, d in enumerate(diffs):
        x = rng.uniform(-0.2, 0.2, d.size) + k
        if ylim is None:
            ax.scatter(x, d, s=4, color=MUTED, alpha=0.5, linewidth=0)
        else:
            lo, hi = ylim
            inside = (d >= lo) & (d <= hi)
            ax.scatter(x[inside], d[inside], s=4, color=MUTED, alpha=0.5, linewidth=0)
            ax.scatter(x[d > hi], np.full((d > hi).sum(), hi), s=10, marker="^", color=MUTED, linewidth=0)
            ax.scatter(x[d < lo], np.full((d < lo).sum(), lo), s=10, marker="v", color=MUTED, linewidth=0)
        boots = d[rng.integers(0, d.size, size=(4000, d.size))].mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        ax.plot([k, k], [lo, hi], color=ACCENT, lw=2.4, solid_capstyle="round", zorder=3)
        ax.scatter(k, d.mean(), s=24, color=ACCENT, edgecolor="white", linewidth=0.8, zorder=4)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(len(labels)), labels, fontsize=7)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    if ylim is not None:
        ax.set_ylim(ylim[0] * 1.04, ylim[1] * 1.04)
    ax.set_title(title, loc="left")
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y")


def fig_paired_lol(setting="rerun"):
    """the variants against the tuned fixed RTV (the paper's setting and no RTV are in the tables)."""
    rows = _lol_rows(setting)
    methods = ["A", "B", "C", "C0", "D", "E0", "E", "EC0", "N", "NC0"]
    labels = ["A", "B", "C", "C0", "D", "E0", "E", "E+C0", "N", "N+C0"]
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.1), gridspec_kw={"wspace": 0.3})
    for ax, metric, tag in zip(axes, ("SSIM", "LPIPS"), ("(a)", "(b)")):
        per = _per_image(rows, metric)
        images = sorted(per["tuned"])
        sign = 1.0 if HIGHER_IS_BETTER[metric] else -1.0
        diffs = [sign * np.array([per[m][i] - per["tuned"][i] for i in images]) for m in methods]
        everything = np.concatenate(diffs)
        lim = max(abs(np.percentile(everything, 1)), abs(np.percentile(everything, 99)))
        _strip(ax, diffs, labels, f"{tag} {metric}, method minus tuned fixed (n = {len(images)})",
               "difference (up is better)", ylim=(-lim, lim))
    _save(fig, f"paired_lol_{setting}.pdf")


def fig_cross_dataset():
    from experiments.stats_extension import v2_rows
    rows = v2_rows("rerun")
    methods = ["default", "none", "C0", "E0", "E", "EC0", "N", "NC0"]
    labels = ["paper", "no RTV", "C0", "E0", "E", "E+C0", "N", "N+C0"]
    fig, axes = plt.subplots(2, 2, figsize=(7.8, 5.6), gridspec_kw={"wspace": 0.3, "hspace": 0.5})
    for col, (split, name) in enumerate((("v2real", "LOL-v2 real"), ("v2syn", "LOL-v2 synthetic"))):
        sel = [r for r in rows if r["split"] == split]
        for row, metric in enumerate(("SSIM", "LPIPS")):
            per = _per_image(sel, metric)
            images = sorted(per["tuned"])
            sign = 1.0 if HIGHER_IS_BETTER[metric] else -1.0
            diffs = [sign * np.array([per[m][i] - per["tuned"][i] for i in images]) for m in methods]
            _strip(axes[row, col], diffs, labels, f"{name} (n = {len(images)}): {metric}",
                   "minus tuned fixed (up is better)")
    _save(fig, "cross_dataset.pdf")


def fig_gain_vs_brightness():
    from experiments.stats_extension import v2_rows
    sets = {r["image"]: r["low"] for r in read_csv(RESULTS / "rtv_exposure" / "set_brightness.csv")}
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), gridspec_kw={"wspace": 0.32})
    data = [("LOL-v1 test", _lol_rows("rerun")), ("LOL-v2", v2_rows("rerun"))]
    for ax, metric, tag in zip(axes, ("SSIM", "LPIPS"), ("(a)", "(b)")):
        sign = 1.0 if HIGHER_IS_BETTER[metric] else -1.0
        for name, rows in data:
            per = _per_image(rows, metric)
            images = sorted(per["tuned"])
            x = np.array([sets[i] for i in images])
            y = sign * np.array([per["E"][i] - per["tuned"][i] for i in images])
            synth = np.array([i.startswith("v2syn") for i in images])
            if name == "LOL-v2":
                ax.scatter(x[synth], y[synth], s=7, color=ACCENT, alpha=0.7, linewidth=0, label="LOL-v2 synthetic")
                ax.scatter(x[~synth], y[~synth], s=7, color=LIGHT, alpha=0.9, linewidth=0, label="LOL-v2 real")
            else:
                ax.scatter(x, y, s=7, color=MUTED, alpha=0.7, linewidth=0, label=name)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xscale("log")
        ax.set_xticks([0.03, 0.1, 0.3], ["0.03", "0.1", "0.3"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("mean max(R, G, B) of the input")
        ax.set_ylabel(f"E minus tuned fixed, {metric} (up is better)")
        ax.set_title(f"{tag} {metric}", loc="left")
        ax.grid(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02),
               markerscale=2)
    _save(fig, "gain_vs_brightness.pdf")


# ---------------------------------------------------------------- fusion

def fig_fusion():
    curves = read_csv(RESULTS / "fusion_analysis" / "curves.csv")
    rows = read_csv(RESULTS / "fusion_analysis" / "per_image.csv")
    fixed = json.loads((RESULTS / "fusion_analysis" / "selected.json").read_text())["fixed_t"]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), gridspec_kw={"wspace": 0.35})
    ax = axes[0]
    m = "tuned"
    ts = sorted({r["t"] for r in curves})
    names = {"tune": "LOL-v1 tune", "eval15": "eval15", "holdout": "holdout", "v2real": "LOL-v2 real",
             "v2syn": "LOL-v2 synthetic"}
    for split, colour, ls in (("tune", MUTED, "--"), ("eval15", INK, "-"), ("holdout", ACCENT, "-"),
                              ("v2real", ACCENT, ":"), ("v2syn", LIGHT, "-.")):
        y = [np.mean([r["SSIM"] for r in curves if r["method"] == m and r["split"] == split and r["t"] == t])
             for t in ts]
        ax.plot(ts, y, color=colour, ls=ls, lw=1.5, label=names[split])
    abc_t = [r["t"] for r in rows if r["method"] == m and r["rule"] == "ABC"]
    ax2 = ax.twinx()
    ax2.hist(abc_t, bins=np.linspace(0, 1, 21), color=ACCENT, alpha=0.15)
    ax2.set_yticks([])
    ax2.spines["right"].set_visible(False)
    ax.axvline(fixed[m], color=INK, lw=1.1, ls=(0, (4, 2)))
    ax.text(fixed[m], ax.get_ylim()[0], f" fixed t = {fixed[m]:.2f}", fontsize=6.5, va="bottom", color=INK)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("t = w1 / (w1 + w2)   (0 = compensation layer only)")
    ax.set_ylabel("mean SSIM")
    ax.set_title("(a) SSIM against t, tuned fixed RTV; bars: ABC's t", loc="left")
    ax.grid(True)
    ax = axes[1]
    by = {}
    for r in rows:
        if r["method"] == m:
            by.setdefault(r["image"], {})[r["rule"]] = r["SSIM"]
    pts = np.array([[v["ABC"], v["fixed"]] for v in by.values() if "ABC" in v and "fixed" in v])
    ax.scatter(pts[:, 0], pts[:, 1], s=7, color=ACCENT, alpha=0.7, linewidth=0)
    lo, hi = pts.min() - 0.02, pts.max() + 0.02
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8, ls="--")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("SSIM with ABC's weights")
    ax.set_ylabel("SSIM with the fixed t")
    ax.set_title(f"(b) per image, all test sets (n = {len(pts)})", loc="left")
    ax.grid(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02))
    _save(fig, "fusion.pdf")


# ---------------------------------------------------------------- other plots

def fig_abc_landscape(image_id="our485/6"):
    cfg = SunConfig()
    tag = image_id.replace("/", "_")
    grid = np.load(RESULTS / "reproduce_paper10" / "images" / f"{tag}_fitness_grid.npy")
    rows = {r["image"]: r for r in read_csv(RESULTS / "reproduce_paper10" / "per_image.csv")}
    main = read_rgb(RESULTS / "reproduce_paper10" / "images" / f"{tag}_main.png")
    comp = read_rgb(RESULTS / "reproduce_paper10" / "images" / f"{tag}_comp.png")
    histories = [optimise_weights(main, comp, cfg, seed=s)[2]["history"] for s in range(3)]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), gridspec_kw={"wspace": 0.45})
    ax = axes[0]
    im = ax.imshow(grid, origin="lower", extent=(0, 1, 0, 1), cmap=SEQ, aspect="auto")
    r = rows[image_id]
    for colour, width in (("white", 3.4), (INK, 1.5)):
        ax.scatter(r["chain+_w2"], r["chain+_w1"], s=70, marker="o", facecolor="none", edgecolor=colour,
                   linewidth=width, clip_on=False, zorder=3)
    ax.text(r["chain+_w2"] + 0.04, r["chain+_w1"] - 0.06, "ABC optimum", fontsize=6.5, color="white")
    ax.set_xlabel("w2 (compensation layer)")
    ax.set_ylabel("w1 (main feature layer)")
    ax.set_title(f"(a) fitness (SD + IE + AG)/3, {image_id}", loc="left")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).ax.tick_params(labelsize=6)
    ax = axes[1]
    for s, h in enumerate(histories):
        ax.plot(np.arange(1, len(h) + 1), h, color=[INK, ACCENT, LIGHT][s], lw=1.4, ls=["-", "--", ":"][s],
                label=f"seed {s}")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.set_xlabel("ABC iteration")
    ax.set_ylabel("best fitness so far")
    ax.set_title("(b) convergence, three seeds", loc="left")
    ax.grid(True)
    _save(fig, "abc_landscape.pdf")


def fig_stages():
    """mean SSIM and LPIPS of E's pipeline after each stage on the 115 LOL test images, with the final
    output (ABC re-run, seed 0) and Zero-DCE for scale: where the pipeline loses quality."""
    stages = read_csv(RESULTS / "stage_ablation" / "per_image.csv")
    final = [r for split in ("eval15", "holdout") for r in read_csv(RESULTS / "evaluate_exposure" / f"rerun_{split}.csv")
             if r["method"] == "E" and r.get("seed", 0) == 0]
    zero = [r for r in read_csv(RESULTS / "other_methods" / "per_image.csv") if r["method"] == "Zero-DCE"]

    def stage(method, name):
        return [r for r in stages if r["method"] == method and r["stage"] == name]

    groups = [("MSRCR of the RTV output (first stage)", stage("E", "MSRCR")),
              ("+ histogram equalisation", stage("E", "+HE")), ("+ bilateral gamma", stage("E", "+gamma")),
              ("+ bilateral filter = layer C", stage("E", "+BF")), ("main feature layer M", stage("tuned", "main")),
              ("final output: fusion of C and M", final), ("Zero-DCE, for comparison", zero)]
    groups = [(name, [r for r in rows if r["image"].split("/")[0] in ("eval15", "our485")]) for name, rows in groups]
    assert all(len(rows) == 115 for _, rows in groups), [(name, len(rows)) for name, rows in groups]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.7), sharey=True, gridspec_kw={"wspace": 0.08})
    edges = [ACCENT] + [MUTED] * (len(groups) - 2) + [INK]
    for ax, metric, tag in zip(axes, ("SSIM", "LPIPS"), ("(a)", "(b)")):
        vals = [float(np.mean([r[metric] for r in rows])) for _, rows in groups]
        ax.barh(range(len(groups)), vals, color=edges[:-1] + ["white"], edgecolor=edges, linewidth=0.6, height=0.6)
        for k, v in enumerate(vals):
            ax.text(v, k, f" {v:.3f}", va="center", fontsize=7, color=INK)
        ax.set_xlim(0, max(vals) * 1.22)
        better = "higher" if HIGHER_IS_BETTER[metric] else "lower"
        ax.set_title(f"{tag} {metric}, {better} is better", loc="left")
        ax.set_xlabel(f"mean {metric}, 115 LOL test images")
    axes[0].set_yticks(range(len(groups)), [name for name, _ in groups], fontsize=7)
    axes[0].invert_yaxis()
    _save(fig, "stages.pdf")


def fig_runtime():
    rows = read_csv(RESULTS / "runtime" / "runtime.csv")
    # the end-to-end times of the lowlight command are in its table (report_tables.command_table)
    stages = [s for s in read_csv(RESULTS / "runtime" / "stages.csv") if not s["stage"].startswith("lowlight")]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.6), gridspec_kw={"wspace": 0.75})
    ax = axes[0]
    names = [r["method"] for r in rows]
    vals = [r["rtv_seconds_mean"] for r in rows]
    ax.barh(range(len(rows)), vals, color=ACCENT, height=0.55)
    for k, v in enumerate(vals):
        ax.text(v, k, f" {v:.1f} s", va="center", fontsize=7)
    ax.set_yticks(range(len(rows)), names)
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.3)
    ax.set_xlabel("seconds per 400 x 600 image")
    ax.set_title("(a) RTV step per method", loc="left")
    ax = axes[1]
    labels = [s["stage"].replace(" fitness evaluations", " evals") for s in stages]
    vals = [s["seconds"] for s in stages]
    ax.barh(range(len(stages)), vals, color=MUTED, height=0.55)
    for k, v in enumerate(vals):
        ax.text(v, k, f" {v:.2f} s", va="center", fontsize=7)
    ax.set_yticks(range(len(stages)), labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.3)
    ax.set_xlabel("seconds (one image, one process)")
    ax.set_title("(b) other stages", loc="left")
    _save(fig, "runtime.pdf")


# ---------------------------------------------------------------- qualitative photos

def _crop_box(a, b, size):
    diff = np.abs(a.astype(float) - b.astype(float)).mean(axis=2)
    local = box_mean(diff, size // 2)
    h, w = diff.shape
    local[:size // 2] = local[h - size // 2:] = -1
    local[:, :size // 2] = local[:, w - size // 2:] = -1
    i, j = np.unravel_index(np.argmax(local), local.shape)
    return max(i - size // 2, 0), max(j - size // 2, 0)


def _output(method, image_id):
    """an output image of a method: ABC re-run outputs are only kept for eval15, so
    every panel is rebuilt from the cached layers with the re-run weights (seed 0)."""
    from experiments.study import CACHE, _tag
    tag = _tag(image_id)
    if method == "msrcr_N":  # the pipeline's first stage with variant N
        low, _ = load_pair(image_id)
        return msrcr(to_uint8(255.0 * structure(low, _selected()["N"])))
    for folder in (RESULTS / "other_methods" / "images", RESULTS / "sice" / "images"):
        if (folder / method / f"{tag}.png").exists():
            return read_rgb(folder / method / f"{tag}.png")
    main = read_rgb(CACHE / "main" / f"{tag}.png")
    comp = read_rgb(CACHE / "comp" / method / f"{tag}.png")
    return fuse(main, comp, _rerun_weights()[(method, image_id)], SunConfig().correction)


_WEIGHTS = {}


def _rerun_weights():
    if not _WEIGHTS:
        paths = [RESULTS / "evaluate" / "rerun_eval15.csv", RESULTS / "evaluate" / "rerun_holdout.csv",
                 RESULTS / "evaluate_exposure" / "rerun_eval15.csv",
                 RESULTS / "evaluate_exposure" / "rerun_holdout.csv",
                 RESULTS / "evaluate_noise" / "rerun_eval15.csv", RESULTS / "evaluate_noise" / "rerun_holdout.csv",
                 RESULTS / "cross_dataset" / "rerun_per_image.csv",
                 RESULTS / "cross_dataset_noise" / "rerun_per_image.csv"]
        for p in paths:
            for r in (read_csv(p) if p.exists() else []):
                if r["seed"] == 0:
                    _WEIGHTS[(r["method"], r["image"])] = (r["w1"], r["w2"])
    return _WEIGHTS


QUAL_METHODS = ("input", "reference", "default", "tuned", "E", "N", "Zero-DCE", "msrcr_N")


def photos_qualitative(picks, size=160):
    """picks: [(set name, image_id, why)]. Writes full images and crops for QUAL_METHODS."""
    notes = []
    for _, image_id, why in picks:
        low, high = load_pair(image_id)
        outs = {m: _output(m, image_id) for m in QUAL_METHODS if m not in ("input", "reference")}
        outs["input"] = low
        outs["reference"] = high
        i, j = _crop_box(outs["tuned"], outs["N"], size)
        tag = image_id.replace("/", "_")
        for m, img in outs.items():
            _photo(img, f"qual_{tag}_{m}.jpg")
            crop = img[i:i + size, j:j + size]
            _photo(np.asarray(Image.fromarray(crop).resize((2 * size, 2 * size), Image.NEAREST)),
                   f"qual_{tag}_{m}_crop.jpg")
        notes.append(f"{image_id}: {why}; crop at row {i}, col {j}, {size} px")
    (OUT / "photos" / "qualitative.txt").write_text("\n".join(notes) + "\n")
    print("  wrote report/figures/photos/qual_*.jpg")


def qualitative_picks():
    """one image per test set: the one with the median SSIM difference of N over tuned
    (re-run weights), so the panels are typical rather than chosen for a large gain."""
    from experiments.stats_extension import v2_rows
    picks = []
    for name, rows in (("eval15", [r for r in _lol_rows("rerun") if r["split"] == "eval15"]),
                       ("v2real", [r for r in v2_rows("rerun") if r["split"] == "v2real"]),
                       ("v2syn", [r for r in v2_rows("rerun") if r["split"] == "v2syn"])):
        per = _per_image(rows, "SSIM")
        images = sorted(per["tuned"])
        diff = {i: per["N"][i] - per["tuned"][i] for i in images}
        order = sorted(images, key=lambda i: diff[i])
        median = order[len(order) // 2]
        picks.append((name, median, f"median SSIM difference N - tuned ({diff[median]:+.4f})"))
    return picks


def _seed0_metrics(image_id):
    """{method: row} for one image: re-run rows with seed 0 (the images shown), reference methods."""
    paths = [RESULTS / "evaluate" / "rerun_eval15.csv", RESULTS / "evaluate" / "rerun_holdout.csv",
             RESULTS / "evaluate_exposure" / "rerun_eval15.csv", RESULTS / "evaluate_exposure" / "rerun_holdout.csv",
             RESULTS / "evaluate_noise" / "rerun_eval15.csv", RESULTS / "evaluate_noise" / "rerun_holdout.csv",
             RESULTS / "cross_dataset" / "rerun_per_image.csv",
             RESULTS / "cross_dataset_noise" / "rerun_per_image.csv", RESULTS / "other_methods" / "per_image.csv"]
    out = {}
    for path in paths:
        for r in (read_csv(path) if path.exists() else []):
            if r["image"] == image_id and r.get("seed", 0) == 0:
                out[r["method"]] = r
    stages = RESULTS / "stage_ablation" / "per_image.csv"
    for r in (read_csv(stages) if stages.exists() else []):
        if r["image"] == image_id and r["method"] == "N" and r["stage"] == "MSRCR":
            out["msrcr_N"] = r
    return out


QUAL_NAMES = {"input": "input as captured", "reference": "normal-light reference", "default": "paper's RTV (0.01, 3)",
              "tuned": "tuned fixed RTV (0.001, 0.5)", "E": "E (exposure-normalised)", "EC0": "E + C0",
              "N": "N (noise-aware)", "LIME": "LIME", "Zero-DCE": "Zero-DCE",
              "msrcr_N": "first stage only: MSRCR of N's RTV output"}


def qualitative_tex(picks):
    """report/tables/qual_<set>.tex for each pick: the full images and the crops, two per row."""
    pairs = [("input", "reference"), ("default", "tuned"), ("E", "N"), ("Zero-DCE", "msrcr_N")]
    for set_name, image_id, why in picks:
        blocks = []
        tag = image_id.replace("/", "_")
        metrics = _seed0_metrics(image_id)

        def label(m):
            if m in ("input", "reference"):
                return QUAL_NAMES[m]
            r = metrics[m]
            return f"{QUAL_NAMES[m]}: SSIM {r['SSIM']:.4f}, LPIPS {r['LPIPS']:.4f}"

        h, w = load_pair(image_id)[0].shape[:2]
        full = 0.40 if w / h >= 1.4 else 0.25  # square images: narrower, so four rows fit a page
        for suffix, width, what in ((("", f"{full:.2f}", "full image"),
                                     ("_crop", "0.25", "crop where N and the tuned fixed RTV differ most, enlarged twice"))):
            rows = "\\\\[3pt]\n".join(
                f"\\photopair[{width}]{{\\figdir/photos/qual_{tag}_{a}{suffix}.jpg}}{{{label(a)}}}"
                f"{{\\figdir/photos/qual_{tag}_{b}{suffix}.jpg}}{{{label(b)}}}" for a, b in pairs)
            texname = image_id.replace("_", "\\_")
            blocks.append(f"\\begin{{figure}}[tbp]\n\\centering\n{rows}\n\\caption{{\\texttt{{{texname}}} ({what}). "
                          f"Selected as the image with the median SSIM difference between N and the tuned fixed RTV "
                          f"in its test set; pipeline outputs use ABC re-run with seed 0.}}\n"
                          f"\\label{{fig:qual_{set_name}{suffix}}}\n\\end{{figure}}\n")
        path = ROOT / "report" / "tables" / f"qual_{set_name}.tex"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(blocks))
        print(f"  wrote report/tables/qual_{set_name}.tex ({image_id}, {why})")


VARIANT_METHODS = ("default", "tuned", "A", "B", "C", "C0", "D", "none")
VARIANT_NAMES = {"default": "paper's RTV (0.01, 3)", "tuned": "tuned fixed RTV (0.001, 0.5)",
                 "A": "A (illumination-adaptive)", "B": "B (texture-adaptive)", "C": "C (multi-scale, confidence)",
                 "C0": "C0 (multi-scale, equal weights)", "D": "D (B inside C)", "none": "no RTV"}


def variants_pick():
    """the eval15 image with the median SSIM gain of the tuned fixed RTV over the paper's setting
    (ABC re-run, mean of five seeds), so the panels are typical."""
    per = _per_image(read_csv(RESULTS / "evaluate" / "rerun_eval15.csv"), "SSIM")
    images = sorted(per["tuned"])
    diff = {i: per["tuned"][i] - per["default"][i] for i in images}
    image_id = sorted(images, key=lambda i: diff[i])[len(images) // 2]
    return image_id, f"median SSIM gain of the tuned fixed RTV over the paper's setting ({diff[image_id]:+.4f})"


def photos_variants(image_id, size=160):
    """crops of the variants of the proposal (A to D) and the two baselines at the place where the
    paper's setting and the tuned fixed RTV differ most: the final outputs (ABC re-run, seed 0) and
    each method's RTV output, brightened four times for display."""
    from experiments.study import CACHE, _tag
    tag = _tag(image_id)
    low, high = load_pair(image_id)
    outs = {m: _output(m, image_id) for m in VARIANT_METHODS}
    i, j = _crop_box(outs["default"], outs["tuned"], size)

    def save(img, name):
        crop = np.asarray(img)[i:i + size, j:j + size]
        _photo(np.asarray(Image.fromarray(crop).resize((2 * size, 2 * size), Image.NEAREST)), name)

    bright = lambda x: np.clip(np.asarray(x, dtype=float) * 4, 0, 255).astype(np.uint8)
    save(bright(low), f"variants_{tag}_input_x4.jpg")
    save(high, f"variants_{tag}_reference.jpg")
    for m in VARIANT_METHODS:
        save(outs[m], f"variants_{tag}_{m}.jpg")
        rtv_out = low if m == "none" else read_rgb(CACHE / "structure" / m / f"{tag}.png")
        save(bright(rtv_out), f"variants_{tag}_{m}_rtv_x4.jpg")
    note = f"{image_id}: crop at row {i}, col {j}, {size} px, where default and tuned differ most"
    (OUT / "photos" / "variants.txt").write_text(note + "\n")
    print(f"  wrote report/figures/photos/variants_{tag}_*.jpg ({note})")
    return i, j


VARIANT_SHORT = {"default": "paper", "tuned": "tuned", "A": "A", "B": "B", "C": "C", "C0": "C0", "D": "D",
                 "none": "no RTV"}


def variants_tex(image_id, why, corner, size=160):
    """report/tables/qual_variants.tex: the final outputs, then the input, the reference and the RTV
    outputs, two crops per row with short labels (the captions name the variants)."""
    tag = image_id.replace("/", "_")
    rows = {r["method"]: r for r in read_csv(RESULTS / "evaluate" / "rerun_eval15.csv")
            if r["image"] == image_id and r["seed"] == 0}

    def label(m):
        return f"{VARIANT_SHORT[m]}: {rows[m]['SSIM']:.4f} / {rows[m]['LPIPS']:.4f}"

    def pair(a, la, b, lb, width="0.20"):
        return f"\\photopair[{width}]{{\\figdir/photos/variants_{tag}_{a}.jpg}}{{{la}}}" \
               f"{{\\figdir/photos/variants_{tag}_{b}.jpg}}{{{lb}}}"

    texname = image_id.replace("_", "\\_")
    names = ("A: illumination-adaptive $\\lambda$; B: texture-adaptive $\\lambda$; C: three scales fused by edge "
             "confidence; C0: the same with equal weights; D: B inside C. All build on the tuned fixed RTV "
             "(tuned, 0.001, 0.5); paper: the paper's RTV setting (0.01, 3)")
    where = (f"the {size} $\\times$ {size} pixel region of \\texttt{{{texname}}} (rows {corner[0]} to "
             f"{corner[0] + size - 1}, columns {corner[1]} to {corner[1] + size - 1}) where the paper's setting and "
             f"the tuned fixed RTV differ most, enlarged twice")
    pairs = (("default", "tuned"), ("A", "B"), ("C", "C0"), ("D", "none"))
    outputs = "\\\\[3pt]\n".join(pair(a, label(a), b, label(b)) for a, b in pairs)
    rtv = "\\\\[3pt]\n".join(
        [pair("input_x4", "input, brightened", "reference", "normal-light reference")]
        + [pair(f"{a}_rtv_x4", f"RTV output: {VARIANT_SHORT[a]}", f"{b}_rtv_x4",
                f"RTV output: {VARIANT_SHORT[b]}" if b != "none" else "no RTV: the input")
           for a, b in pairs])
    text = (f"\\begin{{figure}}[tbp]\n\\centering\n{outputs}\n\\caption{{The variants of the proposal and the "
            f"two baselines on {where}. Final outputs with ABC re-run (seed 0); labels give SSIM / LPIPS of the whole "
            f"image. "
            f"The image is the one with the {why.split(' (')[0]} in \\texttt{{eval15}}. {names}.}}\n"
            f"\\label{{fig:qual_variants}}\n\\end{{figure}}\n\n"
            f"\\begin{{figure}}[tbp]\n\\centering\n{rtv}\n\\caption{{The input and the reference on the region "
            f"of Figure~\\ref{{fig:qual_variants}}, and what the compensation layer of each method starts from: "
            f"its RTV output. The input and the RTV outputs are brightened four times for display.}}\n"
            f"\\label{{fig:qual_variants_rtv}}\n\\end{{figure}}\n")
    (ROOT / "report" / "tables" / "qual_variants.tex").write_text(text)
    print(f"  wrote report/tables/qual_variants.tex ({image_id}, {why})")


def _selected():
    from experiments.exposure import selected_methods
    return selected_methods()


def photos_first_stage(image_id):
    """the pipeline's first stage (MSRCR of N's RTV output) next to its final output (N, ABC re-run)."""
    tag = image_id.replace("/", "_")
    _photo(_output("msrcr_N", image_id), f"first_{tag}_msrcr_N.jpg")
    _photo(_output("N", image_id), f"first_{tag}_final_N.jpg")
    print(f"  wrote report/figures/photos/first_{tag}_*.jpg")


# ---------------------------------------------------------------- SICE

SICE_SERIES = [("default", "pipeline", "paper (0.01, 3)", "#9a9a9a", "--", "s"),
               ("tuned", "pipeline", "tuned fixed", INK, "-", "o"),
               ("E", "pipeline", "E", LIGHT, "-", "D"),
               ("N", "pipeline", "N", ACCENT, "-", "o"),
               ("N", "MSRCR stage", "first stage (MSRCR of N)", "#0d3a6e", "-.", "v"),
               ("Zero-DCE", "reference", "Zero-DCE", "#5e5e5e", ":", "^")]


def fig_sice():
    rows = read_csv(RESULTS / "sice" / "per_image.csv")
    shots = sorted({r["image"]: r["brightness"] for r in rows}.items(), key=lambda kv: kv[1])
    edges = np.quantile([b for _, b in shots], [0, 0.25, 0.5, 0.75, 1.0])
    groups = [[i for i, b in shots if lo <= b <= hi] for lo, hi in zip(edges[:-1], edges[1:])]
    x = [float(np.median([b for i, b in shots if i in g])) for g in groups]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), gridspec_kw={"wspace": 0.32})
    for ax, metric, tag in zip(axes, ("SSIM", "LPIPS"), ("(a)", "(b)")):
        for m, kind, name, colour, ls, marker in SICE_SERIES:
            val = {r["image"]: r[metric] for r in rows if r["method"] == m and r["output"] == kind}
            ax.plot(x, [np.mean([val[i] for i in g]) for g in groups], color=colour, ls=ls, marker=marker, ms=3.5,
                    lw=1.5, label=name)
        ax.set_xscale("log")
        ax.set_xticks(x, [f"{v:.2f}" for v in x])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("mean max(R, G, B) of the shot (quarters of the 115 shots)")
        ax.set_ylabel(f"mean {metric} ({'higher' if HIGHER_IS_BETTER[metric] else 'lower'} is better)")
        ax.set_title(f"{tag} {metric}", loc="left")
        ax.grid(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02))
    _save(fig, "sice.pdf")


def photos_sice():
    """the SICE scene with the widest exposure range among its kept shots: its darkest and brightest
    shot, enhanced with the pipeline with N (ABC run per method) and with its first stage."""
    rows = read_csv(RESULTS / "sice" / "per_image.csv")
    bright = {r["image"]: r["brightness"] for r in rows}
    scenes = {}
    for i in bright:
        scenes.setdefault(i.split("/")[1], []).append(i)
    scene = max((v for v in scenes.values() if len(v) >= 2), key=lambda v: max(map(bright.get, v)) / min(map(bright.get, v)))
    dark, light = min(scene, key=bright.get), max(scene, key=bright.get)
    metric = {(r["image"], r["method"] if r["output"] != "MSRCR stage" else f"msrcr_{r['method']}"): r
              for r in rows}
    black = float(np.mean(load_pair(dark)[0].max(axis=2) == 0))
    for name, i in (("dark", dark), ("bright", light)):
        low, high = load_pair(i)
        _photo(low, f"sice_{name}_input.jpg")
        for m in ("N", "msrcr_N", "Zero-DCE"):
            _photo(_output(m, i), f"sice_{name}_{m}.jpg")
    _photo(high, "sice_reference.jpg")

    def lab(i, m, text):
        r = metric[(i, m)]
        return f"{text}: SSIM {r['SSIM']:.3f}, LPIPS {r['LPIPS']:.3f}"

    rows_tex = [("sice_dark_input.jpg", f"darkest shot as captured (mean {bright[dark]:.3f})",
                 "sice_bright_input.jpg", f"brightest shot as captured (mean {bright[light]:.3f})"),
                ("sice_dark_N.jpg", lab(dark, "N", "darkest, pipeline with N"),
                 "sice_bright_N.jpg", lab(light, "N", "brightest, pipeline with N")),
                ("sice_dark_msrcr_N.jpg", lab(dark, "msrcr_N", "darkest, first stage (MSRCR of N)"),
                 "sice_bright_msrcr_N.jpg", lab(light, "msrcr_N", "brightest, first stage")),
                ("sice_reference.jpg", "reference",
                 "sice_dark_Zero-DCE.jpg", lab(dark, "Zero-DCE", "darkest, Zero-DCE"))]
    body = "\\\\[3pt]\n".join(f"\\photopair[0.40]{{\\figdir/photos/{a}}}{{{la}}}{{\\figdir/photos/{b}}}{{{lb}}}"
                              for a, la, b, lb in rows_tex)
    scene_name = dark.split("/")[1].replace("_", "\\_")
    tex = (f"\\begin{{figure}}[tbp]\n\\centering\n{body}\n\\caption{{SICE Part 1, {scene_name}, the scene whose kept "
           f"shots span the widest exposure range ({bright[light] / bright[dark]:.1f} times): its darkest and brightest shot, "
           f"with the pipeline with N (ABC) and with its first stage alone. In the darkest shot {100 * black:.0f}\\% "
           "of the pixels are 0 in every channel, which no method can recover.}\n\\label{fig:sice_photos}\n"
           "\\end{figure}\n")
    path = ROOT / "report" / "tables" / "sice_photos.tex"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(tex)
    print(f"  wrote report/tables/sice_photos.tex ({scene_name})")


SICE2_SERIES = [("sun2022", "paper's pipeline (ABC)", "#9a9a9a", "--", "s"),
                ("pipeline N (ABC)", "pipeline with N (ABC)", ACCENT, "-", "o"),
                ("msrcr-n", "first stage with N (msrcr-n)", "#0d3a6e", "-.", "v"),
                ("msrcr", "MSRCR", INK, "-", "D"),
                ("lime", "LIME", "#5e5e5e", "--", "x"),
                ("zero-dce", "Zero-DCE", "#5e5e5e", ":", "^")]


def fig_sice2():
    rows = read_csv(RESULTS / "sice2" / "per_image.csv")
    bright = {r["image"]: r["brightness"] for r in rows}
    shots = sorted(bright, key=bright.get)
    groups = [list(g) for g in np.array_split(shots, 4)]
    x = [float(np.median([bright[i] for i in g])) for g in groups]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), gridspec_kw={"wspace": 0.32})
    for ax, metric, tag in zip(axes, ("SSIM", "LPIPS"), ("(a)", "(b)")):
        for m, name, colour, ls, marker in SICE2_SERIES:
            val = {r["image"]: r[metric] for r in rows if r["method"] == m}
            if not val:  # the ABC outputs are a later stage
                continue
            ax.plot(x, [np.mean([val[i] for i in g]) for g in groups], color=colour, ls=ls, marker=marker, ms=3.5,
                    lw=1.5, label=name)
        ax.set_xscale("log")
        ax.set_xticks(x, [f"{v:.2f}" for v in x])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(f"mean max(R, G, B) of the shot (quarters of the {len(shots)} shots)")
        ax.set_ylabel(f"mean {metric} ({'higher' if HIGHER_IS_BETTER[metric] else 'lower'} is better)")
        ax.set_title(f"{tag} {metric}", loc="left")
        ax.grid(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02))
    _save(fig, "sice2.pdf")


def photos_sice2():
    """the SICE Part 2 shot with the median SSIM difference between the first stage with N and Zero-DCE, so the
    panels are typical: input, reference, msrcr-n, Zero-DCE, the pipeline with N and the paper's pipeline."""
    rows = read_csv(RESULTS / "sice2" / "per_image.csv")
    by = {(r["image"], r["method"]): r for r in rows}
    images = sorted({r["image"] for r in rows})
    diff = {i: by[(i, "msrcr-n")]["SSIM"] - by[(i, "zero-dce")]["SSIM"] for i in images}
    pick = sorted(images, key=diff.get)[len(images) // 2]
    tag = pick.replace("/", "_")
    low, high = load_pair(pick)
    _photo(low, f"{tag}_input.jpg")
    _photo(high, f"{tag}_reference.jpg")
    for m in ("msrcr-n", "zero-dce", "pipeline-n", "sun2022"):
        _photo(read_rgb(RESULTS / "sice2" / "images" / m / f"{tag}.png"), f"{tag}_{m}.jpg")

    def lab(m, text):
        return f"{text}: SSIM {by[(pick, m)]['SSIM']:.3f}, LPIPS {by[(pick, m)]['LPIPS']:.3f}"

    pairs = [(f"{tag}_input.jpg", f"input (mean {by[(pick, 'msrcr-n')]['brightness']:.3f})",
              f"{tag}_reference.jpg", "reference"),
             (f"{tag}_msrcr-n.jpg", lab("msrcr-n", "first stage with N (\\texttt{msrcr-n})"),
              f"{tag}_zero-dce.jpg", lab("zero-dce", "Zero-DCE")),
             (f"{tag}_pipeline-n.jpg", lab("pipeline-n", "pipeline with N, noise-aware $t$"),
              f"{tag}_sun2022.jpg", lab("sun2022", "paper's pipeline (ABC)"))]
    body = "\\\\[3pt]\n".join(f"\\photopair[0.40]{{\\figdir/photos/{a}}}{{{la}}}{{\\figdir/photos/{b}}}{{{lb}}}"
                                for a, la, b, lb in pairs)
    name = pick.replace("_", "\\_")
    d = f"{diff[pick]:+.3f}".replace("-", "\u2212")
    tex = (f"\\begin{{figure}}[tbp]\n\\centering\n{body}\n\\caption{{SICE Part 2, shot \\texttt{{{name}}}: the "
           f"shot with the median SSIM difference between the first stage with N and Zero-DCE "
           f"({d}), so the panels are typical.}}\n\\label{{fig:sice2_photos}}\n\\end{{figure}}\n")
    (ROOT / "report" / "tables" / "sice2_photos.tex").write_text(tex)
    print(f"  wrote report/tables/sice2_photos.tex ({pick})")


# ---------------------------------------------------------------- noise level

NOISE_FLOOR = 1e-4
# (splits, name, colour, marker)
NOISE_SETS = [(("tune",), "LOL-v1 tune", MUTED, "o"), (("eval15", "holdout"), "LOL-v1 test", INK, "o"),
              (("v2real",), "LOL-v2 real", "#5e5e5e", "^"), (("v2syn",), "LOL-v2 synthetic", LIGHT, "D"),
              (("sice",), "SICE Part 1", ACCENT, "s")]


def fig_noise():
    """(a) noise of the exposure-normalised inputs per set; (b) the per-image best t for N's layers
    against it, with the noise-aware rule fitted on the tune set."""
    noise = {r["image"]: r for r in read_csv(RESULTS / "fusion_analysis" / "noise.csv")}
    for r in noise.values():  # an estimate of 0 (none since the clipped-window rule) is drawn at the floor
        r["noise"] = max(r["noise"], NOISE_FLOOR)
    rule = json.loads((RESULTS / "fusion_analysis" / "noise_rule.json").read_text())
    best = {}
    for r in read_csv(RESULTS / "fusion_analysis" / "curves.csv"):
        if r["method"] == "N" and (r["image"] not in best or r["SSIM"] > best[r["image"]]["SSIM"]):
            best[r["image"]] = r
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), gridspec_kw={"wspace": 0.3, "width_ratios": [1, 1.3]})
    ax = axes[0]
    for k, (splits_, name, colour, marker) in enumerate(NOISE_SETS):
        v = np.array([r["noise"] for r in noise.values() if r["split"] in splits_])
        ax.scatter(k + rng.uniform(-0.2, 0.2, v.size), v, s=6, color=colour, alpha=0.6, linewidth=0, marker=marker)
        ax.plot([k - 0.3, k + 0.3], [np.median(v)] * 2, color=INK, lw=1.6)
    ax.set_yscale("log")
    ax.set_xticks(range(len(NOISE_SETS)), [s[1] for s in NOISE_SETS], rotation=20, ha="right")
    ax.set_ylabel("noise std of the normalised input")
    ax.set_title("(a) noise level per set; bar: median", loc="left")
    ax.grid(True, axis="y")
    ax = axes[1]
    for splits_, name, colour, marker in NOISE_SETS:
        images = [i for i in best if i in noise and noise[i]["split"] in splits_]
        y = np.array([best[i]["t"] for i in images]) + rng.uniform(-0.012, 0.012, len(images))
        ax.scatter([noise[i]["noise"] for i in images], y, s=7, color=colour, alpha=0.7, linewidth=0, marker=marker,
                   label=name)
    values = [r["noise"] for r in noise.values()]
    grid = np.geomspace(min(values), max(values), 300)
    n = rule["rules"]["N"]
    ax.plot(grid, [noise_aware_ratio(v, n["a"], n["b"], rule["s_ref"]) for v in grid], color=INK, lw=1.4,
            label="rule fitted on tune")
    ax.set_xscale("log")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("noise std of the normalised input")
    ax.set_ylabel("best t (max SSIM), N's layers")
    ax.set_title("(b) per-image best t against noise", loc="left")
    ax.grid(True)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02))
    _save(fig, "noise.pdf")


# ---------------------------------------------------------------- console output

def console_image(text, name, width_chars=100):
    """render real console output as an image (monospace on light grey)."""
    lines = []
    for line in text.rstrip("\n").split("\n"):
        while len(line) > width_chars:
            lines.append(line[:width_chars])
            line = "  " + line[width_chars:]
        lines.append(line)
    font_path = "/System/Library/Fonts/Menlo.ttc"
    font = ImageFont.truetype(font_path, 26) if Path(font_path).exists() else ImageFont.load_default()
    w = int(font.getlength("M" * width_chars)) + 60
    h = 34 * len(lines) + 50
    img = Image.new("RGB", (w, h), "#f4f4f4")
    draw = ImageDraw.Draw(img)
    for k, line in enumerate(lines):
        draw.text((30, 25 + 34 * k), line, fill="#222222", font=font)
    path = OUT / "console" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    print(f"  wrote report/figures/console/{name}")


def console_tests():
    """console/tests.png: the unit tests run verbosely, one line per test (file, test, result)."""
    import re
    import subprocess
    import sys
    cmd = [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True).stderr
    lines = ["$ .venv/bin/python -m unittest discover -s tests -v"]
    tests = []
    for line in out.splitlines():
        m = re.match(r"(\w+) \((\w+)\.(\w+)\.\w+\)(?: \.\.\.)? (.+)$", line)
        if m:
            tests.append((m.group(2), f"{m.group(3)}.{m.group(1)}", m.group(4)))
    lines += [f"{module:<21}{name:<76}{result}" for module, name, result in sorted(tests)]
    tail = out[out.index("-" * 20):].strip().splitlines()
    lines += [""] + [tail[0][:70]] + tail[1:]
    console_image("\n".join(lines), "tests.png", width_chars=100)


def run(workers):
    print("report figures:")
    console_tests()
    fig_reproduction()
    photos_pipeline_stages()
    fig_sensitivity()
    if (RESULTS / "evaluate" / "rerun_eval15.csv").exists():
        image_id, why = variants_pick()
        variants_tex(image_id, why, photos_variants(image_id))
    fig_abc_landscape()
    fig_runtime()
    if (RESULTS / "rtv_exposure" / "per_image.csv").exists():
        fig_rtv_exposure()
        photos_rtv_exposure()
    if (RESULTS / "exposure_sweep" / "per_image.csv").exists():
        fig_exposure_sweep()
    if (RESULTS / "evaluate_exposure" / "rerun_holdout.csv").exists():
        fig_paired_lol("rerun")
        fig_paired_lol("frozen")
    if (RESULTS / "cross_dataset" / "rerun_per_image.csv").exists():
        fig_cross_dataset()
        fig_gain_vs_brightness()
        picks = qualitative_picks()
        photos_qualitative(picks)
        qualitative_tex(picks)
        photos_first_stage(next(i for name, i, _ in picks if name == "eval15"))
    if (RESULTS / "fusion_analysis" / "per_image.csv").exists():
        fig_fusion()
    if (RESULTS / "stage_ablation" / "per_image.csv").exists():
        fig_stages()
    if (RESULTS / "sice" / "per_image.csv").exists():
        fig_sice()
        photos_sice()
    if (RESULTS / "fusion_analysis" / "noise_rule.json").exists():
        fig_noise()
    if (RESULTS / "sice2" / "per_image.csv").exists():
        fig_sice2()
        if (RESULTS / "sice2" / "per_image_abc.csv").exists():
            photos_sice2()
