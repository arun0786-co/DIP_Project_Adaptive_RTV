"""Figures for the report: reproduction check, pipeline stages, lambda/sigma
sensitivity, paired differences, ABC behaviour, runtimes and qualitative crops.
White background, one sans-serif font, dark ink, one accent colour; methods are
named on the axes, so no categorical palette is needed."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

from experiments.common import RESULTS, out_dir, read_csv  # noqa: E402
from experiments.paper_tables import TABLES  # noqa: E402
from experiments.study import read_rerun  # noqa: E402
from lowlight.color import to_uint8  # noqa: E402
from lowlight.data import PAPER_IMAGES, load_pair, read_rgb  # noqa: E402
from lowlight.enhance_ops import bilateral_filter, bilateral_gamma, equalize_rgb  # noqa: E402
from lowlight.filters import box_mean  # noqa: E402
from lowlight.fusion import FusionObjective, fuse  # noqa: E402
from lowlight.metrics.suite import HIGHER_IS_BETTER  # noqa: E402
from lowlight.pipeline import SunConfig, main_layer, optimise_weights  # noqa: E402
from lowlight.retinex import msrcr  # noqa: E402
from lowlight.variants import structure  # noqa: E402

INK, MUTED, GRID, ACCENT = "#222222", "#8a8a8a", "#e6e6e6", "#1f5fa8"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8.5,
    "axes.edgecolor": "#555555", "axes.labelcolor": INK, "text.color": INK, "xtick.color": "#444444",
    "ytick.color": "#444444", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "grid.color": GRID, "grid.linewidth": 0.6, "figure.facecolor": "white", "savefig.facecolor": "white",
    "savefig.dpi": 200, "savefig.bbox": "tight", "axes.titlesize": 9, "axes.titleweight": "bold",
})
SEQ = "Blues"
VARIANTS = ["A", "B", "C", "C0", "D"]


def _save(fig, name):
    path = out_dir("figures") / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path.relative_to(RESULTS.parent)}")


def fig_reproduction():
    rows = read_csv(RESULTS / "reproduce_paper10" / "per_image.csv")
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.8))
    for ax, metric in zip(axes, ("SD", "IE", "AG")):
        ours = np.array([r[f"chain+_normalize_{metric}"] for r in rows])
        paper = np.array(TABLES[metric]["paper"])
        lo, hi = min(ours.min(), paper.min()), max(ours.max(), paper.max())
        pad = 0.08 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=MUTED, lw=0.8, ls="--", zorder=1)
        ax.scatter(paper, ours, s=22, color=ACCENT, edgecolor="white", linewidth=0.8, zorder=2)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel(f"paper {metric}")
        ax.set_ylabel(f"ours {metric}")
        ax.set_title(f"{metric}: mean {ours.mean():.2f} vs {paper.mean():.2f}")
        ax.grid(True)
    fig.suptitle("Reproduced pipeline vs Sun et al. tables 3-5 (ten LOL images, dashed = equal)", y=1.04)
    _save(fig, "reproduction_vs_paper.png")


def fig_pipeline_stages(image_id="our485/59"):
    cfg = SunConfig()
    low, high = load_pair(image_id)
    s = structure(low, {"kind": "fixed", "lam": 0.01, "sigma": 3.0})
    s8 = to_uint8(255.0 * s)
    m = msrcr(s8)
    he = equalize_rgb(m)
    gam = bilateral_gamma(he)
    comp = bilateral_filter(gam)
    main = main_layer(low, cfg)
    w, _, _ = optimise_weights(main, comp, cfg, seed=0)
    out = fuse(main, comp, w, cfg.correction)
    panels = [("input", low), ("RTV structure", s8), ("MSRCR", m), ("HE", he), ("bilateral gamma", gam),
              ("bilateral filter = compensation", comp), ("HE + WGIF = main", main),
              (f"output (w1={w[0]:.2f}, w2={w[1]:.2f})", out), ("normal-light reference", high)]
    fig, axes = plt.subplots(3, 3, figsize=(8.4, 5.9))
    for ax, (title, img) in zip(axes.ravel(), panels):
        ax.imshow(img)
        ax.set_title(title, fontweight="normal")
        ax.axis("off")
    fig.suptitle(f"Pipeline stages on LOL {image_id} (the vase image of the paper's figs. 4 and 6)", y=1.0)
    _save(fig, "pipeline_stages.png")


def fig_sensitivity():
    rows = read_csv(RESULTS / "grid" / "summary.csv")
    off = next((r for r in rows if r["lam"] == 0), None)
    rows = [r for r in rows if r["lam"] > 0]
    tuned = json.loads((RESULTS / "grid" / "selected.json").read_text())["tuned"]
    lams = sorted({r["lam"] for r in rows})
    sigmas = sorted({r["sigma"] for r in rows})
    metrics = ["PSNR", "SSIM", "LPIPS", "NIQE", "LOE", "LOE_ref", "SD", "IE", "AG"]
    fmt = {"PSNR": "{:.2f}", "SSIM": "{:.4f}", "LPIPS": "{:.3f}", "NIQE": "{:.2f}", "LOE": "{:.0f}",
           "LOE_ref": "{:.0f}", "SD": "{:.1f}", "IE": "{:.3f}", "AG": "{:.2f}"}
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 9.0))
    for ax, metric in zip(axes.ravel(), metrics):
        grid = np.array([[next(r[metric] for r in rows if r["lam"] == lam and r["sigma"] == sig) for lam in lams]
                         for sig in sigmas])
        higher = HIGHER_IS_BETTER[metric]
        # darker = better in every panel
        im = ax.imshow(grid, cmap=SEQ if higher else SEQ + "_r", aspect="auto", origin="lower")
        span = max(grid.max() - grid.min(), 1e-12)
        for i in range(len(sigmas)):
            for j in range(len(lams)):
                v = grid[i, j]
                dark = (v - grid.min()) / span if higher else (grid.max() - v) / span
                ax.text(j, i, fmt[metric].format(v), ha="center", va="center",
                        fontsize=5.0 if metric == "SSIM" else 5.6, color="white" if dark > 0.6 else INK)
        for lam, sig, marker in ((0.01, 3.0, "s"), (tuned["lam"], tuned["sigma"], "o")):
            ax.scatter(lams.index(lam), sigmas.index(sig), s=170, marker=marker, facecolor="none",
                       edgecolor="#e07b00", linewidth=1.6)
        ax.set_xticks(range(len(lams)), [f"{v:g}" for v in lams], fontsize=6.5, rotation=45)
        ax.set_yticks(range(len(sigmas)), [f"{v:g}" for v in sigmas], fontsize=6.5)
        ax.set_xlabel("lambda")
        ax.set_ylabel("sigma")
        better = "higher" if higher else "lower"
        no_rtv = f"; no RTV {fmt[metric].format(off[metric])}" if off else ""
        ax.set_title(f"{metric} ({better} is better{no_rtv})", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02).ax.tick_params(labelsize=6)
    fig.suptitle("Fixed-parameter RTV: mean over the 40 tuning images, frozen ABC weights; darker = better\n"
                 "square = paper default (0.01, 3), circle = tuned by mean SSIM (0.001, 0.5)", y=1.0)
    fig.tight_layout()
    _save(fig, "sensitivity_heatmaps.png")

    # line view of the primary metric: one line per lambda, shaded light to dark by lambda
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0))
    shades = plt.get_cmap(SEQ)(np.linspace(0.35, 1.0, len(lams)))
    for ax, metric in zip(axes, ("SSIM", "PSNR")):
        for lam, colour in zip(lams, shades):
            vals = [next(r[metric] for r in rows if r["lam"] == lam and r["sigma"] == sig) for sig in sigmas]
            ax.plot(sigmas, vals, color=colour, lw=1.6, marker="o", ms=3.5, label=f"{lam:g}")
        title = f"{metric} against sigma, one line per lambda"
        if off:
            lo, hi = ax.get_ylim()
            if lo <= off[metric] <= hi:
                ax.axhline(off[metric], color=INK, lw=1.0, ls="--")
                ax.text(sigmas[0], off[metric], "no RTV", va="bottom", fontsize=7)
            else:
                title += f"\n(no RTV: {off[metric]:.4g}, off the scale)"
        ax.set_xlabel("sigma")
        ax.set_ylabel(f"mean {metric}")
        ax.grid(True)
        ax.set_title(title)
    axes[1].legend(title="lambda", fontsize=7, title_fontsize=7, frameon=False, loc="center left",
                   bbox_to_anchor=(1.0, 0.5))
    _save(fig, "sensitivity_lines.png")


def fig_paired_differences(setting="frozen"):
    if setting == "frozen":
        rows = read_csv(RESULTS / "evaluate" / "frozen_per_image.csv")
    else:
        rows = read_rerun()
    per = {}
    for r in rows:
        per.setdefault(r["method"], {}).setdefault(r["image"], []).append(r)
    images = sorted(per["default"])
    metrics = ["PSNR", "SSIM", "LPIPS", "NIQE", "LOE"]
    rows_of_comps = [([("tuned", "default"), ("none", "tuned")], ["tuned minus\ndefault", "no RTV minus\ntuned"]),
                     ([(m, "tuned") for m in VARIANTS], VARIANTS)]
    fig, axes = plt.subplots(2, len(metrics), figsize=(12.0, 6.0), gridspec_kw={"hspace": 0.45})
    rng = np.random.default_rng(0)
    for row, (comps, labels) in enumerate(rows_of_comps):
        for ax, metric in zip(axes[row], metrics):
            sign = 1.0 if HIGHER_IS_BETTER[metric] else -1.0
            for k, (m, ref) in enumerate(comps):
                diff = sign * np.array([np.mean([x[metric] for x in per[m][i]]) -
                                        np.mean([x[metric] for x in per[ref][i]]) for i in images])
                ax.scatter(k + rng.uniform(-0.2, 0.2, diff.size), diff, s=4, color=MUTED, alpha=0.55, linewidth=0)
                boots = diff[rng.integers(0, diff.size, size=(4000, diff.size))].mean(axis=1)
                lo, hi = np.percentile(boots, [2.5, 97.5])
                ax.plot([k, k], [lo, hi], color=ACCENT, lw=2.4, solid_capstyle="round", zorder=3)
                ax.scatter(k, diff.mean(), s=28, color=ACCENT, edgecolor="white", linewidth=0.8, zorder=4)
            ax.axhline(0, color=INK, lw=0.8)
            ax.set_xticks(range(len(comps)), labels, fontsize=7)
            ax.set_xlim(-0.6, len(comps) - 0.4)
            ax.set_title(metric)
            ax.grid(True, axis="y")
        axes[row, 0].set_ylabel("per-image difference\n(up is better)" if row == 0 else
                                "method minus tuned\n(up is better)")
    fig.suptitle(f"Per-image differences, eval15 + holdout (n = {len(images)}), {setting} ABC weights. "
                 "Top: the effect of tuning and of removing RTV; bottom: the variants against the tuned baseline.\n"
                 "Grey = one image, blue = mean with 95% bootstrap interval", y=1.0)
    _save(fig, f"paired_differences_{setting}.png")


def fig_abc(image_id="our485/6"):
    cfg = SunConfig()
    tag = image_id.replace("/", "_")
    grid = np.load(RESULTS / "reproduce_paper10" / "images" / f"{tag}_fitness_grid.npy")
    rows = {r["image"]: r for r in read_csv(RESULTS / "reproduce_paper10" / "per_image.csv")}
    low, _ = load_pair(image_id)
    main = read_rgb(RESULTS / "reproduce_paper10" / "images" / f"{tag}_main.png")
    comp = read_rgb(RESULTS / "reproduce_paper10" / "images" / f"{tag}_comp.png")
    histories = [optimise_weights(main, comp, cfg, seed=s)[2]["history"] for s in range(3)]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), gridspec_kw={"wspace": 0.6})
    ax = axes[0]
    im = ax.imshow(grid, origin="lower", extent=(0, 1, 0, 1), cmap=SEQ, aspect="auto")
    ax.set_xlabel("w2 (compensation layer)")
    ax.set_ylabel("w1 (main feature layer)")
    r = rows[image_id]
    ax.scatter(r["chain+_w2"], r["chain+_w1"], s=70, marker="o", facecolor="none", edgecolor="#e07b00",
               linewidth=1.6, label="ABC optimum", clip_on=False, zorder=3)
    ax.scatter(r["grid_w2"], r["grid_w1"], s=50, marker="+", color="#e07b00", linewidth=1.4,
               label="best grid point", clip_on=False, zorder=3)
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    ax.set_title(f"fitness (SD + IE + AG)/3, {image_id}")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    ax = axes[1]
    for s, h in enumerate(histories):
        ax.plot(np.arange(1, len(h) + 1), h, color=[ACCENT, "#5b8fd0", "#9dbbe3"][s], lw=1.4, label=f"seed {s}")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.3f"))
    ax.set_xlabel("ABC iteration")
    ax.set_ylabel("best fitness so far")
    ax.grid(True)
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("ABC convergence (n-pop 45, limit 90)")
    _save(fig, "abc_landscape_convergence.png")


def fig_runtime():
    path = RESULTS / "runtime" / "runtime.csv"
    if not path.exists():
        return
    rows = read_csv(path)
    methods = [r["method"] for r in rows]
    vals = [r["rtv_seconds_mean"] for r in rows]
    fig, ax = plt.subplots(figsize=(5.0, 2.6))
    ax.barh(range(len(rows)), vals, color=ACCENT, height=0.55)
    for k, v in enumerate(vals):
        ax.text(v, k, f"  {v:.1f} s", va="center", fontsize=7.5)
    ax.set_yticks(range(len(rows)), methods)
    ax.invert_yaxis()
    ax.set_xlabel("seconds per 400 x 600 image (single process)")
    ax.set_title("Cost of the RTV step per method")
    ax.set_xlim(0, max(vals) * 1.25)
    _save(fig, "runtime.png")


def _worst_crop(a, b, size=150):
    """top-left corner of the size x size window where a and b differ most."""
    diff = np.abs(a.astype(float) - b.astype(float)).mean(axis=2)
    local = box_mean(diff, size // 2)
    h, w = diff.shape
    local[:size // 2] = local[h - size // 2:] = -1
    local[:, :size // 2] = local[:, w - size // 2:] = -1
    i, j = np.unravel_index(np.argmax(local), local.shape)
    return max(i - size // 2, 0), max(j - size // 2, 0)


def fig_qualitative():
    rows = read_csv(RESULTS / "evaluate" / "frozen_per_image.csv")
    per = {}
    for r in rows:
        if r["image"].startswith("eval15"):
            per.setdefault(r["method"], {})[r["image"]] = r

    def gain(m, ref, i):
        return per[m][i]["SSIM"] - per[ref][i]["SSIM"]

    imgs = sorted(per["tuned"])
    picks = [  # (image, the two methods whose difference picks the crop, why)
        (max(imgs, key=lambda i: gain("tuned", "default", i)), ("default", "tuned"),
         "largest SSIM gain of tuned over default"),
        (max(imgs, key=lambda i: gain("C0", "tuned", i)), ("tuned", "C0"), "largest SSIM gain of C0 over tuned"),
        (min(imgs, key=lambda i: gain("C0", "tuned", i)), ("tuned", "C0"), "largest SSIM loss of C0 against tuned"),
    ]
    methods = ["default", "tuned", "none", "A", "B", "C0"]
    names = {"none": "no RTV"}
    cols = ["input", "reference"] + methods
    fig, axes = plt.subplots(2 * len(picks), len(cols), figsize=(1.4 * len(cols), 3.05 * len(picks)))
    for k, (image_id, pair, why) in enumerate(picks):
        tag = image_id.replace("/", "_")
        low, high = load_pair(image_id)
        outs = {m: read_rgb(RESULTS / "evaluate" / "images_frozen" / m / f"{tag}.png") for m in methods}
        structs = {m: read_rgb(RESULTS / "cache" / "structure" / m / f"{tag}.png") for m in methods}
        i, j = _worst_crop(outs[pair[0]], outs[pair[1]])
        crop = (slice(i, i + 150), slice(j, j + 150))
        for c, name in enumerate(cols):
            img = {"input": np.clip(low.astype(float) * 4, 0, 255).astype(np.uint8),
                   "reference": high}.get(name, outs.get(name))
            ax = axes[2 * k, c]
            ax.imshow(img[crop])
            ax.set_xticks([])
            ax.set_yticks([])
            if name == "input":
                title = "input (x4)"
            elif name == "reference":
                title = "reference"
            else:
                title = f"{names.get(name, name)}\nSSIM {per[name][image_id]['SSIM']:.3f}"
            ax.set_title(title, fontsize=7, fontweight="normal")
            ax2 = axes[2 * k + 1, c]
            ax2.set_xticks([])
            ax2.set_yticks([])
            if name in structs:
                ax2.imshow(np.clip(structs[name][crop].astype(float) * 4, 0, 255).astype(np.uint8))
                ax2.set_title("RTV output (x4)" if name != "none" else "input (x4)", fontsize=6.5,
                              fontweight="normal", color=MUTED)
            else:
                ax2.axis("off")
        axes[2 * k, 0].set_ylabel(f"{image_id}\n{why}", fontsize=6.5)
    fig.suptitle("150 x 150 crops (eval15, frozen weights); each crop is where the two compared methods differ "
                 "most.\nSecond row of each image: what the compensation layer starts from. C and D look like C0 "
                 "and B at this scale.", y=1.0)
    fig.tight_layout()
    _save(fig, "qualitative_crops.png")
    (out_dir("figures") / "qualitative_crops.txt").write_text(
        "\n".join(f"{image_id}: {why} (crop where {pair[0]} and {pair[1]} differ most)"
                  for image_id, pair, why in picks) + "\n")


def run(workers):
    print("figures:")
    fig_reproduction()
    fig_pipeline_stages()
    fig_abc()
    if (RESULTS / "grid" / "summary.csv").exists():
        fig_sensitivity()
    if (RESULTS / "evaluate" / "frozen_per_image.csv").exists():
        fig_paired_differences("frozen")
        fig_qualitative()
    if read_rerun():
        fig_paired_differences("rerun")
    fig_runtime()
