"""Real exposure changes: the SICE Part 1 test scenes (Cai, Gu, Zhang 2018),
each photographed at several exposures and with one reference image.

Shots are area-downscaled to a 600 px long side (lowlight.data). The file
names do not order the exposures reliably and some "low" shots are
over-exposed, so the rule, fixed before any result, keeps a shot when its mean
max(R, G, B) is below half that of the scene's reference: 115 shots in 47
scenes. Nothing is tuned on SICE.

For every shot: the pipeline with the paper's RTV, the tuned fixed RTV, E and N
(ABC run per method, seed 0), the MSRCR stage of each (the pipeline's first
stage), and the reference methods HE, MSRCR, LIME and Zero-DCE."""

import json

import numpy as np

from experiments.common import RESULTS, Tee, format_table, out_dir, parallel_map, read_csv, write_csv
from experiments.exposure import selected_methods
from experiments.noise import normalised_noise
from experiments.study import CACHE, CFG, _tag
from lowlight.color import max_channel, to_uint8
from lowlight.data import load_pair, read_rgb, sice_images, write_rgb
from lowlight.enhance_ops import equalize_rgb
from lowlight.fusion import fuse
from lowlight.lime import lime
from lowlight.metrics.suite import METRICS, all_metrics
from lowlight.pipeline import compensation_layer, first_stage, main_layer, optimise_weights
from lowlight.retinex import msrcr
from lowlight.variants import label, structure
from lowlight.zero_dce import zero_dce

SICE_METHODS = ("default", "tuned", "E", "N")
REFERENCE = {"HE": equalize_rgb, "MSRCR": msrcr, "LIME": lime, "Zero-DCE": zero_dce}


def _brightness(img):
    return float(max_channel(np.asarray(img) / 255.0).mean())


def _keep_job(image_id):
    low, ref = load_pair(image_id)
    return image_id, _brightness(low), _brightness(ref)


def sice_shots(workers=1):
    """(kept image ids, brightness of every kept shot)."""
    rows = parallel_map(_keep_job, sice_images(), workers, "select")
    kept = [(i, b) for i, b, r in rows if b < 0.5 * r]
    return [i for i, _ in kept], dict(kept)


def _job(item):
    image_id, chosen = item
    low, high = load_pair(image_id)
    tag = _tag(image_id)
    main = main_layer(low, CFG)
    write_rgb(CACHE / "main" / f"{tag}.png", main)
    base = {"image": image_id, "scene": image_id.split("/")[1], "brightness": _brightness(low),
            "noise": normalised_noise(image_id)}
    rows = []
    for m in SICE_METHODS:
        s = structure(low, chosen[m])
        comp = compensation_layer(low, s, CFG)
        write_rgb(CACHE / "comp" / m / f"{tag}.png", comp)
        w, _, _ = optimise_weights(main, comp, CFG, seed=0)
        out = fuse(main, comp, w, CFG.correction)
        write_rgb(RESULTS / "sice" / "images" / m / f"{tag}.png", out)
        rows.append({**base, "method": m, "output": "pipeline", "w1": float(w[0]), "w2": float(w[1]),
                     **all_metrics(out, low, high)})
        first = first_stage(low, s, CFG)
        write_rgb(RESULTS / "sice" / "images" / f"msrcr_{m}" / f"{tag}.png", first)
        rows.append({**base, "method": m, "output": "MSRCR stage", **all_metrics(first, low, high)})
    for name, fn in REFERENCE.items():
        out = fn(low)
        write_rgb(RESULTS / "sice" / "images" / name / f"{tag}.png", out)
        rows.append({**base, "method": name, "output": "reference", **all_metrics(out, low, high)})
    return rows


def run(workers):
    d = out_dir("sice")
    with Tee(d / "log.txt"):
        chosen = selected_methods()
        shots, bright = sice_shots(workers)
        scenes = sorted({i.split("/")[1] for i in shots})
        (d / "shots.json").write_text(json.dumps(shots, indent=1) + "\n")
        print(f"sice: {len(shots)} under-exposed shots in {len(scenes)} scenes "
              f"(brightness {min(bright.values()):.3f} to {max(bright.values()):.3f}); {workers} workers")
        rows = [r for res in parallel_map(_job, [(i, chosen) for i in shots], workers, "sice") for r in res]
        for r in rows:  # exposure rank within the scene, 1 = darkest
            same = sorted(bright[i] for i in shots if i.split("/")[1] == r["scene"])
            r["rank"] = same.index(bright[r["image"]]) + 1
            r["shots_in_scene"] = len(same)
        write_csv(d / "per_image.csv", rows)
        table = []
        for out_kind in ("pipeline", "MSRCR stage", "reference"):
            for m in [*SICE_METHODS, *REFERENCE]:
                sel = [r for r in rows if r["method"] == m and r["output"] == out_kind]
                if sel:
                    table.append([out_kind, m] + [float(np.mean([r[k] for r in sel])) for k in METRICS])
        print(format_table(["output", "method"] + list(METRICS), table))


def _n_job(item):
    image_id, spec = item
    low, high = load_pair(image_id)
    tag = _tag(image_id)
    main = read_rgb(CACHE / "main" / f"{tag}.png")  # written by run()
    s = structure(low, spec)
    comp = compensation_layer(low, s, CFG)
    write_rgb(CACHE / "comp" / "N" / f"{tag}.png", comp)
    w, _, _ = optimise_weights(main, comp, CFG, seed=0)
    out = fuse(main, comp, w, CFG.correction)
    write_rgb(RESULTS / "sice" / "images" / "N" / f"{tag}.png", out)
    first = first_stage(low, s, CFG)
    write_rgb(RESULTS / "sice" / "images" / "msrcr_N" / f"{tag}.png", first)
    return (image_id, normalised_noise(image_id), {"w1": float(w[0]), "w2": float(w[1]), **all_metrics(out, low, high)},
            all_metrics(first, low, high))


def run_update_n(workers):
    """recompute variant N's rows of an earlier run (after a change to N) and every row's noise
    column, keeping the other methods' rows: the same code path as run() for N."""
    d = out_dir("sice")
    with Tee(d / "log_update_n.txt"):
        rows = read_csv(d / "per_image.csv")
        shots = json.loads((d / "shots.json").read_text())
        spec = selected_methods()["N"]
        print(f"sice: re-running N on {len(shots)} shots ({label(spec)}), {workers} workers")
        res = {i: (noise, pipe, first)
               for i, noise, pipe, first in parallel_map(_n_job, [(i, spec) for i in shots], workers, "sice N")}
        for r in rows:
            noise, pipe, first = res[r["image"]]
            r["noise"] = noise
            if r["method"] == "N" and r["output"] == "pipeline":
                r.update(pipe)
            elif r["method"] == "N" and r["output"] == "MSRCR stage":
                r.update(first)
        write_csv(d / "per_image.csv", rows)
        table = []
        for kind in ("pipeline", "MSRCR stage"):
            sel = [r for r in rows if r["method"] == "N" and r["output"] == kind]
            table.append([kind] + [float(np.mean([r[k] for r in sel])) for k in ("SSIM", "LPIPS")])
        print(format_table(["N output", "SSIM", "LPIPS"], table))
