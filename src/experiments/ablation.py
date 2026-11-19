"""Where does the pipeline lose quality? (added after the proposal's study)

On LOL, MSRCR of the input alone scores a higher SSIM and a lower LPIPS than the
whole pipeline (other_methods). This stage measures every intermediate image
of the compensation layer, for the RTV of three methods, and the main feature
layer, on every test set:

MSRCR   MSRCR of the RTV output (what the compensation layer starts from)
+HE     histogram equalisation
+gamma  the bilateral gamma correction
+BF     the bilateral filter, i.e. the compensation layer C
main    HE + WGIF of the input, the main feature layer M

The fused outputs are in fusion_analysis, MSRCR and HE of the input in other_methods."""

import numpy as np

from experiments.common import RESULTS, ROOT, Tee, format_table, out_dir, parallel_map, read_csv, write_csv
from experiments.exposure import selected_methods
from experiments.other_methods import test_sets
from experiments.study import CACHE, CFG, _main, _tag
from lowlight.color import to_uint8
from lowlight.data import load_pair, read_rgb, splits
from lowlight.enhance_ops import bilateral_filter, bilateral_gamma, equalize_rgb
from lowlight.metrics.suite import METRICS, all_metrics
from lowlight.pipeline import first_stage, main_layer
from lowlight.retinex import msrcr
from lowlight.variants import structure

METHODS = ("default", "tuned", "E", "N")
STAGES = ("MSRCR", "+HE", "+gamma", "+BF", "main")


def _job(item):
    image_id, method, spec = item
    low, high = load_pair(image_id)
    # LOL-v2 layers are cached by cross_dataset, which may still be writing them
    use_cache = not image_id.startswith("v2")
    path = CACHE / "structure" / method / f"{_tag(image_id)}.png"
    if CFG.reading == "chain":
        s8 = read_rgb(path) if use_cache and path.exists() else to_uint8(255.0 * structure(low, spec))
        images = {"MSRCR": msrcr(s8)}
    else:  # the other readings use the structure before it is rounded to 8 bits; the stage keeps its name
        images = {"MSRCR": first_stage(low, structure(low, spec), CFG)}
    images["+HE"] = equalize_rgb(images["MSRCR"])
    images["+gamma"] = bilateral_gamma(images["+HE"], CFG.gamma_sign) if CFG.gamma_sign else images["+HE"]
    images["+BF"] = bilateral_filter(images["+gamma"], CFG.bf_d, CFG.bf_sigma_color, CFG.bf_sigma_space)
    cached = CACHE / "comp" / method / f"{_tag(image_id)}.png"
    if use_cache and cached.exists() and not np.array_equal(read_rgb(cached), images["+BF"]):
        raise RuntimeError(f"compensation layer of {method} on {image_id} differs from the cached one")
    if method == "tuned":
        images["main"] = _main(image_id) if use_cache else main_layer(low, CFG)
    return [{"image": image_id, "method": method, "stage": k, **all_metrics(v, low, high)} for k, v in images.items()]


def run(workers):
    d = out_dir("stage_ablation")
    with Tee(d / "log.txt"):
        chosen = selected_methods()
        sets = test_sets()
        split_of = {i: k for k, v in sets.items() for i in v}
        # keep rows from an earlier run (fewer methods); compute only what is missing
        rows = read_csv(d / "per_image.csv") if (d / "per_image.csv").exists() else []
        done = {(r["image"], r["method"]) for r in rows}
        items = [(i, m, chosen[m]) for m in METHODS for v in sets.values() for i in v if (i, m) not in done]
        print(f"stage_ablation: {list(METHODS)} on " + ", ".join(f"{k} ({len(v)})" for k, v in sets.items())
              + f"; {len(items)} jobs to run")
        rows += [r for res in parallel_map(_job, items, workers, "stages") for r in res]
        for r in rows:
            r["split"] = split_of[r["image"]]
        write_csv(d / "per_image.csv", rows)
        others = RESULTS / "other_methods" / "per_image.csv"  # pipeline-independent: the main study's when absent
        others = read_csv(others if others.exists() else ROOT / "results" / "other_methods" / "per_image.csv")
        for name in sets:
            table = []
            for m in ("MSRCR", "HE"):
                sel = [r for r in others if r["split"] == name and r["method"] == m]
                table.append([f"{m} of the input", ""] + [float(np.mean([r[k] for r in sel])) for k in METRICS])
            for m in METHODS:
                for stage in STAGES:
                    sel = [r for r in rows if r["split"] == name and r["method"] == m and r["stage"] == stage]
                    if sel:
                        table.append([stage, m if stage != "main" else "-"] +
                                     [float(np.mean([r[k] for r in sel])) for k in METRICS])
            print(f"\n{name} (n = {len(sets[name])})")
            print(format_table(["stage", "RTV of"] + list(METRICS), table))


def run_tune(workers):
    """the same measurements on the tune set: an output stage chosen from these is chosen without
    looking at any test image."""
    d = out_dir("stage_ablation")
    with Tee(d / "log_tune.txt"):
        chosen = selected_methods()
        tune = splits()["tune"]
        path = d / "tune_per_image.csv"
        rows = read_csv(path) if path.exists() else []
        done = {(r["image"], r["method"]) for r in rows}
        items = [(i, m, chosen[m]) for m in METHODS for i in tune if (i, m) not in done]
        print(f"stage_ablation on the tune set: {list(METHODS)}, {len(tune)} images; {len(items)} jobs to run")
        rows += [r for res in parallel_map(_job, items, workers, "tune stages") for r in res]
        write_csv(path, rows)
        table = []
        for m in METHODS:
            for stage in STAGES:
                sel = [r for r in rows if r["method"] == m and r["stage"] == stage]
                if sel:
                    table.append([stage, m if stage != "main" else "-"] +
                                 [float(np.mean([r[k] for r in sel])) for k in METRICS])
        print(format_table(["stage", "RTV of"] + list(METRICS), table))
