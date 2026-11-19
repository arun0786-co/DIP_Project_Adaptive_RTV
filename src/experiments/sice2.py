"""A held-out multi-exposure test: SICE Part 2 (Cai, Gu, Zhang 2018), the part
Zero-DCE's authors tested on (Zero-DCE was trained on Part 1, from which our
SICE Part 1 shots come). Planned in the fourth amendment of
docs/variants_and_protocol.md before the data were downloaded.

Shots: Zero-DCE's own test rule (Guo et al. 2020), the first three images of a
sequence of seven and the first four of a sequence of nine, each with its
sequence's reference, area-downscaled to a 600 px long side (lowlight.data).
Nothing is tuned here.

Outputs per shot: the eight methods of the lowlight command run through
lowlight.api (sun2022 and sun2022-tuned with ABC seed 0), the pipeline with E
and with N (ABC seed 0), the first stage (MSRCR of the RTV output) with the
tuned fixed RTV and with E, and the first stage with N computed with the noise
estimate used before the fourth amendment. The four outputs that run ABC take
most of the time, so they are a second stage (sice2_abc); both write their own
file and per_image.csv holds whatever has been computed."""

import json

import numpy as np

from experiments.common import RESULTS, Tee, format_table, out_dir, parallel_map, read_csv, write_csv
from experiments.exposure import selected_methods
from experiments.study import CFG, _tag
from lowlight import api
from lowlight.color import max_channel, to_uint8
from lowlight.data import load_pair, sice2_images, write_rgb
from lowlight.fusion import fuse
from lowlight.metrics.suite import METRICS, all_metrics
from lowlight.pipeline import SunConfig, compensation_layer, first_stage, main_layer, optimise_weights
from lowlight.retinex import msrcr
from lowlight.variants import normalised_noise_std, structure

COMMAND = tuple(api.METHODS)
EXTRA = ("pipeline E (ABC)", "pipeline N (ABC)", "first stage tuned", "first stage E",
         "msrcr-n, previous estimate")
ABC_OUTPUTS = ("sun2022", "sun2022-tuned", "pipeline E (ABC)", "pipeline N (ABC)")
BASELINES = (("sun2022", "default"), ("sun2022-tuned", "tuned"))
ADAPTIVE = (("pipeline E (ABC)", "E"), ("pipeline N (ABC)", "N"))


def _brightness(img):
    return float(max_channel(np.asarray(img) / 255.0).mean())


def _pipelines(low, chosen, pairs):
    """the pipeline on CFG with the RTV settings named in pairs, ABC seed 0."""
    main = main_layer(low, CFG)
    outputs = {}
    for name, key in pairs:
        comp = compensation_layer(low, structure(low, chosen[key]), CFG)
        w, _, _ = optimise_weights(main, comp, CFG, seed=0)
        outputs[name] = fuse(main, comp, w, CFG.correction)
    return outputs


def _job(item):
    image_id, chosen, abc = item
    low, high = load_pair(image_id)
    tag = _tag(image_id)
    if abc:
        if CFG == SunConfig():
            outputs = {m: api.enhance(low, m) for m in ("sun2022", "sun2022-tuned")}
            outputs.update(_pipelines(low, chosen, ADAPTIVE))
        else:  # the command's two baselines are on the study's own setting, so they are built on CFG here
            outputs = _pipelines(low, chosen, BASELINES + ADAPTIVE)
    else:
        outputs = {m: api.enhance(low, m) for m in COMMAND if m not in ABC_OUTPUTS}
        outputs["first stage tuned"] = first_stage(low, structure(low, chosen["tuned"]), CFG)
        outputs["first stage E"] = first_stage(low, structure(low, chosen["E"]), CFG)
        previous = dict(chosen["N"], exclude_clipped=False)
        outputs["msrcr-n, previous estimate"] = msrcr(to_uint8(255.0 * structure(low, previous)))
    sequence, shot = image_id.split("/")[1:]
    base = {"image": image_id, "sequence": sequence, "shot": int(shot), "brightness": _brightness(low),
            "noise": normalised_noise_std(low / 255.0),
            "noise_previous": normalised_noise_std(low / 255.0, exclude_clipped=False)}
    rows = []
    for name, out in outputs.items():
        if name in ("msrcr-n", "sun2022", "zero-dce", "pipeline-n"):
            write_rgb(RESULTS / "sice2" / "images" / name / f"{tag}.png", out)
        rows.append({**base, "method": name, **all_metrics(out, low, high)})
    return rows


def _read_phase(path):
    """the other phase's rows, with the integer columns read_csv turns into floats turned back."""
    rows = read_csv(path)
    for r in rows:
        for k in ("sequence", "shot", "rank", "shots_in_sequence"):
            r[k] = int(r[k])
    return rows


def run(workers, abc=False):
    d = out_dir("sice2")
    part = "abc" if abc else "fast"
    with Tee(d / f"log_{part}.txt"):
        chosen = selected_methods()
        shots = sice2_images()
        (d / "shots.json").write_text(json.dumps(shots, indent=1) + "\n")
        sequences = sorted({i.split("/")[1] for i in shots}, key=int)
        print(f"sice2 ({part}): {len(shots)} shots of {len(sequences)} sequences (Zero-DCE's test rule), "
              f"{workers} workers")
        rows = [r for res in parallel_map(_job, [(i, chosen, abc) for i in shots], workers, f"sice2 {part}")
                for r in res]
        bright = {r["image"]: r["brightness"] for r in rows}
        by_sequence = {}
        for i in shots:
            by_sequence.setdefault(i.split("/")[1], []).append(i)
        for r in rows:  # exposure rank within the sequence among the selected shots, 1 = darkest
            same = sorted(bright[i] for i in by_sequence[r["sequence"]])
            r["rank"] = same.index(r["brightness"]) + 1
            r["shots_in_sequence"] = len(same)
        write_csv(d / f"per_image_{part}.csv", rows)
        other = d / f"per_image_{'fast' if abc else 'abc'}.csv"
        rows = (_read_phase(other) if other.exists() else []) + rows
        write_csv(d / "per_image.csv", rows)
        table = [[m] + [float(np.mean([r[k] for r in rows if r["method"] == m])) for k in METRICS]
                 for m in [*COMMAND, *EXTRA] if any(r["method"] == m for r in rows)]
        print(format_table(["method"] + list(METRICS), table))


def run_abc(workers):
    run(workers, abc=True)
