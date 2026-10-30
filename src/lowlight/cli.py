"""The lowlight command.

    lowlight enhance photo.jpg -o photo_out.png
    lowlight enhance shots/ -o out/ --method sun2022
    lowlight metrics out.png --reference normal.png --input low.png
    lowlight methods

Inputs larger than --max-side (600 px, LOL's size, at which every setting was
selected) are area-downscaled first; --max-side 0 keeps the full size."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from lowlight.api import DEFAULT, METHODS, enhance
from lowlight.data import write_rgb

SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MAX_SIDE = 600


def load(path, max_side=MAX_SIDE):
    """uint8 RGB, area-downscaled so the long side is at most max_side (0: no limit)."""
    img = Image.open(path).convert("RGB")
    if max_side and max(img.size) > max_side:
        scale = max_side / max(img.size)
        img = img.resize((round(img.size[0] * scale), round(img.size[1] * scale)), Image.Resampling.BOX)
    return np.asarray(img)


def _files(paths):
    files = []
    for p in paths:
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in SUFFIXES)
        elif p.exists():
            files.append(p)
        else:
            sys.exit(f"lowlight: {p} does not exist")
    if not files:
        sys.exit("lowlight: no images found")
    return files


def _enhance(args):
    files = _files(args.inputs)
    single = len(files) == 1 and args.output.suffix.lower() in SUFFIXES
    for f in files:
        low = load(f, args.max_side)
        target = args.output if single else args.output / f"{f.stem}.png"
        start = time.time()
        write_rgb(target, enhance(low, args.method, args.seed))
        print(f"{f} -> {target} ({low.shape[1]} x {low.shape[0]}, {args.method}, {time.time() - start:.1f} s)")


def _methods(args):
    width = max(map(len, METHODS))
    for name, (_, text) in METHODS.items():
        print(f"{name:{width}s}  {text}" + ("  [default]" if name == DEFAULT else ""))


def _metrics(args):
    from lowlight.metrics.fullref import psnr, ssim
    from lowlight.metrics.loe import loe
    from lowlight.metrics.niqe import niqe
    from lowlight.metrics.paper import ag, ie, sd

    out = load(args.image, args.max_side)
    scores = {}
    if args.reference:
        ref = load(args.reference, args.max_side)
        if ref.shape != out.shape:
            sys.exit(f"lowlight: reference is {ref.shape}, image is {out.shape}")
        scores.update(PSNR=psnr(ref, out), SSIM=ssim(ref, out))
        try:
            from lowlight.metrics.perceptual import lpips_distance
            scores["LPIPS"] = lpips_distance(ref, out)
        except ImportError:
            print("LPIPS skipped: it needs the learned extra (torch, lpips)")
    scores["NIQE"] = niqe(out)
    if args.input:
        low = load(args.input, args.max_side)
        if low.shape != out.shape:
            sys.exit(f"lowlight: input is {low.shape}, image is {out.shape}")
        scores["LOE"] = loe(low, out)
    scores.update(SD=sd(out), IE=ie(out), AG=ag(out))
    for name, value in scores.items():
        print(f"{name:6s} {value:.4f}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="lowlight", description="Low-light image enhancement: Sun et al. (2022) "
                                     "as reproduced, the noise-aware RTV variants, and reference methods.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("enhance", help="enhance images or folders of images")
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("-o", "--output", type=Path, required=True,
                   help="output file for one input, otherwise a folder (written as <name>.png)")
    p.add_argument("-m", "--method", default=DEFAULT, choices=list(METHODS), help=f"default {DEFAULT}")
    p.add_argument("--seed", type=int, default=0, help="ABC seed of the sun2022 methods")
    p.add_argument("--max-side", type=int, default=MAX_SIDE, help="downscale larger inputs to this long side")
    p.set_defaults(run=_enhance)
    p = sub.add_parser("methods", help="list the methods")
    p.set_defaults(run=_methods)
    p = sub.add_parser("metrics", help="score an enhanced image")
    p.add_argument("image", type=Path)
    p.add_argument("--reference", type=Path, help="normal-light image: PSNR, SSIM, LPIPS")
    p.add_argument("--input", type=Path, help="low-light input: LOE")
    p.add_argument("--max-side", type=int, default=MAX_SIDE,
                   help="downscale all images to this long side first, as enhance does")
    p.set_defaults(run=_metrics)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
