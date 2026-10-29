"""LPIPS (Zhang, Isola, Efros, Shechtman, Wang 2018) through the authors'
`lpips` package: AlexNet features, v0.1 linear weights. A learned metric
needs the released weights, so this is the one metric not written here.
torchvision downloads the AlexNet weights (~233 MB) once into data/torch_cache."""

import os
from pathlib import Path

import numpy as np

_CACHE = Path(__file__).resolve().parents[3] / "data" / "torch_cache"
_model = None


def _load():
    global _model
    if _model is None:
        os.environ.setdefault("TORCH_HOME", str(_CACHE))
        import warnings

        import lpips
        import torch
        torch.set_num_threads(1)
        with warnings.catch_warnings():
            # torchvision's notice about the deprecated `pretrained` argument lpips uses
            warnings.simplefilter("ignore", UserWarning)
            _model = lpips.LPIPS(net="alex", version="0.1", verbose=False).eval()
    return _model


def lpips_distance(reference, image):
    import torch
    model = _load()

    def tensor(x):
        # np.array copies, so read-only arrays from PIL are fine
        return torch.from_numpy(np.array(x, dtype=np.float32)).permute(2, 0, 1)[None] / 127.5 - 1.0

    with torch.no_grad():
        return float(model(tensor(reference), tensor(image)).item())
