"""Zero-DCE (Guo et al. 2020), a learned baseline trained without reference
images (on SICE, not on LOL), so it can be compared on every LOL image.

DCE-Net: seven 3 x 3 convolutions with 32 channels, ReLU, symmetric skip
concatenations (3+4, 2+5, 1+6) and a tanh output of 24 maps, i.e. eight
pixel-wise curve parameters r per colour channel. Each iteration applies the
quadratic light-enhancement curve x <- x + r (x^2 - x). The layer names follow
the authors' release so their weights (Epoch99.pth; see Data in README.md)
load directly; the output is rounded as torchvision.utils.save_image does."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from lowlight.color import to_uint8

WEIGHTS = Path(__file__).resolve().parents[2] / "data" / "weights" / "zero_dce_epoch99.pth"


class DCENet(nn.Module):
    def __init__(self, width=32, iterations=8):
        super().__init__()
        self.iterations = iterations
        self.e_conv1 = nn.Conv2d(3, width, 3, 1, 1)
        self.e_conv2 = nn.Conv2d(width, width, 3, 1, 1)
        self.e_conv3 = nn.Conv2d(width, width, 3, 1, 1)
        self.e_conv4 = nn.Conv2d(width, width, 3, 1, 1)
        self.e_conv5 = nn.Conv2d(2 * width, width, 3, 1, 1)
        self.e_conv6 = nn.Conv2d(2 * width, width, 3, 1, 1)
        self.e_conv7 = nn.Conv2d(2 * width, 3 * iterations, 3, 1, 1)

    def forward(self, x):
        relu = torch.relu
        x1 = relu(self.e_conv1(x))
        x2 = relu(self.e_conv2(x1))
        x3 = relu(self.e_conv3(x2))
        x4 = relu(self.e_conv4(x3))
        x5 = relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = relu(self.e_conv6(torch.cat([x2, x5], 1)))
        r = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))
        for k in range(self.iterations):
            rk = r[:, 3 * k:3 * k + 3]
            x = x + rk * (x * x - x)
        return x


_NET = None


def _net():
    global _NET
    if _NET is None:
        if not WEIGHTS.exists():
            raise FileNotFoundError(f"{WEIGHTS} is missing; download Epoch99.pth as described under Data in README.md")
        _NET = DCENet()
        _NET.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
        _NET.eval()
    return _NET


def zero_dce(low):
    """enhanced uint8 image of a uint8 RGB image."""
    x = torch.from_numpy(np.asarray(low, dtype=np.float32) / 255.0).permute(2, 0, 1)[None]
    with torch.no_grad():
        y = _net()(x)[0].permute(1, 2, 0).numpy().astype(np.float64)
    return to_uint8(255.0 * np.clip(y, 0.0, 1.0))
