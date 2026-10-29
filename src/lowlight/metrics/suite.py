"""All evaluation metrics in one call."""

from lowlight.metrics.fullref import psnr, ssim
from lowlight.metrics.loe import loe
from lowlight.metrics.niqe import niqe
from lowlight.metrics.paper import ag, ie, sd
from lowlight.metrics.perceptual import lpips_distance

METRICS = ("PSNR", "SSIM", "LPIPS", "NIQE", "LOE", "LOE_ref", "SD", "IE", "AG")
# True where a larger value is better
HIGHER_IS_BETTER = {"PSNR": True, "SSIM": True, "LPIPS": False, "NIQE": False, "LOE": False,
                    "LOE_ref": False, "SD": True, "IE": True, "AG": True}


def all_metrics(output, low, high):
    """output, low (input) and high (normal-light reference) as uint8 RGB.
    LOE is measured against the low-light input (the usual definition),
    LOE_ref against the normal-light image."""
    return {"PSNR": psnr(high, output), "SSIM": ssim(high, output), "LPIPS": lpips_distance(high, output),
            "NIQE": niqe(output), "LOE": loe(low, output), "LOE_ref": loe(high, output),
            "SD": sd(output), "IE": ie(output), "AG": ag(output)}
