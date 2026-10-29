"""Lightness order error (Wang, Zheng, Hu, Li 2013).

Lightness is the max over RGB. For every pair of pixels, an error is counted
when the order L(x) >= L(y) in the reference differs from the order in the
enhanced image; LOE is the mean count per pixel. The pairwise count is
quadratic in the pixel number, so both lightness maps are subsampled every
`step` pixels with step = floor(min(h, w) / 50) (pixels step-1, 2 step-1, ...),
giving 50 x 75 = 3750 pixels for a 400 x 600 LOL image. Lower is better."""

import numpy as np


def loe(reference, enhanced, short_side=50):
    a = np.asarray(reference, dtype=np.float64).max(axis=2)
    b = np.asarray(enhanced, dtype=np.float64).max(axis=2)
    step = max(1, min(a.shape) // short_side)
    a = a[step - 1::step, step - 1::step].ravel()
    b = b[step - 1::step, step - 1::step].ravel()
    errors = 0
    for start in range(0, a.size, 512):  # chunks keep memory small
        ua = a[start:start + 512, None] >= a[None, :]
        ub = b[start:start + 512, None] >= b[None, :]
        errors += int(np.count_nonzero(ua != ub))
    return errors / a.size
