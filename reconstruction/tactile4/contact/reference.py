"""Separate first-press adaptation experiment. Never merged into standard scores."""

import numpy as np
from reconstruct import median
from scipy.ndimage import gaussian_filter


def prior(n, l, p, d):
    ref = np.load(f"run/{n}.ref.npz")
    k = np.searchsorted(l["ids"], ref["ids"])
    assert np.array_equal(l["ids"][k], ref["ids"])
    diff = median(ref["y"] - p[k])
    diff[d <= 1.5] = np.nan

    def smooth(x):
        return gaussian_filter(x.reshape(45, 45), 0.8).ravel()

    correction = smooth(np.nan_to_num(diff).clip(-6, 6)) / (
        smooth(np.isfinite(diff).astype(float)) + 0.08
    )
    correction *= np.clip(d / 2, 0, 1)
    return correction, k[-1] + 1


def adapt(p, tm, correction):
    return p + correction * tm[:, 0, None] / 17
