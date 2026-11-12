"""Luma quality metrics on uint8 frames of shape (T, H, W)."""
from __future__ import annotations

import numpy as np
from skimage.metrics import structural_similarity


def psnr_y(ref: np.ndarray, test: np.ndarray) -> float:
    """PSNR from the luma MSE pooled over all pixels of all frames (not a mean of per-frame PSNRs)."""
    mse = np.mean((ref.astype(np.float64) - test.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def _overlap(a, b):
    lo, hi = max(np.min(a), np.min(b)), min(np.max(a), np.max(b))
    return (lo, hi) if hi > lo else None


def _fit(x, y):
    return np.polyfit(x, y, min(3, len(x) - 1))  # Bjontegaard: cubic when >= 4 points


def _mean_on(poly, lo, hi):
    p = np.polyint(poly)
    return (np.polyval(p, hi) - np.polyval(p, lo)) / (hi - lo)


def bd_rate(rate_ref, q_ref, rate_test, q_test) -> float:
    """Bjontegaard delta rate (%) of test vs ref at equal quality, over the shared quality range.

    Negative means the test curve needs fewer bits. Returns nan without overlap.
    """
    rng = _overlap(q_ref, q_test)
    if rng is None:
        return float("nan")
    d = _mean_on(_fit(q_test, np.log(rate_test)), *rng) - _mean_on(_fit(q_ref, np.log(rate_ref)), *rng)
    return float((np.exp(d) - 1) * 100)


def bd_quality(rate_ref, q_ref, rate_test, q_test) -> float:
    """Bjontegaard delta quality (e.g. dB) of test vs ref over the shared log-rate range."""
    lr_ref, lr_test = np.log(rate_ref), np.log(rate_test)
    rng = _overlap(lr_ref, lr_test)
    if rng is None:
        return float("nan")
    return float(_mean_on(_fit(lr_test, q_test), *rng) - _mean_on(_fit(lr_ref, q_ref), *rng))


def shared_range(a, b):
    """The overlapping [lo, hi] of two value sets, or None."""
    return _overlap(a, b)


def ssim_y(ref: np.ndarray, test: np.ndarray) -> float:
    """Mean of per-frame SSIM with the Wang et al. (2004) settings: 11x11 Gaussian, sigma 1.5."""
    return float(np.mean([
        structural_similarity(r, t, data_range=255, gaussian_weights=True, sigma=1.5,
                              use_sample_covariance=False)
        for r, t in zip(ref, test)
    ]))
