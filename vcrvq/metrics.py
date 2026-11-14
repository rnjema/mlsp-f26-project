"""Quality, rate, uncertainty, recovery, and BD-rate metrics."""

from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import PchipInterpolator


def mse(reference: np.ndarray, reconstruction: np.ndarray) -> float:
    if reference.shape != reconstruction.shape or reference.size == 0:
        raise ValueError("metric inputs must have identical non-empty shapes")
    error = reference.astype(np.float64) - reconstruction.astype(np.float64)
    return float(np.mean(error * error))


def psnr(reference: np.ndarray, reconstruction: np.ndarray, peak: float = 255.0) -> float:
    error = mse(reference, reconstruction)
    return math.inf if error == 0 else 10.0 * math.log10(peak * peak / error)


def sequence_psnr(reference: np.ndarray, reconstruction: np.ndarray, peak: float = 255.0) -> float:
    return psnr(reference, reconstruction, peak)


def global_ssim(reference: np.ndarray, reconstruction: np.ndarray, peak: float = 255.0) -> float:
    if reference.shape != reconstruction.shape or reference.size == 0:
        raise ValueError("SSIM inputs must have identical non-empty shapes")
    x = reference.astype(np.float64).reshape(-1)
    y = reconstruction.astype(np.float64).reshape(-1)
    if np.array_equal(x, y):
        return 1.0
    c1 = (0.01 * peak) ** 2
    c2 = (0.03 * peak) ** 2
    mx, my = float(x.mean()), float(y.mean())
    vx, vy = float(x.var()), float(y.var())
    covariance = float(np.mean((x - mx) * (y - my)))
    return ((2 * mx * my + c1) * (2 * covariance + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))


def mean_frame_metrics(reference: np.ndarray, reconstruction: np.ndarray) -> tuple[float, float]:
    if reference.ndim != 3 or reference.shape != reconstruction.shape:
        raise ValueError("frame stacks must have shape (frames, height, width)")
    return (
        float(np.mean([psnr(a, b) for a, b in zip(reference, reconstruction, strict=True)])),
        float(np.mean([global_ssim(a, b) for a, b in zip(reference, reconstruction, strict=True)])),
    )


def rate_metrics(total_bytes: int, frames: int, width: int, height: int, fps: float) -> tuple[float, float]:
    if min(total_bytes, frames, width, height) < 0 or not frames or not width or not height or fps <= 0:
        raise ValueError("invalid rate inputs")
    bits = total_bytes * 8
    return bits / (frames * width * height), bits * fps / frames / 1000.0


def bd_rate(anchor_rate: np.ndarray, anchor_quality: np.ndarray, test_rate: np.ndarray, test_quality: np.ndarray) -> float:
    curves = []
    for rate, quality in ((anchor_rate, anchor_quality), (test_rate, test_quality)):
        rate = np.asarray(rate, dtype=float)
        quality = np.asarray(quality, dtype=float)
        if len(rate) < 4 or rate.shape != quality.shape or np.any(rate <= 0) or not np.all(np.isfinite(rate)) or not np.all(np.isfinite(quality)):
            raise ValueError("BD-rate needs four finite positive-rate points per curve")
        order = np.argsort(quality)
        rate, quality = rate[order], quality[order]
        if np.any(np.diff(quality) <= 0) or np.any(np.diff(rate) <= 0):
            raise ValueError("BD-rate requires strictly monotone rate-quality curves")
        curves.append((np.log(rate), quality))
    lower = max(curves[0][1][0], curves[1][1][0])
    upper = min(curves[0][1][-1], curves[1][1][-1])
    if upper <= lower:
        raise ValueError("BD-rate curves have no shared quality interval")
    grid = np.linspace(lower, upper, 1000)
    log_anchor = PchipInterpolator(curves[0][1], curves[0][0])(grid)
    log_test = PchipInterpolator(curves[1][1], curves[1][0])(grid)
    mean_log_difference = float(np.trapezoid(log_test - log_anchor, grid) / (upper - lower))
    return (math.exp(mean_log_difference) - 1.0) * 100.0


def bd_quality(anchor_rate: np.ndarray, anchor_quality: np.ndarray, test_rate: np.ndarray, test_quality: np.ndarray) -> float:
    """Bjontegaard delta quality (e.g. dB) of test vs anchor over the shared log-rate range.

    Positive means the test curve reaches higher quality at equal rate.
    """
    curves = []
    for rate, quality in ((anchor_rate, anchor_quality), (test_rate, test_quality)):
        rate = np.asarray(rate, dtype=float)
        quality = np.asarray(quality, dtype=float)
        if len(rate) < 4 or rate.shape != quality.shape or np.any(rate <= 0) or not np.all(np.isfinite(rate)) or not np.all(np.isfinite(quality)):
            raise ValueError("BD-quality needs four finite positive-rate points per curve")
        order = np.argsort(rate)
        rate, quality = rate[order], quality[order]
        if np.any(np.diff(rate) <= 0) or np.any(np.diff(quality) <= 0):
            raise ValueError("BD-quality requires strictly monotone rate-quality curves")
        curves.append((np.log(rate), quality))
    lower = max(curves[0][0][0], curves[1][0][0])
    upper = min(curves[0][0][-1], curves[1][0][-1])
    if upper <= lower:
        raise ValueError("BD-quality curves have no shared rate interval")
    grid = np.linspace(lower, upper, 1000)
    anchor_curve = PchipInterpolator(curves[0][0], curves[0][1])(grid)
    test_curve = PchipInterpolator(curves[1][0], curves[1][1])(grid)
    return float(np.trapezoid(test_curve - anchor_curve, grid) / (upper - lower))


def paired_bootstrap_interval(differences: np.ndarray, seed: int = 0, samples: int = 10000) -> tuple[float, float, float]:
    values = np.asarray(differences, dtype=float)
    if values.ndim != 1 or not len(values):
        raise ValueError("paired differences must be a non-empty vector")
    rng = np.random.default_rng(seed)
    means = np.mean(rng.choice(values, size=(samples, len(values)), replace=True), axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(values.mean()), float(low), float(high)


def recovery_tau(lossless_psnr: np.ndarray, lossy_psnr: np.ndarray, event_frame: int, tolerance_db: float = 1.0, consecutive: int = 3) -> int | None:
    if lossless_psnr.shape != lossy_psnr.shape or not 0 <= event_frame < len(lossless_psnr):
        raise ValueError("invalid recovery trace")
    within = lossy_psnr >= lossless_psnr - tolerance_db
    for start in range(event_frame, len(within) - consecutive + 1):
        if np.all(within[start : start + consecutive]):
            return start - event_frame
    return None
