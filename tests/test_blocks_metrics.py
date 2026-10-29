import math

import numpy as np
import pytest

from vcrvq.blocks import extract_blocks, merge_blocks
from vcrvq.metrics import bd_rate, global_ssim, mse, psnr, rate_metrics, recovery_tau


def test_identity_blocks_and_metrics() -> None:
    frame = np.arange(16 * 24, dtype=np.uint16).reshape(16, 24).astype(np.uint8)
    reconstructed = merge_blocks(extract_blocks(frame, 8), 16, 24, 8)
    assert np.array_equal(frame, reconstructed)
    assert mse(frame, reconstructed) == 0
    assert math.isinf(psnr(frame, reconstructed))
    assert global_ssim(frame, reconstructed) == 1


def test_metric_shape_mismatch_rejected() -> None:
    with pytest.raises(ValueError):
        mse(np.zeros((2, 2)), np.zeros((2, 3)))


def test_rate_and_known_bd_rate() -> None:
    bpp, kbps = rate_metrics(1000, 10, 20, 25, 30)
    assert bpp == 1.6
    assert kbps == 24
    quality = np.array([25.0, 30.0, 35.0, 40.0])
    anchor = np.array([100.0, 200.0, 400.0, 800.0])
    assert bd_rate(anchor, quality, anchor * 1.1, quality) == pytest.approx(10.0, abs=1e-6)


def test_bd_rate_rejects_no_overlap_and_nonmonotone() -> None:
    with pytest.raises(ValueError):
        bd_rate([1, 2, 3, 4], [1, 2, 3, 4], [4, 3, 2, 1], [1, 2, 3, 4])
    with pytest.raises(ValueError):
        bd_rate([1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4], [5, 6, 7, 8])


def test_recovery_requires_consecutive_frames() -> None:
    lossless = np.full(8, 30.0)
    lossy = np.array([30, 20, 29.5, 25, 29.5, 29.5, 29.5, 30])
    assert recovery_tau(lossless, lossy, event_frame=1) == 3
