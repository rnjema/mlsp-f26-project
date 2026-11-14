import math

import numpy as np
import pytest

from vcrvq.blocks import extract_blocks, merge_blocks
from vcrvq.metrics import bd_quality, bd_rate, global_ssim, mse, psnr, rate_metrics, recovery_tau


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


def test_bd_quality_known_offset_and_symmetry() -> None:
    # linear in log(rate), so the PCHIP fit is exact and offsets are recoverable
    rate = np.array([0.05, 0.1, 0.2, 0.4])
    quality = 20.0 + 10.0 * np.log2(rate / 0.05)
    assert bd_quality(rate, quality, rate, quality + 1.5) == pytest.approx(1.5, abs=1e-9)
    # a horizontal rate shift of x1.2 at 10 dB/octave moves the curve down 10*log2(1.2)
    assert bd_quality(rate, quality, rate * 1.2, quality + 1.5) == pytest.approx(
        1.5 - 10.0 * np.log2(1.2), abs=1e-9
    )
    assert bd_quality(rate, quality, rate, quality) == pytest.approx(0.0, abs=1e-9)


def test_bd_quality_rejects_bad_curves() -> None:
    rate = np.array([0.05, 0.1, 0.2, 0.4])
    quality = np.array([20.0, 24.0, 28.0, 32.0])
    with pytest.raises(ValueError):
        bd_quality([0.1, 0.2, 0.3], [1.0, 2.0, 3.0], rate, quality)
    with pytest.raises(ValueError):
        bd_quality(rate, quality, [0.1, 0.1, 0.2, 0.4], quality)
    with pytest.raises(ValueError):
        bd_quality(rate, quality, rate[::-1] * 8, quality)
    with pytest.raises(ValueError):
        bd_quality(rate, quality, np.array([1.0, 2.0, 3.0, 4.0]), quality)
