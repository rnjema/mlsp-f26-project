from fractions import Fraction
from pathlib import Path

import numpy as np

from vcrvq.experiment import smoke_run
from vcrvq.io import YUVFrame, count_frames, iter_y4m, write_y4m
from vcrvq.motion import motion_predict, reconstruct_from_motion


def test_y4m_roundtrip(tmp_path: Path) -> None:
    y = np.arange(16 * 16, dtype=np.uint8).reshape(16, 16)
    cb = np.full((8, 8), 100, dtype=np.uint8)
    cr = np.full((8, 8), 140, dtype=np.uint8)
    frames = [YUVFrame(y, cb, cr), YUVFrame(np.flipud(y), cb, cr)]
    path = tmp_path / "clip.y4m"
    write_y4m(path, frames, Fraction(30000, 1001))
    info, count = count_frames(path)
    assert (info.width, info.height, info.fps, count) == (16, 16, Fraction(30000, 1001), 2)
    loaded = list(iter_y4m(path))
    assert np.array_equal(loaded[1].y, frames[1].y)


def test_motion_prediction_and_decoder_agree() -> None:
    reference = np.zeros((24, 24), dtype=np.uint8)
    reference[8:16, 8:16] = 200
    current = np.zeros_like(reference)
    current[8:16, 9:17] = 200
    prediction, vectors = motion_predict(current, reference, block_size=8, search_radius=2)
    assert np.array_equal(prediction, reconstruct_from_motion(reference, vectors, 8))


def test_smoke_pipeline() -> None:
    config = {
        "id": "test", "data": {"frames": 4, "height": 24, "width": 24},
        "codec": {"block_size": 8, "level_shift": 128, "stages": 2, "codebook_size": 4, "max_iterations": 10},
        "transport": {"payload_bytes": 20, "parity_fraction": 0.2, "policies": {"equal": [1, 1], "unequal": [8, 4]}},
    }
    result = smoke_run(config)
    assert result["identity"]["mse"] == 0
    assert result["entropy"]["roundtrip"]
    assert result["transport"]["zero_loss_fec_roundtrip"]
