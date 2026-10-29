"""Smoke tests for the OpenCV/mediapy Y4M preview helpers (skipped if cv2 is absent)."""

import numpy as np
import pytest

pytest.importorskip("cv2", reason="preview helpers require opencv-python")

from vcrvq.io import YUVFrame, read_rgb_frames, show_y4m_preview, write_y4m


def _gray_frame(value: int, size: int = 16) -> YUVFrame:
    half = size // 2
    return YUVFrame(
        y=np.full((size, size), value, dtype=np.uint8),
        cb=np.full((half, half), 128, dtype=np.uint8),
        cr=np.full((half, half), 128, dtype=np.uint8),
    )


def test_read_rgb_frames_decodes_gray_without_drift(tmp_path):
    path = tmp_path / "gray.y4m"
    write_y4m(path, [_gray_frame(37), _gray_frame(200)])
    frames = read_rgb_frames(path)
    assert len(frames) == 2
    assert frames[0].shape == (16, 16, 3)
    for frame in frames:
        assert np.all(frame[..., 0] == frame[..., 1])
        assert np.all(frame[..., 1] == frame[..., 2])
    assert frames[0][0, 0, 0] == 37
    assert frames[1][0, 0, 0] == 200


def test_read_rgb_frames_limit_and_scale(tmp_path):
    path = tmp_path / "gray.y4m"
    write_y4m(path, [_gray_frame(128) for _ in range(4)])
    frames = read_rgb_frames(path, limit=2, scale=0.5)
    assert len(frames) == 2
    assert frames[0].shape == (8, 8, 3)


def test_read_rgb_frames_rejects_bad_scale(tmp_path):
    path = tmp_path / "gray.y4m"
    write_y4m(path, [_gray_frame(128)])
    with pytest.raises(ValueError, match="scale"):
        read_rgb_frames(path, scale=0.0)


def test_read_rgb_frames_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_rgb_frames(tmp_path / "missing.y4m")


def test_show_y4m_preview_runs(tmp_path):
    pytest.importorskip("mediapy", reason="preview display requires mediapy")
    pytest.importorskip("imageio_ffmpeg", reason="preview display requires imageio-ffmpeg")
    path = tmp_path / "gray.y4m"
    write_y4m(path, [_gray_frame(128) for _ in range(3)])
    show_y4m_preview(path, max_frames=3, fps=30, scale=0.5, title="smoke")
