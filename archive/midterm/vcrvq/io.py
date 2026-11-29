"""YUV4MPEG2 I/O with explicit 8-bit 4:2:0 validation."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import shutil
from typing import BinaryIO, Iterator

import numpy as np


@dataclass(frozen=True)
class Y4MInfo:
    width: int
    height: int
    fps: Fraction
    chroma: str
    interlace: str
    header: str

    @property
    def frame_bytes(self) -> int:
        if self.chroma not in {"420", "420jpeg", "420mpeg2", "420paldv"}:
            raise ValueError(f"unsupported chroma format: {self.chroma}")
        return self.width * self.height * 3 // 2


@dataclass(frozen=True)
class YUVFrame:
    y: np.ndarray
    cb: np.ndarray
    cr: np.ndarray


def parse_y4m_header(line: bytes) -> Y4MInfo:
    if not line.startswith(b"YUV4MPEG2 "):
        raise ValueError("not a YUV4MPEG2 file")
    fields = {}
    for token in line.decode("ascii").strip().split()[1:]:
        fields[token[0]] = token[1:]
    missing = {"W", "H", "F"} - fields.keys()
    if missing:
        raise ValueError(f"missing Y4M fields: {sorted(missing)}")
    fps_num, fps_den = (int(part) for part in fields["F"].split(":"))
    chroma = fields.get("C", "420jpeg").lower()
    if chroma.startswith("420"):
        chroma = "420"
    info = Y4MInfo(
        width=int(fields["W"]),
        height=int(fields["H"]),
        fps=Fraction(fps_num, fps_den),
        chroma=chroma,
        interlace=fields.get("I", "?"),
        header=line.decode("ascii").strip(),
    )
    if info.width % 2 or info.height % 2:
        raise ValueError("4:2:0 requires even width and height")
    _ = info.frame_bytes
    return info


def read_info(path: Path) -> Y4MInfo:
    with path.open("rb") as stream:
        return parse_y4m_header(stream.readline())


def _read_frame(stream: BinaryIO, info: Y4MInfo) -> YUVFrame | None:
    marker = stream.readline()
    if not marker:
        return None
    if not marker.startswith(b"FRAME"):
        raise ValueError(f"invalid frame marker at byte {stream.tell()}: {marker[:32]!r}")
    payload = stream.read(info.frame_bytes)
    if len(payload) != info.frame_bytes:
        raise ValueError("truncated Y4M frame payload")
    y_size = info.width * info.height
    c_size = y_size // 4
    values = np.frombuffer(payload, dtype=np.uint8)
    return YUVFrame(
        y=values[:y_size].reshape(info.height, info.width).copy(),
        cb=values[y_size : y_size + c_size]
        .reshape(info.height // 2, info.width // 2)
        .copy(),
        cr=values[y_size + c_size :].reshape(info.height // 2, info.width // 2).copy(),
    )


def iter_y4m(path: Path, limit: int | None = None) -> Iterator[YUVFrame]:
    with path.open("rb") as stream:
        info = parse_y4m_header(stream.readline())
        count = 0
        while limit is None or count < limit:
            frame = _read_frame(stream, info)
            if frame is None:
                return
            count += 1
            yield frame


def count_frames(path: Path) -> tuple[Y4MInfo, int]:
    with path.open("rb") as stream:
        info = parse_y4m_header(stream.readline())
        count = 0
        while _read_frame(stream, info) is not None:
            count += 1
        return info, count


def write_y4m(path: Path, frames: list[YUVFrame], fps: Fraction = Fraction(30, 1)) -> None:
    if not frames:
        raise ValueError("at least one frame is required")
    height, width = frames[0].y.shape
    header = f"YUV4MPEG2 W{width} H{height} F{fps.numerator}:{fps.denominator} Ip A0:0 C420jpeg\n"
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        for frame in frames:
            if frame.y.shape != (height, width):
                raise ValueError("all frames must have identical dimensions")
            if frame.cb.shape != (height // 2, width // 2) or frame.cr.shape != frame.cb.shape:
                raise ValueError("invalid 4:2:0 chroma shape")
            stream.write(b"FRAME\n")
            stream.write(frame.y.astype(np.uint8, copy=False).tobytes())
            stream.write(frame.cb.astype(np.uint8, copy=False).tobytes())
            stream.write(frame.cr.astype(np.uint8, copy=False).tobytes())


def _yuv_to_rgb(frame: YUVFrame, cv2_module, scale: float) -> np.ndarray:
    """Full-range BT.601 YCbCr -> RGB with bilinear chroma upsampling."""
    height, width = frame.y.shape
    cb = cv2_module.resize(frame.cb, (width, height), interpolation=cv2_module.INTER_LINEAR)
    cr = cv2_module.resize(frame.cr, (width, height), interpolation=cv2_module.INTER_LINEAR)
    y = frame.y.astype(np.float32)
    cbf = cb.astype(np.float32)
    crf = cr.astype(np.float32)
    r = y + 1.402 * (crf - 128.0)
    g = y - 0.344136 * (cbf - 128.0) - 0.714136 * (crf - 128.0)
    b = y + 1.772 * (cbf - 128.0)
    rgb = np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)
    if scale != 1.0:
        rgb = cv2_module.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2_module.INTER_AREA)
    return rgb


def read_rgb_frames(path: Path, limit: int | None = None, scale: float = 1.0) -> list[np.ndarray]:
    """Decode Y4M frames as RGB arrays; nothing is written to disk.

    Frames are decoded with the project's own validated reader (`iter_y4m`) so the
    pixels match the codec input exactly, then converted with full-range BT.601, the
    range this corpus uses. OpenCV is used only for resizing because its built-in
    YUV-to-RGB conversion assumes limited (studio) range and crushes full-range
    files: a gray level of 37 comes back as 24.
    """
    if scale <= 0:
        raise ValueError("scale must be positive")
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("read_rgb_frames requires OpenCV: pip install opencv-python") from exc
    frames = []
    for frame in iter_y4m(path):
        if limit is not None and len(frames) >= limit:
            break
        frames.append(_yuv_to_rgb(frame, cv2, scale))
    return frames


def show_y4m_preview(
    path: Path,
    *,
    max_frames: int = 30,
    fps: float = 30.0,
    scale: float = 0.5,
    title: str | None = None,
) -> None:
    """Play the first frames of a Y4M file inline in Jupyter via mediapy.

    Frames are decoded in memory and embedded as an HTML5 video; no intermediate
    files are created. If no system ffmpeg is on PATH, the binary bundled with
    imageio-ffmpeg is used instead.
    """
    try:
        import imageio_ffmpeg
        import mediapy as media
    except ImportError as exc:
        raise ImportError(
            "show_y4m_preview requires mediapy and imageio-ffmpeg: "
            "pip install mediapy imageio-ffmpeg"
        ) from exc
    if shutil.which("ffmpeg") is None:
        media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    frames = read_rgb_frames(path, limit=max_frames, scale=scale)
    if len(frames) < 2:
        raise ValueError(f"expected at least 2 frames in {path}, got {len(frames)}")
    media.show_video(frames, fps=fps, title=title or Path(path).stem)
