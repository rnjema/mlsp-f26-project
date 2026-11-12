"""Download and parse the Xiph CIF test sequences (YUV4MPEG2 / .y4m, 4:2:0).

    python data.py            # download missing files and log frame counts
"""
from __future__ import annotations

import logging
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

BASE_URL = "https://media.xiph.org/video/derf/y4m/"
DATA_DIR = Path(__file__).resolve().parent / "data"
WIDTH, HEIGHT = 352, 288

SPLITS = {
    "train": ["akiyo", "news", "mother_daughter"],
    "val": ["hall_monitor"],
    "test": ["foreman", "football"],
}
ALL_SEQUENCES = [name for names in SPLITS.values() for name in names]


def split_of(name: str) -> str:
    for split, names in SPLITS.items():
        if name in names:
            return split
    raise KeyError(name)


@dataclass
class Video:
    name: str
    y: np.ndarray    # (T, 288, 352) uint8
    cb: np.ndarray   # (T, 144, 176) uint8
    cr: np.ndarray   # (T, 144, 176) uint8
    fps: float

    @property
    def n_frames(self) -> int:
        return self.y.shape[0]


def y4m_path(name: str, data_dir: Path = DATA_DIR) -> Path:
    return Path(data_dir) / f"{name}_cif.y4m"


def download(names=None, data_dir: Path = DATA_DIR) -> None:
    """Download each sequence unless the file already exists."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in names or ALL_SEQUENCES:
        path = y4m_path(name, data_dir)
        if path.exists() and path.stat().st_size > 0:
            log.info("skip %s (exists)", path.name)
            continue
        url = BASE_URL + path.name
        log.info("downloading %s", url)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)  # only a complete download gets the final name


def read_y4m(path, expect_size=(WIDTH, HEIGHT)) -> Video:
    """Parse a 4:2:0 y4m file: one header line, then 'FRAME...\\n' + Y + Cb + Cr."""
    path = Path(path)
    raw = path.read_bytes()
    end = raw.index(b"\n")
    tokens = raw[:end].split()
    if tokens[0] != b"YUV4MPEG2":
        raise ValueError(f"{path.name}: not a YUV4MPEG2 file")
    params = {t[:1].decode(): t[1:].decode() for t in tokens[1:]}
    w, h = int(params["W"]), int(params["H"])
    chroma = params.get("C", "420")  # spec default is 4:2:0
    if not chroma.startswith("420"):
        raise ValueError(f"{path.name}: chroma {chroma!r} is not 4:2:0")
    if expect_size is not None and (w, h) != tuple(expect_size):
        raise ValueError(f"{path.name}: size {w}x{h}, expected {expect_size[0]}x{expect_size[1]}")
    num, den = (int(v) for v in params.get("F", "30:1").split(":"))

    ysz, csz = w * h, (w // 2) * (h // 2)
    fsz = ysz + 2 * csz
    offsets = []
    pos = end + 1
    while pos < len(raw):
        if not raw.startswith(b"FRAME", pos):
            raise ValueError(f"{path.name}: missing FRAME marker at byte {pos}")
        pos = raw.index(b"\n", pos) + 1  # FRAME may carry parameters
        if pos + fsz > len(raw):
            raise ValueError(f"{path.name}: truncated frame {len(offsets)}")
        offsets.append(pos)
        pos += fsz

    buf = np.frombuffer(raw, np.uint8)
    frames = np.stack([buf[o:o + fsz] for o in offsets])
    y = frames[:, :ysz].reshape(-1, h, w)
    cb = frames[:, ysz:ysz + csz].reshape(-1, h // 2, w // 2)
    cr = frames[:, ysz + csz:].reshape(-1, h // 2, w // 2)
    return Video(path.name.removesuffix("_cif.y4m"), y.copy(), cb.copy(), cr.copy(), num / den)


def load_sequence(name: str, data_dir: Path = DATA_DIR, max_frames: int | None = None) -> Video:
    path = y4m_path(name, data_dir)
    if not path.exists():
        download([name], data_dir)
    video = read_y4m(path)
    if max_frames is not None:
        video = Video(video.name, video.y[:max_frames], video.cb[:max_frames],
                      video.cr[:max_frames], video.fps)
    log.info("%-16s %-5s %3d frames  %.2f fps", name, split_of(name), video.n_frames, video.fps)
    return video


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    download()
    for seq in ALL_SEQUENCES:
        load_sequence(seq)
