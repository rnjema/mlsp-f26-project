from __future__ import annotations

import io
import time

import numpy as np
from PIL import Image


def _up(c: np.ndarray) -> np.ndarray:
    return np.repeat(np.repeat(c, 2, 0), 2, 1)


def _down(c: np.ndarray) -> np.ndarray:
    h, w = c.shape
    return np.rint(c.reshape(h // 2, 2, w // 2, 2).astype(np.float64).mean((1, 3))).astype(np.uint8)


def mjpeg(video, quality: int):
    ys, cbs, crs = np.empty_like(video.y), np.empty_like(video.cb), np.empty_like(video.cr)
    n_bytes, t_enc, t_dec = 0, 0.0, 0.0
    for t in range(video.n_frames):
        im = Image.merge("YCbCr", [Image.fromarray(a) for a in (video.y[t], _up(video.cb[t]), _up(video.cr[t]))])
        buf = io.BytesIO()
        t0 = time.perf_counter()
        im.save(buf, "JPEG", quality=quality, subsampling=2, optimize=True)
        t1 = time.perf_counter()
        n_bytes += buf.tell()
        buf.seek(0)
        r = Image.open(buf)
        r.draft("YCbCr", r.size)
        arr = np.asarray(r)
        t2 = time.perf_counter()
        t_enc, t_dec = t_enc + t1 - t0, t_dec + t2 - t1
        ys[t], cbs[t], crs[t] = arr[..., 0], _down(arr[..., 1]), _down(arr[..., 2])
    return ys, cbs, crs, n_bytes, t_enc, t_dec
