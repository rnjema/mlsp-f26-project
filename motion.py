from __future__ import annotations

import numpy as np


def search_offsets(radius: int) -> np.ndarray:
    r = np.arange(-radius, radius + 1)
    off = np.array([(dy, dx) for dy in r for dx in r], np.int32)
    return off[np.argsort(np.abs(off).sum(1), kind="stable")]


def block_sads(cur: np.ndarray, ref: np.ndarray, block: int = 8, radius: int = 7) -> np.ndarray:
    h, w = cur.shape
    nby, nbx = h // block, w // block
    c = cur.astype(np.int16)
    refp = np.pad(ref.astype(np.int16), radius, mode="edge")
    offsets = search_offsets(radius)
    out = np.empty((len(offsets), nby * nbx), np.int32)
    for i, (dy, dx) in enumerate(offsets):
        shifted = refp[radius + dy:radius + dy + h, radius + dx:radius + dx + w]
        d = np.abs(c - shifted).astype(np.int32)
        out[i] = d.reshape(nby, block, nbx, block).sum((1, 3)).ravel()
    return out


def estimate_motion(cur, ref, block: int = 8, radius: int = 7, lam: float = 4.0) -> np.ndarray:
    offsets = search_offsets(radius)
    sads = block_sads(cur, ref, block, radius)
    first = offsets[np.argmin(sads + lam * np.abs(offsets).sum(1)[:, None], axis=0)]
    med = np.round(np.median(first, axis=0)).astype(np.int32)
    pen = np.minimum(np.abs(offsets).sum(1), np.abs(offsets - med).sum(1))
    return offsets[np.argmin(sads + lam * pen[:, None], axis=0)].astype(np.int32)


def _gather(padded: np.ndarray, pad: int, ys: np.ndarray, xs: np.ndarray, b: int) -> np.ndarray:
    ar = np.arange(b)
    rows = (ys + pad)[:, None, None] + ar[None, :, None]
    cols = (xs + pad)[:, None, None] + ar[None, None, :]
    return padded[rows, cols]


def block_origins(height: int, width: int, block: int):
    nby, nbx = height // block, width // block
    by, bx = np.divmod(np.arange(nby * nbx), nbx)
    return by * block, bx * block


class Predictor:
    def __init__(self, y, cb, cr, radius: int = 7, block: int = 8):
        self.block, self.pad = block, radius + 2
        self.yp = np.pad(y.astype(np.float32), self.pad, mode="edge")
        cpad = self.pad // 2 + 2
        self.cpad = cpad
        self.cbp = np.pad(cb.astype(np.float32), cpad, mode="edge")
        self.crp = np.pad(cr.astype(np.float32), cpad, mode="edge")
        self.oy, self.ox = block_origins(*y.shape, block)

    def luma(self, mv: np.ndarray, blocks=None) -> np.ndarray:
        b = self.block
        oy, ox = (self.oy, self.ox) if blocks is None else (self.oy[blocks], self.ox[blocks])
        return _gather(self.yp, self.pad, oy + mv[:, 0], ox + mv[:, 1], b).reshape(len(mv), b * b)

    def chroma(self, mv: np.ndarray, blocks=None) -> np.ndarray:
        cb = self.block // 2
        oy, ox = (self.oy, self.ox) if blocks is None else (self.oy[blocks], self.ox[blocks])
        oy, ox = oy // 2, ox // 2
        fy, fx = np.floor_divide(mv[:, 0], 2), np.floor_divide(mv[:, 1], 2)
        cy, cx = fy + (mv[:, 0] & 1), fx + (mv[:, 1] & 1)
        out = []
        for plane in (self.cbp, self.crp):
            acc = (_gather(plane, self.cpad, oy + fy, ox + fx, cb) + _gather(plane, self.cpad, oy + fy, ox + cx, cb)
                   + _gather(plane, self.cpad, oy + cy, ox + fx, cb) + _gather(plane, self.cpad, oy + cy, ox + cx, cb))
            out.append((acc * 0.25).reshape(len(mv), cb * cb))
        return np.concatenate(out, axis=1)
