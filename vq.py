"""Single-stage VQ and stage-wise residual VQ (RVQ) for 8x8 luma blocks.

Shared codec interface (inter coding and packetization build on this):
    indices = codec.encode(frames)   # frames (T, H, W) uint8 -> int32 (L, n_blocks)
    frames  = codec.decode(indices)  # any stage prefix indices[:l] is decodable

Single-stage VQ is simply an RVQCodec with L = 1.
"""
from __future__ import annotations

import logging
import time

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from blocks import blocks_per_frame, blocks_to_frames, frames_to_blocks

log = logging.getLogger(__name__)


def nearest_codeword(x: np.ndarray, codebook: np.ndarray, chunk: int = 16384) -> np.ndarray:
    """Index of the nearest codeword (squared L2) for each row of x, in batches.

    ||x - c||^2 = ||x||^2 - 2 x.c + ||c||^2, and ||x||^2 does not change the argmin.
    """
    x = np.asarray(x, np.float32)
    c = np.asarray(codebook, np.float32)
    c_sq = np.einsum("ij,ij->i", c, c)
    out = np.empty(len(x), np.int32)
    for s in range(0, len(x), chunk):
        dist = c_sq - 2.0 * (x[s:s + chunk] @ c.T)
        out[s:s + chunk] = np.argmin(dist, axis=1)
    return out


def train_codebook(x: np.ndarray, k: int, seed: int = 0, refine_iters: int = 3) -> np.ndarray:
    """MiniBatchKMeans, then a few exact Lloyd iterations over all of x."""
    km = MiniBatchKMeans(n_clusters=k, batch_size=max(4096, 4 * k), n_init=3,
                         max_iter=100, random_state=seed)
    km.fit(x)
    c = km.cluster_centers_.astype(np.float32)
    for _ in range(refine_iters):
        idx = nearest_codeword(x, c)
        counts = np.bincount(idx, minlength=k)
        sums = np.zeros((k, x.shape[1]), np.float64)
        np.add.at(sums, idx, x)
        used = counts > 0  # an empty cell keeps its old codeword
        c[used] = (sums[used] / counts[used, None]).astype(np.float32)
    return c


class RVQCodec:
    def __init__(self, codebooks, block: int = 8, height: int = 288, width: int = 352):
        self.codebooks = [np.asarray(c, np.float32) for c in codebooks]
        self.block, self.height, self.width = block, height, width

    @property
    def n_stages(self) -> int:
        return len(self.codebooks)

    @property
    def sizes(self) -> list[int]:
        return [c.shape[0] for c in self.codebooks]

    @property
    def blocks_per_frame(self) -> int:
        return blocks_per_frame(self.height, self.width, self.block)

    def model_bytes(self) -> int:
        """Codebook storage as float32 (counted once per sequence in the rate)."""
        return sum(c.size * 4 for c in self.codebooks)

    def ops_per_block(self) -> dict:
        """Analytic arithmetic per block (a multiply-add counts as 2 operations).

        Encode, per stage: distances via matmul 2*K*D, + K to add ||c||^2,
        + K comparisons for the argmin, + D to update the residual.
        Decode, per stage: D additions.
        """
        d = self.codebooks[0].shape[1]
        enc = sum(2 * k * d + 2 * k + d for k in self.sizes)
        return {"encode": enc, "decode": self.n_stages * d}

    def prefix(self, n_stages: int) -> "RVQCodec":
        return RVQCodec(self.codebooks[:n_stages], self.block, self.height, self.width)

    # --- training -----------------------------------------------------------
    @classmethod
    def train(cls, x: np.ndarray, k: int, n_stages: int, seed: int = 0, **kw) -> "RVQCodec":
        """Stage-wise RVQ: stage l is k-means on the residual left by stages < l."""
        residual = np.array(x, np.float32, copy=True)
        codebooks = []
        for stage in range(n_stages):
            t0 = time.perf_counter()
            c = train_codebook(residual, k, seed=seed + stage)
            residual -= c[nearest_codeword(residual, c)]
            codebooks.append(c)
            log.info("  stage %d/%d K=%d: residual MSE %.2f (%.1fs)", stage + 1, n_stages, k,
                     float(np.mean(residual ** 2)), time.perf_counter() - t0)
        return cls(codebooks, **kw)

    # --- vectors <-> indices ------------------------------------------------
    def quantize(self, x: np.ndarray) -> np.ndarray:
        residual = np.array(x, np.float32, copy=True)
        indices = np.empty((self.n_stages, len(x)), np.int32)
        for stage, c in enumerate(self.codebooks):
            indices[stage] = nearest_codeword(residual, c)
            residual -= c[indices[stage]]
        return indices

    def reconstruct(self, indices: np.ndarray) -> np.ndarray:
        """Sum of codewords for the stages present (indices may be a prefix)."""
        indices = np.atleast_2d(indices)
        out = np.zeros((indices.shape[1], self.codebooks[0].shape[1]), np.float32)
        for stage, idx in enumerate(indices):
            out += self.codebooks[stage][idx]
        return out

    # --- shared interface -----------------------------------------------------
    def encode(self, frames: np.ndarray) -> np.ndarray:
        """(T, H, W) uint8 -> int32 indices of shape (L, T * blocks_per_frame)."""
        return self.quantize(frames_to_blocks(frames, self.block))

    def decode(self, indices: np.ndarray) -> np.ndarray:
        """indices (l <= L, n_blocks) -> (T, H, W) uint8 frames."""
        indices = np.atleast_2d(indices)
        n_frames, rem = divmod(indices.shape[1], self.blocks_per_frame)
        if rem:
            raise ValueError("number of blocks is not a whole number of frames")
        return blocks_to_frames(self.reconstruct(indices), (n_frames, self.height, self.width),
                                self.block)

    # --- persistence ----------------------------------------------------------
    def save(self, path) -> None:
        np.savez(path, *self.codebooks, meta=np.array([self.block, self.height, self.width]))

    @classmethod
    def load(cls, path) -> "RVQCodec":
        with np.load(path) as f:
            block, height, width = (int(v) for v in f["meta"])
            n = len([key for key in f.files if key.startswith("arr_")])
            return cls([f[f"arr_{i}"] for i in range(n)], block, height, width)
