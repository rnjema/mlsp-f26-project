"""Non-overlapping block <-> vector conversion with the -128 level shift.

Block order is frame-major, then raster order (row of blocks, then column)
within each frame, so block i of frame t is row t * blocks_per_frame + i.
"""
from __future__ import annotations

import numpy as np

SHIFT = 128


def blocks_per_frame(height: int, width: int, block: int = 8) -> int:
    return (height // block) * (width // block)


def frames_to_blocks(frames: np.ndarray, block: int = 8) -> np.ndarray:
    """(T, H, W) uint8 -> (T * H/b * W/b, b*b) float32, shifted by -128."""
    t, h, w = frames.shape
    if h % block or w % block:
        raise ValueError(f"{h}x{w} is not divisible by block size {block}")
    x = frames.astype(np.float32) - SHIFT
    x = x.reshape(t, h // block, block, w // block, block).transpose(0, 1, 3, 2, 4)
    return np.ascontiguousarray(x.reshape(-1, block * block))


def blocks_to_frames(vectors: np.ndarray, shape, block: int = 8) -> np.ndarray:
    """Inverse of frames_to_blocks: add 128, round, clip to [0, 255], return uint8."""
    t, h, w = shape
    x = np.asarray(vectors, np.float32).reshape(t, h // block, w // block, block, block)
    x = x.transpose(0, 1, 3, 2, 4).reshape(t, h, w) + SHIFT
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)
