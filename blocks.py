from __future__ import annotations

import numpy as np

SHIFT = 128


def blocks_per_frame(height: int, width: int, block: int = 8) -> int:
    return (height // block) * (width // block)


def frames_to_blocks(frames: np.ndarray, block: int = 8) -> np.ndarray:
    t, h, w = frames.shape
    if h % block or w % block:
        raise ValueError(f"{h}x{w} is not divisible by block size {block}")
    x = frames.astype(np.float32) - SHIFT
    x = x.reshape(t, h // block, block, w // block, block).transpose(0, 1, 3, 2, 4)
    return np.ascontiguousarray(x.reshape(-1, block * block))


def blocks_to_frames(vectors: np.ndarray, shape, block: int = 8) -> np.ndarray:
    t, h, w = shape
    x = np.asarray(vectors, np.float32).reshape(t, h // block, w // block, block, block)
    x = x.transpose(0, 1, 3, 2, 4).reshape(t, h, w) + SHIFT
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def chroma_to_blocks(cb: np.ndarray, cr: np.ndarray, block: int = 4) -> np.ndarray:
    return np.concatenate([frames_to_blocks(cb, block), frames_to_blocks(cr, block)], axis=1)


def blocks_to_chroma(vectors: np.ndarray, shape, block: int = 4):
    d = block * block
    return blocks_to_frames(vectors[:, :d], shape, block), blocks_to_frames(vectors[:, d:], shape, block)
