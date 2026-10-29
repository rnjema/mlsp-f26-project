"""Deterministic non-overlapping block extraction and reconstruction."""

from __future__ import annotations

import numpy as np


def extract_blocks(plane: np.ndarray, block_size: int) -> np.ndarray:
    if plane.ndim != 2:
        raise ValueError("plane must be two-dimensional")
    height, width = plane.shape
    if height % block_size or width % block_size:
        raise ValueError(f"shape {plane.shape} is not divisible by block size {block_size}")
    return (
        plane.reshape(height // block_size, block_size, width // block_size, block_size)
        .transpose(0, 2, 1, 3)
        .reshape(-1, block_size * block_size)
        .copy()
    )


def merge_blocks(blocks: np.ndarray, height: int, width: int, block_size: int) -> np.ndarray:
    expected = (height // block_size) * (width // block_size)
    if height % block_size or width % block_size:
        raise ValueError("target dimensions must be divisible by block size")
    if blocks.shape != (expected, block_size * block_size):
        raise ValueError(f"expected {(expected, block_size * block_size)}, got {blocks.shape}")
    return (
        blocks.reshape(height // block_size, width // block_size, block_size, block_size)
        .transpose(0, 2, 1, 3)
        .reshape(height, width)
        .copy()
    )


def level_shift(blocks: np.ndarray, offset: float = 128.0) -> np.ndarray:
    return blocks.astype(np.float32) - np.float32(offset)


def undo_level_shift(blocks: np.ndarray, offset: float = 128.0) -> np.ndarray:
    return np.clip(np.rint(blocks + offset), 0, 255).astype(np.uint8)
