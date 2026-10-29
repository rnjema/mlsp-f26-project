"""Integer-pixel block motion prediction used by the inter-frame baseline."""

from __future__ import annotations

import numpy as np


def motion_predict(current: np.ndarray, reference: np.ndarray, block_size: int = 8, search_radius: int = 16) -> tuple[np.ndarray, np.ndarray]:
    if current.shape != reference.shape or current.ndim != 2:
        raise ValueError("current and reference must have the same 2-D shape")
    height, width = current.shape
    if height % block_size or width % block_size:
        raise ValueError("frame shape must be divisible by the motion block size")
    prediction = np.empty_like(reference)
    vectors = np.empty((height // block_size, width // block_size, 2), dtype=np.int16)
    for by, y in enumerate(range(0, height, block_size)):
        for bx, x in enumerate(range(0, width, block_size)):
            target = current[y : y + block_size, x : x + block_size].astype(np.int16)
            best_cost = None
            best = (0, 0)
            for dy in range(-search_radius, search_radius + 1):
                ry = y + dy
                if ry < 0 or ry + block_size > height:
                    continue
                for dx in range(-search_radius, search_radius + 1):
                    rx = x + dx
                    if rx < 0 or rx + block_size > width:
                        continue
                    candidate = reference[ry : ry + block_size, rx : rx + block_size].astype(np.int16)
                    cost = int(np.abs(target - candidate).sum())
                    tie = (abs(dy) + abs(dx), dy, dx)
                    if best_cost is None or cost < best_cost[0] or (cost == best_cost[0] and tie < best_cost[1]):
                        best_cost = (cost, tie)
                        best = (dy, dx)
            dy, dx = best
            prediction[y : y + block_size, x : x + block_size] = reference[y + dy : y + dy + block_size, x + dx : x + dx + block_size]
            vectors[by, bx] = best
    return prediction, vectors


def reconstruct_from_motion(reference: np.ndarray, vectors: np.ndarray, block_size: int = 8) -> np.ndarray:
    height, width = reference.shape
    expected = (height // block_size, width // block_size, 2)
    if vectors.shape != expected:
        raise ValueError(f"expected motion-vector shape {expected}")
    prediction = np.empty_like(reference)
    for by, y in enumerate(range(0, height, block_size)):
        for bx, x in enumerate(range(0, width, block_size)):
            dy, dx = (int(value) for value in vectors[by, bx])
            ry, rx = y + dy, x + dx
            if ry < 0 or rx < 0 or ry + block_size > height or rx + block_size > width:
                raise ValueError("motion vector references outside the frame")
            prediction[y : y + block_size, x : x + block_size] = reference[ry : ry + block_size, rx : rx + block_size]
    return prediction
