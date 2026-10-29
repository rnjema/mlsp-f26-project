"""Reproducible independent and two-state burst packet-erasure channels."""

from __future__ import annotations

import numpy as np


def iid_loss_mask(packet_count: int, loss_rate: float, seed: int) -> np.ndarray:
    if packet_count < 0 or not 0 <= loss_rate <= 1:
        raise ValueError("invalid packet count or loss rate")
    return np.random.default_rng(seed).random(packet_count) < loss_rate


def gilbert_loss_mask(packet_count: int, loss_rate: float, mean_burst_packets: float, seed: int) -> np.ndarray:
    if packet_count < 0 or not 0 <= loss_rate < 1 or mean_burst_packets < 1:
        raise ValueError("invalid Gilbert channel parameters")
    if loss_rate == 0:
        return np.zeros(packet_count, dtype=bool)
    p_bad_to_good = 1.0 / mean_burst_packets
    p_good_to_bad = loss_rate / (mean_burst_packets * (1.0 - loss_rate))
    if p_good_to_bad > 1:
        raise ValueError("loss rate and mean burst imply an invalid transition probability")
    rng = np.random.default_rng(seed)
    bad = bool(rng.random() < loss_rate)
    mask = np.empty(packet_count, dtype=bool)
    for index in range(packet_count):
        mask[index] = bad
        if bad:
            bad = not (rng.random() < p_bad_to_good)
        else:
            bad = rng.random() < p_good_to_bad
    return mask


def apply_loss(items: list[object], mask: np.ndarray) -> list[object | None]:
    if len(items) != len(mask):
        raise ValueError("item and mask lengths differ")
    return [None if lost else item for item, lost in zip(items, mask, strict=True)]
