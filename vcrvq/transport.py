"""Packet framing, equal-budget allocation, and systematic GF(256) RS erasure coding."""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct

import numpy as np


PACKET_HEADER = struct.Struct(">4sIBBIIHHH")


@dataclass(frozen=True)
class Packet:
    frame: int
    plane: int
    stage: int
    block_start: int
    block_count: int
    fec_group: int
    shard_index: int
    source_shards: int
    payload: bytes

    def serialize(self) -> bytes:
        return PACKET_HEADER.pack(
            b"VRVQ", self.frame, self.plane, self.stage, self.block_start, self.block_count,
            self.fec_group, self.shard_index, self.source_shards,
        ) + self.payload


def packetize_payload(payload: bytes, frame: int, stage: int, payload_bytes: int = 1200, plane: int = 0) -> list[Packet]:
    if payload_bytes <= 0:
        raise ValueError("payload_bytes must be positive")
    count = max(1, math.ceil(len(payload) / payload_bytes))
    packets = []
    for index in range(count):
        part = payload[index * payload_bytes : (index + 1) * payload_bytes]
        packets.append(Packet(frame, plane, stage, index * payload_bytes, len(part), stage, index, count, part))
    return packets


def allocate_parity(source_counts: list[int], parity_total: int, weights: list[float]) -> list[int]:
    if len(source_counts) != len(weights) or parity_total < 0 or any(c < 0 for c in source_counts) or any(w < 0 for w in weights):
        raise ValueError("invalid parity allocation inputs")
    scores = np.asarray(source_counts, dtype=float) * np.asarray(weights, dtype=float)
    if scores.sum() == 0:
        if parity_total:
            raise ValueError("cannot allocate parity to zero-weight empty stages")
        return [0] * len(scores)
    exact = scores / scores.sum() * parity_total
    allocation = np.floor(exact).astype(int)
    remainder = parity_total - int(allocation.sum())
    order = sorted(range(len(scores)), key=lambda i: (-(exact[i] - allocation[i]), i))
    for index in order[:remainder]:
        allocation[index] += 1
    return allocation.tolist()


_GF_EXP = np.zeros(512, dtype=np.uint16)
_GF_LOG = np.zeros(256, dtype=np.int16)
_value = 1
for _index in range(255):
    _GF_EXP[_index] = _value
    _GF_LOG[_value] = _index
    _value <<= 1
    if _value & 0x100:
        _value ^= 0x11D
for _index in range(255, 512):
    _GF_EXP[_index] = _GF_EXP[_index - 255]


def _gf_mul(a: int, b: int) -> int:
    if not a or not b:
        return 0
    return int(_GF_EXP[int(_GF_LOG[a]) + int(_GF_LOG[b])])


def _gf_inv(a: int) -> int:
    if not a:
        raise ZeroDivisionError("zero has no multiplicative inverse")
    return int(_GF_EXP[255 - int(_GF_LOG[a])])


def _mat_mul(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    output = np.zeros((left.shape[0], right.shape[1]), dtype=np.uint8)
    for i in range(left.shape[0]):
        for j in range(right.shape[1]):
            value = 0
            for k in range(left.shape[1]):
                value ^= _gf_mul(int(left[i, k]), int(right[k, j]))
            output[i, j] = value
    return output


def _mat_inv(matrix: np.ndarray) -> np.ndarray:
    n = matrix.shape[0]
    if matrix.shape != (n, n):
        raise ValueError("matrix must be square")
    augmented = np.concatenate([matrix.astype(np.uint8).copy(), np.eye(n, dtype=np.uint8)], axis=1)
    for column in range(n):
        pivot = next((row for row in range(column, n) if augmented[row, column]), None)
        if pivot is None:
            raise ValueError("singular GF(256) matrix")
        if pivot != column:
            augmented[[column, pivot]] = augmented[[pivot, column]]
        factor = _gf_inv(int(augmented[column, column]))
        augmented[column] = np.fromiter((_gf_mul(int(v), factor) for v in augmented[column]), dtype=np.uint8)
        for row in range(n):
            if row == column or not augmented[row, column]:
                continue
            factor = int(augmented[row, column])
            augmented[row] ^= np.fromiter((_gf_mul(int(v), factor) for v in augmented[column]), dtype=np.uint8)
    return augmented[:, n:]


def rs_generator(source_shards: int, total_shards: int) -> np.ndarray:
    if not 1 <= source_shards <= total_shards <= 255:
        raise ValueError("RS shard counts must satisfy 1 <= k <= n <= 255")
    vandermonde = np.empty((total_shards, source_shards), dtype=np.uint8)
    for row in range(total_shards):
        x = row + 1
        value = 1
        for column in range(source_shards):
            vandermonde[row, column] = value
            value = _gf_mul(value, x)
    return _mat_mul(vandermonde, _mat_inv(vandermonde[:source_shards]))


def rs_encode(source: list[bytes], parity_shards: int) -> tuple[list[bytes], list[int]]:
    if not source:
        raise ValueError("source shards are required")
    k = len(source)
    n = k + parity_shards
    generator = rs_generator(k, n)
    lengths = [len(shard) for shard in source]
    width = max(lengths)
    data = np.zeros((k, width), dtype=np.uint8)
    for row, shard in enumerate(source):
        data[row, : len(shard)] = np.frombuffer(shard, dtype=np.uint8)
    encoded = _mat_mul(generator, data)
    return [bytes(row) for row in encoded], lengths


def rs_recover(shards: list[bytes | None], source_shards: int, source_lengths: list[int]) -> list[bytes]:
    if len(source_lengths) != source_shards or len(shards) > 255:
        raise ValueError("invalid RS recovery metadata")
    available = [index for index, shard in enumerate(shards) if shard is not None]
    if len(available) < source_shards:
        raise ValueError("too many erasures to recover source shards")
    chosen = available[:source_shards]
    width = len(shards[chosen[0]] or b"")
    if any(len(shards[index] or b"") != width for index in chosen):
        raise ValueError("inconsistent shard sizes")
    generator = rs_generator(source_shards, len(shards))
    inverse = _mat_inv(generator[chosen])
    data = np.stack([np.frombuffer(shards[index], dtype=np.uint8) for index in chosen])
    recovered = _mat_mul(inverse, data)
    return [bytes(recovered[index, : source_lengths[index]]) for index in range(source_shards)]
