from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

PARITY_HEADER = struct.Struct("<BBH")


@dataclass
class Parity:
    members: list[int]
    payload: bytes

    @property
    def size(self) -> int:
        return PARITY_HEADER.size + len(self.payload)


def _framed(data: bytes, width: int) -> np.ndarray:
    buf = np.zeros(width, np.uint8)
    framed = struct.pack("<H", len(data)) + data
    buf[:len(framed)] = np.frombuffer(framed, np.uint8)
    return buf


def xor_parity(datas: list[bytes]) -> bytes:
    width = 2 + max(len(d) for d in datas)
    acc = np.zeros(width, np.uint8)
    for d in datas:
        acc ^= _framed(d, width)
    return acc.tobytes()


def recover_one(parity: bytes, others: list[bytes]) -> bytes:
    acc = np.frombuffer(parity, np.uint8).copy()
    for d in others:
        acc ^= _framed(d, len(acc))
    n = struct.unpack("<H", acc[:2].tobytes())[0]
    return acc[2:2 + n].tobytes()


def build_transmission(packets, scheme: dict | None):
    scheme = scheme or {}
    tx, open_blocks = [], {}
    for i, p in enumerate(packets):
        tx.append(("data", i))
        g = scheme.get(p.layer)
        if not g:
            continue
        blk = open_blocks.setdefault(p.layer, [])
        blk.append(i)
        if len(blk) == g:
            tx.append(("parity", Parity(list(blk), xor_parity([packets[j].to_bytes() for j in blk]))))
            open_blocks[p.layer] = []
    for blk in open_blocks.values():
        if blk:
            tx.append(("parity", Parity(list(blk), xor_parity([packets[j].to_bytes() for j in blk]))))
    return tx


def tx_bytes(packets, tx) -> int:
    return sum(packets[x].size if kind == "data" else x.size for kind, x in tx)


def channel(n: int, loss: float, model: str, rng: np.random.Generator, burst: float = 4.0) -> np.ndarray:
    if loss <= 0:
        return np.ones(n, bool)
    if model == "bernoulli":
        return rng.random(n) >= loss
    if model == "gilbert":
        p_bg = 1.0 / burst
        p_gb = loss * p_bg / (1.0 - loss)
        u = rng.random(n)
        bad = np.empty(n, bool)
        state = rng.random() < loss
        for i in range(n):
            bad[i] = state
            state = (u[i] >= p_bg) if state else (u[i] < p_gb)
        return ~bad
    raise ValueError(model)


def deliver(packets, tx, delivered_tx: np.ndarray, verify: bool = False) -> np.ndarray:
    ok = np.zeros(len(packets), bool)
    for (kind, x), d in zip(tx, delivered_tx):
        if kind == "data" and d:
            ok[x] = True
    for (kind, x), d in zip(tx, delivered_tx):
        if kind != "parity" or not d:
            continue
        missing = [j for j in x.members if not ok[j]]
        if len(missing) == 1:
            j = missing[0]
            if verify:
                rec = recover_one(x.payload, [packets[m].to_bytes() for m in x.members if m != j])
                assert rec == packets[j].to_bytes(), "parity recovery mismatch"
            ok[j] = True
    return ok
