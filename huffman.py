"""Canonical Huffman coding of codeword indices (one table per RVQ stage).

Tables are fitted on training indices with +1 (Laplace) smoothing so every
codeword gets a code. Code lengths are capped at MAX_LEN bits, which keeps the
decoder's lookup table at most 2**MAX_LEN entries. A canonical code is fully
described by its code lengths, so a stored table is K bytes.
"""
from __future__ import annotations

import heapq

import numpy as np

MAX_LEN = 16


def code_lengths(counts, max_len: int = MAX_LEN) -> np.ndarray:
    """Huffman code lengths for the given symbol counts, limited to max_len bits."""
    counts = np.asarray(counts, np.float64)
    k = len(counts)
    if k > 2 ** max_len:
        raise ValueError("alphabet too large for max_len")
    if k == 1:
        return np.ones(1, np.int64)
    lengths = np.zeros(k, np.int64)
    heap = [(c, s, [s]) for s, c in enumerate(counts)]
    heapq.heapify(heap)
    tiebreak = k
    while len(heap) > 1:
        c1, _, s1 = heapq.heappop(heap)
        c2, _, s2 = heapq.heappop(heap)
        merged = s1 + s2
        lengths[merged] += 1  # every symbol under the new node gets one bit deeper
        heapq.heappush(heap, (c1 + c2, tiebreak, merged))
        tiebreak += 1
    return _limit_lengths(lengths, max_len)


def _limit_lengths(lengths: np.ndarray, max_len: int) -> np.ndarray:
    """Clamp to max_len, then lengthen the longest codes below the cap until Kraft <= 1."""
    lengths = np.minimum(lengths, max_len)
    kraft = int(np.sum(2 ** (max_len - lengths)))
    while kraft > 2 ** max_len:
        below = np.flatnonzero(lengths < max_len)
        i = below[np.argmax(lengths[below])]
        kraft -= 2 ** (max_len - lengths[i] - 1)
        lengths[i] += 1
    return lengths


def canonical_codes(lengths: np.ndarray) -> np.ndarray:
    """Assign canonical codes: sort by (length, symbol), count up, shift on length change."""
    order = np.lexsort((np.arange(len(lengths)), lengths))
    codes = np.zeros(len(lengths), np.int64)
    code, prev = -1, int(lengths[order[0]])
    for s in order:
        n = int(lengths[s])
        code = (code + 1) << (n - prev)
        codes[s], prev = code, n
    return codes


class HuffmanTable:
    def __init__(self, lengths):
        self.lengths = np.asarray(lengths, np.int64)
        self.codes = canonical_codes(self.lengths)
        self.max_len = int(self.lengths.max())
        # Decoder lookup: the next max_len bits -> (symbol, code length).
        size = 1 << self.max_len
        self.lut_sym = np.full(size, -1, np.int32)
        self.lut_len = np.full(size, self.max_len, np.int64)  # unused slots still advance
        for s, (n, c) in enumerate(zip(self.lengths, self.codes)):
            lo = int(c) << (self.max_len - int(n))
            hi = (int(c) + 1) << (self.max_len - int(n))
            self.lut_sym[lo:hi] = s
            self.lut_len[lo:hi] = n

    @property
    def k(self) -> int:
        return len(self.lengths)

    @classmethod
    def fit(cls, symbols: np.ndarray, k: int, smoothing: float = 1.0) -> "HuffmanTable":
        counts = np.bincount(np.asarray(symbols).ravel(), minlength=k) + smoothing
        return cls(code_lengths(counts))

    def mean_length(self, symbols: np.ndarray) -> float:
        return float(self.lengths[symbols].mean())

    # --- bits ---------------------------------------------------------------
    def encode(self, symbols: np.ndarray) -> bytes:
        """Concatenate the codes of `symbols`, MSB first, zero-padded to a whole byte."""
        symbols = np.asarray(symbols)
        lens = self.lengths[symbols]
        codes = self.codes[symbols]
        ends = np.cumsum(lens)
        starts = ends - lens
        n_bits = int(ends[-1]) if len(ends) else 0
        bits = np.zeros(n_bits, np.uint8)
        for j in range(self.max_len):  # write bit j of every code that is long enough
            m = lens > j
            bits[starts[m] + j] = (codes[m] >> (lens[m] - 1 - j)) & 1
        return np.packbits(bits).tobytes()

    def decode(self, data: bytes, n_symbols: int) -> np.ndarray:
        """Decode exactly n_symbols symbols from data."""
        bits = np.unpackbits(np.frombuffer(data, np.uint8))
        n = len(bits)
        bits = np.concatenate([bits, np.zeros(self.max_len, np.uint8)])
        window = np.zeros(n, np.int64)  # value of the max_len bits starting at each position
        for j in range(self.max_len):
            window = (window << 1) | bits[j:j + n]
        step = self.lut_len[window].tolist()
        pos = np.empty(n_symbols, np.int64)
        p = 0
        for i in range(n_symbols):  # the only sequential part: hop from code to code
            if p >= n:
                raise ValueError("bitstream ended before all symbols were decoded")
            pos[i] = p
            p += step[p]
        out = self.lut_sym[window[pos]]
        if (out < 0).any():
            raise ValueError("invalid Huffman code in bitstream")
        return out

    # --- persistence ----------------------------------------------------------
    def table_bytes(self) -> int:
        return self.k  # one code length per symbol


def save_tables(path, tables: list[HuffmanTable]) -> None:
    np.savez(path, *[t.lengths for t in tables])


def load_tables(path) -> list[HuffmanTable]:
    with np.load(path) as f:
        return [HuffmanTable(f[f"arr_{i}"]) for i in range(len(f.files))]
