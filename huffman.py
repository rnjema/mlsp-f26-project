from __future__ import annotations

import heapq

import numpy as np

MAX_LEN = 16


def code_lengths(counts, max_len: int = MAX_LEN) -> np.ndarray:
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
        lengths[merged] += 1
        heapq.heappush(heap, (c1 + c2, tiebreak, merged))
        tiebreak += 1
    return _limit_lengths(lengths, max_len)


def _limit_lengths(lengths: np.ndarray, max_len: int) -> np.ndarray:
    lengths = np.minimum(lengths, max_len)
    kraft = int(np.sum(2 ** (max_len - lengths)))
    while kraft > 2 ** max_len:
        below = np.flatnonzero(lengths < max_len)
        i = below[np.argmax(lengths[below])]
        kraft -= 2 ** (max_len - lengths[i] - 1)
        lengths[i] += 1
    return lengths


def canonical_codes(lengths: np.ndarray) -> np.ndarray:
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
        size = 1 << self.max_len
        self.lut_sym = np.full(size, -1, np.int32)
        self.lut_len = np.full(size, self.max_len, np.int64)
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

    def encode(self, symbols: np.ndarray) -> bytes:
        symbols = np.asarray(symbols)
        return pack_codes(self.codes[symbols], self.lengths[symbols])

    def decode(self, data: bytes, n_symbols: int) -> np.ndarray:
        bits = np.unpackbits(np.frombuffer(data, np.uint8))
        n = len(bits)
        bits = np.concatenate([bits, np.zeros(self.max_len, np.uint8)])
        window = np.zeros(n, np.int64)
        for j in range(self.max_len):
            window = (window << 1) | bits[j:j + n]
        step = self.lut_len[window].tolist()
        pos = np.empty(n_symbols, np.int64)
        p = 0
        for i in range(n_symbols):
            if p >= n:
                raise ValueError("bitstream ended before all symbols were decoded")
            pos[i] = p
            p += step[p]
        out = self.lut_sym[window[pos]]
        if (out < 0).any():
            raise ValueError("invalid Huffman code in bitstream")
        return out

    def table_bytes(self) -> int:
        return self.k


def pack_codes(codes, lengths) -> bytes:
    codes, lens = np.asarray(codes, np.int64), np.asarray(lengths, np.int64)
    ends = np.cumsum(lens)
    starts = ends - lens
    bits = np.zeros(int(ends[-1]) if len(ends) else 0, np.uint8)
    for j in range(int(lens.max()) if len(lens) else 0):
        m = lens > j
        bits[starts[m] + j] = (codes[m] >> (lens[m] - 1 - j)) & 1
    return np.packbits(bits).tobytes()


class BitReader:
    def __init__(self, data: bytes):
        bits = np.unpackbits(np.frombuffer(data, np.uint8))
        self.n, self.pos = len(bits), 0
        self.bits = np.concatenate([bits, np.zeros(MAX_LEN + 1, np.uint8)])

    def _window(self, table: HuffmanTable, span: int) -> np.ndarray:
        seg = self.bits[self.pos:self.pos + span + table.max_len]
        window = np.zeros(span, np.int64)
        for j in range(table.max_len):
            window = (window << 1) | seg[j:j + span]
        return window

    def read(self, table: HuffmanTable, count: int) -> np.ndarray:
        if count == 0:
            return np.zeros(0, np.int32)
        span = min(self.n - self.pos, count * table.max_len)
        if span <= 0:
            raise ValueError("bitstream ended before all symbols were decoded")
        window = self._window(table, span)
        step = table.lut_len[window].tolist()
        pos = np.empty(count, np.int64)
        p = 0
        for i in range(count):
            if p >= span:
                raise ValueError("bitstream ended before all symbols were decoded")
            pos[i] = p
            p += step[p]
        out = table.lut_sym[window[pos]]
        if p > self.n - self.pos or (out < 0).any():
            raise ValueError("invalid Huffman code in bitstream")
        self.pos += p
        return out

    def read_while(self, table: HuffmanTable, keep_going) -> list[int]:
        span = self.n - self.pos
        if span <= 0:
            raise ValueError("bitstream ended before all symbols were decoded")
        window = self._window(table, span)
        syms, lens = table.lut_sym.tolist(), table.lut_len.tolist()
        out, p = [], 0
        while True:
            if p >= span:
                raise ValueError("bitstream ended before all symbols were decoded")
            w = int(window[p])
            s = syms[w]
            if s < 0:
                raise ValueError("invalid Huffman code in bitstream")
            out.append(s)
            p += lens[w]
            if not keep_going(s):
                break
        if p > span:
            raise ValueError("bitstream ended inside a code")
        self.pos += p
        return out


def save_tables(path, tables: list[HuffmanTable]) -> None:
    np.savez(path, *[t.lengths for t in tables])


def load_tables(path) -> list[HuffmanTable]:
    with np.load(path) as f:
        return [HuffmanTable(f[f"arr_{i}"]) for i in range(len(f.files))]
