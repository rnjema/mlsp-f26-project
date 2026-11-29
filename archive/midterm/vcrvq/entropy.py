"""Canonical Huffman coding with deterministic, serializable code lengths."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import struct

import numpy as np


@dataclass(frozen=True)
class HuffmanTable:
    lengths: tuple[int, ...]

    @classmethod
    def from_counts(cls, counts: np.ndarray, ensure_all_symbols: bool = True) -> "HuffmanTable":
        frequencies = np.asarray(counts, dtype=np.int64)
        if frequencies.ndim != 1 or not len(frequencies) or np.any(frequencies < 0):
            raise ValueError("counts must be a non-negative one-dimensional array")
        if ensure_all_symbols:
            frequencies = np.maximum(frequencies, 1)
        active = [(int(weight), symbol, (symbol,)) for symbol, weight in enumerate(frequencies) if weight > 0]
        if not active:
            raise ValueError("at least one symbol must have non-zero frequency")
        if len(active) == 1:
            lengths = [0] * len(frequencies)
            lengths[active[0][1]] = 1
            return cls(tuple(lengths))
        heapq.heapify(active)
        lengths = [0] * len(frequencies)
        sequence = len(frequencies)
        while len(active) > 1:
            weight_a, _, symbols_a = heapq.heappop(active)
            weight_b, _, symbols_b = heapq.heappop(active)
            for symbol in symbols_a + symbols_b:
                lengths[symbol] += 1
            heapq.heappush(active, (weight_a + weight_b, sequence, symbols_a + symbols_b))
            sequence += 1
        return cls(tuple(lengths))

    @classmethod
    def from_symbols(cls, symbols: np.ndarray, alphabet_size: int) -> "HuffmanTable":
        values = np.asarray(symbols, dtype=np.int64)
        if np.any(values < 0) or np.any(values >= alphabet_size):
            raise ValueError("training symbol outside alphabet")
        return cls.from_counts(np.bincount(values, minlength=alphabet_size))

    def canonical_codes(self) -> dict[int, tuple[int, int]]:
        ordered = sorted((length, symbol) for symbol, length in enumerate(self.lengths) if length)
        code = 0
        previous = 0
        result: dict[int, tuple[int, int]] = {}
        for length, symbol in ordered:
            code <<= length - previous
            result[symbol] = (code, length)
            code += 1
            previous = length
        return result

    def serialize(self) -> bytes:
        if len(self.lengths) > 65535 or max(self.lengths, default=0) > 255:
            raise ValueError("Huffman table exceeds compact representation")
        return struct.pack(">H", len(self.lengths)) + bytes(self.lengths)

    @classmethod
    def deserialize(cls, payload: bytes) -> "HuffmanTable":
        if len(payload) < 2:
            raise ValueError("truncated Huffman table")
        size = struct.unpack(">H", payload[:2])[0]
        if len(payload) != size + 2:
            raise ValueError("Huffman table length mismatch")
        table = cls(tuple(payload[2:]))
        _ = table.canonical_codes()
        return table

    def encode(self, symbols: np.ndarray) -> bytes:
        codes = self.canonical_codes()
        accumulator = 0
        bit_count = 0
        output = bytearray()
        for raw_symbol in np.asarray(symbols).reshape(-1):
            symbol = int(raw_symbol)
            if symbol not in codes:
                raise ValueError(f"symbol {symbol} has no code")
            code, length = codes[symbol]
            accumulator = (accumulator << length) | code
            bit_count += length
            while bit_count >= 8:
                bit_count -= 8
                output.append((accumulator >> bit_count) & 0xFF)
                accumulator &= (1 << bit_count) - 1
        total_bits = sum(codes[int(symbol)][1] for symbol in np.asarray(symbols).reshape(-1))
        if bit_count:
            output.append((accumulator << (8 - bit_count)) & 0xFF)
        return struct.pack(">Q", total_bits) + bytes(output)

    def decode(self, payload: bytes, symbol_count: int) -> np.ndarray:
        if len(payload) < 8:
            raise ValueError("truncated Huffman payload")
        total_bits = struct.unpack(">Q", payload[:8])[0]
        data = payload[8:]
        if total_bits > len(data) * 8 or total_bits <= (len(data) - 1) * 8:
            raise ValueError("invalid Huffman bit length")
        reverse = {(length, code): symbol for symbol, (code, length) in self.canonical_codes().items()}
        maximum = max(self.lengths)
        result = np.empty(symbol_count, dtype=np.int32)
        current = 0
        length = 0
        position = 0
        for bit_index in range(total_bits):
            byte = data[bit_index // 8]
            current = (current << 1) | ((byte >> (7 - bit_index % 8)) & 1)
            length += 1
            symbol = reverse.get((length, current))
            if symbol is not None:
                if position >= symbol_count:
                    raise ValueError("payload contains more symbols than declared")
                result[position] = symbol
                position += 1
                current = 0
                length = 0
            elif length >= maximum:
                raise ValueError("invalid Huffman prefix")
        if position != symbol_count or length:
            raise ValueError("truncated Huffman symbol stream")
        return result
