"""Container format for Huffman-coded RVQ indices.

Layout (little-endian):
    header : magic b"RVQV" | version u8 | block u8 | width u16 | height u16
             | n_frames u16 | n_stages u8 | K u16 per stage | table CRC32 u32
    body   : for each frame, for each stage:  n_bytes u16 | Huffman payload

Every (frame, stage) segment is byte-aligned and self-delimiting, so a
packetizer can map segments to packets directly. The table CRC catches
decoding with Huffman tables that differ from the encoder's.
"""
from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

from huffman import HuffmanTable

MAGIC, VERSION = b"RVQV", 1
_HEAD = struct.Struct("<4sBBHHHB")
_LEN = struct.Struct("<H")


def tables_crc(tables: list[HuffmanTable]) -> int:
    return zlib.crc32(b"".join(t.lengths.astype(np.uint8).tobytes() for t in tables))


def encode_segments(indices: np.ndarray, tables, blocks_per_frame: int) -> list[list[bytes]]:
    """indices (L, T * bpf) -> segments[frame][stage] of Huffman-coded bytes."""
    n_stages, n = indices.shape
    n_frames = n // blocks_per_frame
    per_frame = indices.reshape(n_stages, n_frames, blocks_per_frame)
    return [[tables[s].encode(per_frame[s, t]) for s in range(n_stages)]
            for t in range(n_frames)]


def decode_segments(segments, tables, blocks_per_frame: int) -> np.ndarray:
    n_frames, n_stages = len(segments), len(segments[0])
    out = np.empty((n_stages, n_frames, blocks_per_frame), np.int32)
    for t, frame in enumerate(segments):
        for s, data in enumerate(frame):
            out[s, t] = tables[s].decode(data, blocks_per_frame)
    return out.reshape(n_stages, -1)


def pack(indices: np.ndarray, tables, height: int, width: int, block: int = 8) -> bytes:
    bpf = (height // block) * (width // block)
    n_stages = indices.shape[0]
    n_frames = indices.shape[1] // bpf
    parts = [_HEAD.pack(MAGIC, VERSION, block, width, height, n_frames, n_stages),
             struct.pack(f"<{n_stages}H", *[t.k for t in tables[:n_stages]]),
             struct.pack("<I", tables_crc(tables[:n_stages]))]
    for frame in encode_segments(indices, tables, bpf):
        for data in frame:
            if len(data) > 0xFFFF:
                raise ValueError("segment too large for u16 length field")
            parts += [_LEN.pack(len(data)), data]
    return b"".join(parts)


def unpack(buf: bytes, tables) -> tuple[np.ndarray, dict]:
    magic, version, block, width, height, n_frames, n_stages = _HEAD.unpack_from(buf, 0)
    if magic != MAGIC or version != VERSION:
        raise ValueError("not an RVQV v1 stream")
    pos = _HEAD.size
    ks = struct.unpack_from(f"<{n_stages}H", buf, pos)
    pos += 2 * n_stages
    (crc,) = struct.unpack_from("<I", buf, pos)
    pos += 4
    if list(ks) != [t.k for t in tables[:n_stages]] or crc != tables_crc(tables[:n_stages]):
        raise ValueError("Huffman tables do not match the stream")
    segments = []
    for _ in range(n_frames):
        frame = []
        for _ in range(n_stages):
            (n,) = _LEN.unpack_from(buf, pos)
            pos += _LEN.size
            frame.append(buf[pos:pos + n])
            pos += n
        segments.append(frame)
    bpf = (height // block) * (width // block)
    info = dict(block=block, width=width, height=height, n_frames=n_frames, n_stages=n_stages)
    return decode_segments(segments, tables, bpf), info


def write_stream(path, indices, tables, height: int, width: int, block: int = 8) -> int:
    """Write the stream and return its size in bytes (as stored on disk)."""
    path = Path(path)
    path.write_bytes(pack(indices, tables, height, width, block))
    return path.stat().st_size


def read_stream(path, tables) -> tuple[np.ndarray, dict]:
    return unpack(Path(path).read_bytes(), tables)
