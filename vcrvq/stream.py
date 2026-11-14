"""Measured-byte container for Huffman-coded RVQ stage indices.

Layout (little-endian), compatible with the midterm-checkpoint container:
    header : magic b"RVQV" | version u8 | block u8 | width u16 | height u16
             | n_frames u16 | n_stages u8 | K u16 per stage | table CRC32 u32
    body   : for each frame, for each stage: n_bytes u16 | Huffman payload

Every (frame, stage) segment is byte-aligned and self-delimiting, so a
packetizer can map segments to packets directly. The table CRC catches
decoding with Huffman tables that differ from the encoder's.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

from vcrvq.entropy import HuffmanTable

MAGIC, VERSION = b"RVQV", 1
_HEAD = struct.Struct("<4sBBHHHB")
_K = struct.Struct("<H")
_LEN = struct.Struct("<H")


def _blocks_per_frame(height: int, width: int, block: int) -> int:
    if min(height, width, block) <= 0 or height % block or width % block:
        raise ValueError("dimensions must be positive multiples of the block size")
    return (height // block) * (width // block)


def tables_crc(tables: list[HuffmanTable]) -> int:
    """CRC32 over the canonical code lengths of every stage table."""
    return zlib.crc32(b"".join(bytes(table.lengths) for table in tables))


def encode_segments(
    indices: np.ndarray, tables: list[HuffmanTable], blocks_per_frame: int
) -> list[list[bytes]]:
    """indices (stages, frames * blocks_per_frame) -> segments[frame][stage]."""
    values = np.asarray(indices)
    if values.ndim != 2 or len(tables) != values.shape[0]:
        raise ValueError("indices must be (n_stages, n_blocks) matching the tables")
    if values.shape[1] % blocks_per_frame:
        raise ValueError("block count is not a whole number of frames")
    n_stages, n_blocks = values.shape
    n_frames = n_blocks // blocks_per_frame
    reshaped = values.reshape(n_stages, n_frames, blocks_per_frame)
    return [
        [tables[stage].encode(reshaped[stage, frame]) for stage in range(n_stages)]
        for frame in range(n_frames)
    ]


def decode_segments(
    segments: list[list[bytes]], tables: list[HuffmanTable], blocks_per_frame: int
) -> np.ndarray:
    n_frames, n_stages = len(segments), len(segments[0])
    out = np.empty((n_stages, n_frames, blocks_per_frame), dtype=np.int32)
    for frame, frame_segments in enumerate(segments):
        if len(frame_segments) != n_stages:
            raise ValueError("inconsistent segment count per frame")
        for stage, data in enumerate(frame_segments):
            out[stage, frame] = tables[stage].decode(data, blocks_per_frame)
    return out.reshape(n_stages, -1)


def pack(
    indices: np.ndarray, tables: list[HuffmanTable], height: int, width: int, block: int = 8
) -> bytes:
    """Serialize stage indices with their Huffman tables into a container byte string."""
    blocks_per_frame = _blocks_per_frame(height, width, block)
    segments = encode_segments(np.asarray(indices), tables, blocks_per_frame)
    n_stages = len(tables)
    n_frames = len(segments)
    parts = [
        _HEAD.pack(MAGIC, VERSION, block, width, height, n_frames, n_stages),
        b"".join(_K.pack(len(table.lengths)) for table in tables),
        struct.pack("<I", tables_crc(tables)),
    ]
    for frame_segments in segments:
        for payload in frame_segments:
            if len(payload) > 0xFFFF:
                raise ValueError("segment too large for the u16 length field")
            parts.append(_LEN.pack(len(payload)))
            parts.append(payload)
    return b"".join(parts)


def unpack(payload: bytes, tables: list[HuffmanTable]) -> tuple[np.ndarray, dict[str, int]]:
    """Parse a container byte string, verifying table identity before decoding."""
    if len(payload) < _HEAD.size + 4:
        raise ValueError("truncated stream header")
    magic, version, block, width, height, n_frames, n_stages = _HEAD.unpack_from(payload, 0)
    if magic != MAGIC or version != VERSION:
        raise ValueError("not an RVQV v1 stream")
    position = _HEAD.size
    if len(payload) < position + 2 * n_stages + 4:
        raise ValueError("truncated stream table header")
    ks = [_K.unpack_from(payload, position + 2 * stage)[0] for stage in range(n_stages)]
    position += 2 * n_stages
    (crc,) = struct.unpack_from("<I", payload, position)
    position += 4
    expected = tables[:n_stages]
    if ks != [len(table.lengths) for table in expected] or crc != tables_crc(expected):
        raise ValueError("Huffman tables do not match the stream")
    segments = []
    for _ in range(n_frames):
        frame_segments = []
        for _ in range(n_stages):
            if len(payload) < position + _LEN.size:
                raise ValueError("truncated segment length field")
            (size,) = _LEN.unpack_from(payload, position)
            position += _LEN.size
            if len(payload) < position + size:
                raise ValueError("truncated segment payload")
            frame_segments.append(payload[position : position + size])
            position += size
        segments.append(frame_segments)
    if position != len(payload):
        raise ValueError("trailing bytes after the last segment")
    info = {
        "block": block,
        "width": width,
        "height": height,
        "n_frames": n_frames,
        "n_stages": n_stages,
    }
    return decode_segments(segments, expected, _blocks_per_frame(height, width, block)), info


def write_stream(
    path: Path,
    indices: np.ndarray,
    tables: list[HuffmanTable],
    height: int,
    width: int,
    block: int = 8,
) -> int:
    """Write the stream to disk and return its size in bytes as stored."""
    path = Path(path)
    path.write_bytes(pack(indices, tables, height, width, block))
    return path.stat().st_size


def read_stream(path: Path, tables: list[HuffmanTable]) -> tuple[np.ndarray, dict[str, int]]:
    """Read a stream file from disk and decode it against the given tables."""
    return unpack(Path(path).read_bytes(), tables)
