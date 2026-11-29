import numpy as np
import pytest

from vcrvq.entropy import HuffmanTable
from vcrvq.stream import (
    decode_segments,
    encode_segments,
    pack,
    read_stream,
    tables_crc,
    unpack,
    write_stream,
)


def _tables(ks=(7, 5), seed=0):
    rng = np.random.default_rng(seed)
    return [HuffmanTable.from_counts(rng.integers(1, 50, size=k)) for k in ks]


def _indices(tables, frames=2, blocks_per_frame=48, seed=1):
    rng = np.random.default_rng(seed)
    return np.stack(
        [rng.integers(0, len(table.lengths), frames * blocks_per_frame) for table in tables]
    )


def test_pack_unpack_round_trip():
    tables = _tables()
    indices = _indices(tables)
    decoded, info = unpack(pack(indices, tables, height=48, width=64), tables)
    assert np.array_equal(decoded, indices)
    assert info == {"block": 8, "width": 64, "height": 48, "n_frames": 2, "n_stages": 2}


def test_stream_file_round_trip(tmp_path):
    tables = _tables()
    indices = _indices(tables)
    path = tmp_path / "clip.rvq"
    size = write_stream(path, indices, tables, height=48, width=64)
    assert size == path.stat().st_size
    decoded, _ = read_stream(path, tables)
    assert np.array_equal(decoded, indices)


def test_segments_are_self_delimiting():
    tables = _tables()
    indices = _indices(tables, frames=3)
    segments = encode_segments(indices, tables, blocks_per_frame=48)
    assert len(segments) == 3
    assert all(len(frame) == 2 for frame in segments)
    assert np.array_equal(decode_segments(segments, tables, blocks_per_frame=48), indices)


def test_rejects_foreign_tables():
    tables = _tables()
    indices = _indices(tables)
    payload = pack(indices, tables, height=48, width=64)
    with pytest.raises(ValueError, match="tables"):
        unpack(payload, _tables(seed=9))
    same_size_different_lengths = [
        HuffmanTable.from_counts(np.arange(1, 8)),
        tables[1],
    ]
    assert tables_crc(same_size_different_lengths) != tables_crc(tables)
    with pytest.raises(ValueError, match="tables"):
        unpack(payload, same_size_different_lengths)


def test_rejects_bad_magic_version_and_truncation():
    tables = _tables()
    indices = _indices(tables)
    payload = pack(indices, tables, height=48, width=64)
    with pytest.raises(ValueError, match="RVQV"):
        unpack(b"NOPE" + payload[4:], tables)
    bad_version = bytearray(payload)
    bad_version[4] = 99
    with pytest.raises(ValueError, match="RVQV"):
        unpack(bytes(bad_version), tables)
    with pytest.raises(ValueError, match="truncated"):
        unpack(payload[:10], tables)
    with pytest.raises(ValueError, match="truncated"):
        unpack(payload[:-1], tables)


def test_rejects_oversized_segment():
    table = HuffmanTable.from_counts(np.ones(256, dtype=np.int64))
    height, width = 2048, 2056
    blocks_per_frame = (height // 8) * (width // 8)
    assert blocks_per_frame > 0xFFFF
    indices = np.zeros((1, blocks_per_frame), dtype=np.int64)
    with pytest.raises(ValueError, match="u16"):
        pack(indices, [table], height=height, width=width)


def test_rejects_mismatched_indices():
    tables = _tables()
    indices = _indices(tables)[:, :47]
    with pytest.raises(ValueError, match="frames"):
        pack(indices, tables, height=48, width=64)
