"""Unit tests that need no network: python -m pytest tests -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bitstream import pack, unpack  # noqa: E402
from blocks import blocks_to_frames, frames_to_blocks  # noqa: E402
from data import DATA_DIR, read_y4m, y4m_path  # noqa: E402
from huffman import HuffmanTable, canonical_codes, code_lengths  # noqa: E402
from metrics import bd_quality, bd_rate, psnr_y, ssim_y  # noqa: E402
from vq import RVQCodec, nearest_codeword  # noqa: E402

rng = np.random.default_rng(0)


# --- data -------------------------------------------------------------------
def write_y4m(path, frames, w=352, h=288):
    with open(path, "wb") as f:
        f.write(f"YUV4MPEG2 W{w} H{h} F30000:1001 Ip A1:1 C420jpeg\n".encode())
        for y, cb, cr in frames:
            f.write(b"FRAME\n" + y.tobytes() + cb.tobytes() + cr.tobytes())


def test_y4m_parser(tmp_path):
    frames = [(rng.integers(0, 256, (288, 352), np.uint8),
               rng.integers(0, 256, (144, 176), np.uint8),
               rng.integers(0, 256, (144, 176), np.uint8)) for _ in range(3)]
    write_y4m(tmp_path / "x_cif.y4m", frames)
    v = read_y4m(tmp_path / "x_cif.y4m")
    assert v.y.shape == (3, 288, 352) and v.cb.shape == (3, 144, 176)
    for i, (y, cb, cr) in enumerate(frames):
        assert np.array_equal(v.y[i], y) and np.array_equal(v.cb[i], cb) and np.array_equal(v.cr[i], cr)
    assert abs(v.fps - 29.97) < 0.01


def test_y4m_rejects_wrong_size(tmp_path):
    write_y4m(tmp_path / "s_cif.y4m", [(np.zeros((16, 16), np.uint8), np.zeros((8, 8), np.uint8),
                                         np.zeros((8, 8), np.uint8))], w=16, h=16)
    with pytest.raises(ValueError):
        read_y4m(tmp_path / "s_cif.y4m")


# --- blocks -----------------------------------------------------------------
def test_block_round_trip_exact():
    frames = rng.integers(0, 256, (4, 288, 352), np.uint8)
    x = frames_to_blocks(frames)
    assert x.shape == (4 * 36 * 44, 64)
    assert x.min() >= -128 and x.max() <= 127
    assert np.array_equal(blocks_to_frames(x, frames.shape), frames)


def test_block_layout():
    frames = rng.integers(0, 256, (2, 288, 352), np.uint8)
    x = frames_to_blocks(frames)
    # block 45 of frame 1 = block row 1, column 1
    assert np.array_equal(x[1584 + 45].reshape(8, 8) + 128, frames[1, 8:16, 8:16])


@pytest.mark.skipif(not y4m_path("akiyo").exists(), reason="data not downloaded")
def test_block_round_trip_real_video():
    y = read_y4m(y4m_path("akiyo", DATA_DIR)).y[:10]
    assert np.array_equal(blocks_to_frames(frames_to_blocks(y), y.shape), y)


# --- VQ / RVQ ---------------------------------------------------------------
def test_nearest_codeword_matches_brute_force():
    x = rng.normal(0, 30, (3000, 64)).astype(np.float32)
    c = rng.normal(0, 30, (100, 64)).astype(np.float32)
    idx = nearest_codeword(x, c, chunk=512)
    d = ((x[:, None, :] - c[None]) ** 2).sum(-1)
    assert np.allclose(d[np.arange(len(x)), idx], d.min(1), rtol=1e-4)


def test_rvq_stages_reduce_error_and_prefix_decodes():
    frames = rng.integers(60, 200, (6, 288, 352), np.uint8)
    x = frames_to_blocks(frames)
    codec = RVQCodec.train(x, k=16, n_stages=3)
    idx = codec.encode(frames)
    assert idx.shape == (3, 6 * 1584)
    errs = [np.mean((codec.decode(idx[:l]).astype(float) - frames) ** 2) for l in (1, 2, 3)]
    assert errs[0] > errs[1] > errs[2]


def test_codec_save_load(tmp_path):
    codec = RVQCodec([rng.normal(size=(16, 64)), rng.normal(size=(16, 64))])
    codec.save(tmp_path / "c.npz")
    back = RVQCodec.load(tmp_path / "c.npz")
    assert back.n_stages == 2 and all(np.array_equal(a, b) for a, b in zip(codec.codebooks, back.codebooks))


# --- Huffman / bitstream ------------------------------------------------------
def test_huffman_lengths_kraft_and_limit():
    counts = np.r_[1e9, np.ones(1023)]  # very skewed, would exceed 16 bits unlimited
    n = code_lengths(counts)
    assert n.max() <= 16 and np.sum(2.0 ** -n) <= 1 + 1e-12
    codes = canonical_codes(n)
    strs = {format(int(c), f"0{int(l)}b") for c, l in zip(codes, n)}
    assert len(strs) == len(n)
    assert not any(a != b and b.startswith(a) for a in strs for b in strs)  # prefix-free


@pytest.mark.parametrize("k", [1, 2, 16, 256, 1024])
def test_huffman_round_trip(k):
    train = rng.zipf(1.5, 20000) % k
    table = HuffmanTable.fit(train, k)
    sym = rng.integers(0, k, 5000)
    assert np.array_equal(table.decode(table.encode(sym), len(sym)), sym)


def test_bitstream_round_trip():
    k, n_stages = 64, 3
    idx = rng.integers(0, k, (n_stages, 5 * 1584)).astype(np.int32)
    tables = [HuffmanTable.fit(idx[s], k) for s in range(n_stages)]
    buf = pack(idx, tables, 288, 352)
    back, info = unpack(buf, tables)
    assert np.array_equal(back, idx) and info["n_frames"] == 5
    with pytest.raises(ValueError):
        unpack(buf, [HuffmanTable.fit(idx[0][:10], k)] * n_stages)  # wrong tables


# --- metrics ----------------------------------------------------------------
def test_metrics():
    a = rng.integers(0, 256, (2, 64, 64), np.uint8)
    assert psnr_y(a, a) == float("inf") and ssim_y(a, a) == pytest.approx(1.0)
    b = np.clip(a.astype(int) + 1, 0, 255).astype(np.uint8)
    mse = np.mean((a.astype(float) - b) ** 2)
    assert psnr_y(a, b) == pytest.approx(10 * np.log10(255 ** 2 / mse))


def test_bd_metrics():
    rate = np.array([0.1, 0.2, 0.4, 0.8])
    psnr = np.array([25.0, 28.0, 31.0, 34.0])
    assert bd_rate(rate, psnr, rate, psnr) == pytest.approx(0, abs=1e-9)
    assert bd_rate(rate, psnr, 0.9 * rate, psnr) == pytest.approx(-10, abs=1e-6)  # 10% fewer bits
    assert bd_quality(rate, psnr, rate, psnr + 0.5) == pytest.approx(0.5, abs=1e-9)
    assert np.isnan(bd_rate(rate, psnr, rate, psnr + 20))  # no shared quality range


def test_ops_per_block():
    vq = RVQCodec([np.zeros((1024, 64))])
    rvq = RVQCodec([np.zeros((256, 64))] * 4)
    assert vq.ops_per_block()["encode"] == 2 * 1024 * 64 + 2 * 1024 + 64
    assert rvq.ops_per_block()["decode"] == 4 * 64
    assert vq.model_bytes() == rvq.model_bytes()  # equal codebook memory
