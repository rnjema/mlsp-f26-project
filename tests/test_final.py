import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vcrvq import codec as C  # noqa: E402
from vcrvq import network as N  # noqa: E402
from vcrvq.data import Video  # noqa: E402
from vcrvq.huffman import BitReader, HuffmanTable, pack_codes  # noqa: E402
from vcrvq.motion import Predictor, estimate_motion  # noqa: E402

rng = np.random.default_rng(1)


def test_bitreader_multiple_streams():
    a = HuffmanTable.fit(rng.zipf(1.7, 5000) % 50, 50)
    b = HuffmanTable.fit(rng.integers(0, 7, 100), 7)
    sa, sb, sc = rng.integers(0, 50, 300), rng.integers(0, 7, 41), rng.integers(0, 50, 5)
    data = pack_codes(np.r_[a.codes[sa], b.codes[sb], a.codes[sc]], np.r_[a.lengths[sa], b.lengths[sb], a.lengths[sc]])
    rd = BitReader(data)
    assert np.array_equal(rd.read(a, 300), sa)
    assert np.array_equal(rd.read(b, 41), sb)
    out = []
    rd.read_while(a, lambda s: out.append(s) or len(out) < 5)
    assert np.array_equal(out, sc)
    with pytest.raises(ValueError):
        rd.read(a, 50)


def test_motion_finds_global_shift():
    ref = rng.integers(0, 256, (288, 352)).astype(np.uint8)
    cur = np.roll(ref, (3, -2), axis=(0, 1))
    mv = estimate_motion(cur, ref, radius=7, lam=0)
    inner = mv.reshape(36, 44, 2)[2:-2, 2:-2].reshape(-1, 2)
    assert np.all(inner == (-3, 2))
    p = Predictor(ref, ref[::2, ::2], ref[::2, ::2], radius=7)
    pred = p.luma(mv)
    blocks = cur.reshape(36, 8, 44, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    assert np.array_equal(pred.reshape(36, 44, 64)[2:-2, 2:-2], blocks.reshape(36, 44, 64)[2:-2, 2:-2])


def test_chroma_half_pel_is_bilinear():
    cb = rng.integers(0, 256, (144, 176)).astype(np.uint8)
    p = Predictor(np.zeros((288, 352), np.uint8), cb, cb, radius=7)
    out = p.chroma(np.array([[1, 0]] * C.NB, np.int32))[:, :16].reshape(36, 44, 4, 4)
    want = (cb[1:5, 0:4].astype(float) + cb[0:4, 0:4]) / 2
    assert np.allclose(out[0, 0], want)


def tiny_setup(gop=4, n_frames=6):
    cfg = C.Config(k=8, luma_stages=3, chroma_stages=2, layers=(1, 2), gop=gop, max_rows=6)
    t = np.arange(n_frames)[:, None, None]
    yy, xx = np.mgrid[0:288, 0:352]
    y = (128 + 60 * np.sin((xx[None] + 2 * t) / 17.0) * np.cos((yy[None] - t) / 23.0)).astype(np.uint8)
    y = np.clip(y + rng.integers(-3, 4, y.shape), 0, 255).astype(np.uint8)
    cb = y[:, ::2, ::2] // 2 + 60
    cr = 255 - y[:, ::2, ::2]
    video = Video("synthetic", y, cb.astype(np.uint8), cr.astype(np.uint8), 30.0)
    model = C.train_model([video], cfg)
    mvs = C.motion_field(video, cfg)
    tables = C.fit_tables(model, cfg, [video], 50.0, [mvs], passes=1)
    return cfg, video, model, tables, mvs


@pytest.fixture(scope="module")
def tiny():
    return tiny_setup()


def test_codec_decodes_bit_exact_from_packets(tiny):
    cfg, video, model, tables, mvs = tiny
    enc = C.encode_sequence(video, model, tables, cfg, 50.0, mvs)
    assert all(p.size <= cfg.mtu for p in enc.packets)
    assert any(not f.intra_frame and f.inter.any() for f in enc.frames)
    back = []
    for p in enc.packets:
        raw = p.to_bytes()
        frame, layer, first, n = C.PKT_HEADER.unpack_from(raw)
        back.append(C.Packet(frame, layer, -1, first, n, raw[C.PKT_HEADER.size:]))
    parsed = C.parse_sequence(back, video.n_frames, tables, cfg)
    y, cb, cr, lost = C.decode_sequence(parsed, None, model, cfg)
    assert lost == 0
    assert np.array_equal(y, enc.y) and np.array_equal(cb, enc.cb) and np.array_equal(cr, enc.cr)


def test_losing_refinement_layer_keeps_base(tiny):
    cfg, video, model, tables, mvs = tiny
    enc = C.encode_sequence(video, model, tables, cfg, 50.0, mvs)
    parsed = C.parse_sequence(enc.packets, video.n_frames, tables, cfg)
    slots = C.packet_slots(parsed, enc.packets)
    ok = np.array([layer == 0 for _, _, layer in slots])
    y, _, _, lost = C.decode_sequence(parsed, C.received_arrays(parsed, slots, ok), model, cfg)
    assert lost == 0
    mse_full = np.mean((enc.y.astype(float) - video.y) ** 2)
    mse_base = np.mean((y.astype(float) - video.y) ** 2)
    assert mse_base >= mse_full


@pytest.mark.parametrize("method", C.CONCEALMENT)
def test_concealment_runs_and_marks_lost_blocks(tiny, method):
    cfg, video, model, tables, mvs = tiny
    enc = C.encode_sequence(video, model, tables, cfg, 50.0, mvs)
    parsed = C.parse_sequence(enc.packets, video.n_frames, tables, cfg)
    slots = C.packet_slots(parsed, enc.packets)
    ok = np.array([not (t == 2 and g == 0) for t, g, _ in slots])
    y, cb, cr, lost = C.decode_sequence(parsed, C.received_arrays(parsed, slots, ok), model, cfg, method)
    rows = parsed[2].groups[0][1]
    assert lost == pytest.approx(rows * C.NBX / (video.n_frames * C.NB))
    assert np.array_equal(y[:2], enc.y[:2])


def test_variants_and_tables_round_trip(tiny, tmp_path):
    cfg, video, model, tables, mvs = tiny
    tables.save(tmp_path / "t.npz")
    t2 = C.Tables.load(tmp_path / "t.npz")
    assert t2.skip_bits == pytest.approx(tables.skip_bits)
    for variant in (dict(max_depth=1), dict(fixed_depth=True), dict(gop=1)):
        c2 = replace(cfg, **variant)
        enc = C.encode_sequence(video, model, t2, c2, 50.0, mvs)
        if "max_depth" in variant:
            assert max(f.d.max() for f in enc.frames) <= 1
        if "fixed_depth" in variant:
            assert all((f.d == c2.luma_stages).all() for f in enc.frames)
        parsed = C.parse_sequence(enc.packets, video.n_frames, t2, c2)
        assert np.array_equal(C.decode_sequence(parsed, None, model, c2)[0], enc.y)


def fake_packets(n=20):
    return [C.Packet(i // 4, i % 2, 0, 0, 1, rng.integers(0, 256, rng.integers(5, 60)).astype(np.uint8).tobytes())
            for i in range(n)]


def test_parity_recovers_any_single_loss():
    pk = fake_packets()
    tx = N.build_transmission(pk, {0: 3, 1: 3})
    n_par = sum(1 for kind, _ in tx if kind == "parity")
    assert n_par == 4 + 4
    for drop in range(len(pk)):
        delivered = np.array([not (kind == "data" and x == drop) for kind, x in tx])
        assert N.deliver(pk, tx, delivered, verify=True).all()


def test_parity_cannot_recover_two_losses_in_a_block():
    pk = fake_packets()
    tx = N.build_transmission(pk, {0: 5})
    layer0 = [i for i, p in enumerate(pk) if p.layer == 0][:2]
    delivered = np.array([not (kind == "data" and x in layer0) for kind, x in tx])
    assert N.deliver(pk, tx, delivered).sum() == len(pk) - 2


@pytest.mark.parametrize("model", ["bernoulli", "gilbert"])
def test_channel_loss_rate(model):
    ok = N.channel(200_000, 0.05, model, np.random.default_rng(0), burst=4)
    assert 1 - ok.mean() == pytest.approx(0.05, abs=0.005)
    if model == "gilbert":
        lost = ~ok
        starts = np.sum(lost[1:] & ~lost[:-1])
        assert lost.sum() / starts == pytest.approx(4, rel=0.1)
