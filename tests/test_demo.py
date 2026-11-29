import queue
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vcrvq import codec as C  # noqa: E402
from vcrvq import demo as D  # noqa: E402
from vcrvq import experiments as E  # noqa: E402
from vcrvq import proxy as P  # noqa: E402
from vcrvq.data import Video  # noqa: E402

rng = np.random.default_rng(3)


def tiny_stream(gop=4, n_frames=6):
    cfg = C.Config(k=8, luma_stages=3, chroma_stages=2, layers=(1, 2), gop=gop, max_rows=6)
    t = np.arange(n_frames)[:, None, None]
    yy, xx = np.mgrid[0:288, 0:352]
    y = (128 + 60 * np.sin((xx[None] + 2 * t) / 17.0) * np.cos((yy[None] - t) / 23.0)).astype(np.uint8)
    y = np.clip(y + rng.integers(-3, 4, y.shape), 0, 255).astype(np.uint8)
    cb = (y[:, ::2, ::2] // 2 + 60).astype(np.uint8)
    cr = (255 - y[:, ::2, ::2]).astype(np.uint8)
    video = Video("synthetic", y, cb, cr, 30.0)
    model = C.train_model([video], cfg)
    mvs = C.motion_field(video, cfg)
    tables = C.fit_tables(model, cfg, [video], 50.0, [mvs], passes=1)
    enc = C.encode_sequence(video, model, tables, cfg, 50.0, mvs)
    return cfg, video, model, tables, enc


def wire_packets(enc, cfg, fec="none", drop=()):
    _, tx = E.fec_scheme(fec, enc.packets, cfg, {})
    dgrams, _ = D.datagrams_from_tx(tx, enc.packets)
    got = list(dgrams[1:])  # skip the manifest
    for i in drop:
        got[i] = None
    data, parities = {}, []
    for d in got:
        if d is None:
            continue
        kind, a, b = D.parse_datagram(d)
        if kind == "data":
            data[a] = b
        else:
            parities.append((a, b))
    return D.packets_from_data(D.recover_data(data, parities))


def test_datagrams_round_trip_bit_exact():
    cfg, video, model, tables, enc = tiny_stream()
    packets = wire_packets(enc, cfg)
    assert [(p.frame, p.layer, p.first, p.n_slices, p.payload) for p in packets] == [
        (p.frame, p.layer, p.first, p.n_slices, p.payload) for p in enc.packets]
    parsed = C.parse_sequence(packets, video.n_frames, tables, cfg)
    y, cb, cr, lost = C.decode_sequence(parsed, None, model, cfg)
    assert lost == 0
    assert np.array_equal(y, enc.y)


def test_wire_parity_recovers_single_loss():
    cfg, video, model, tables, enc = tiny_stream()
    dgrams, _ = D.datagrams_from_tx(E.fec_scheme("equal", enc.packets, cfg, {})[1], enc.packets)
    drop = next(i for i, d in enumerate(dgrams[1:]) if D.parse_datagram(d)[0] == "data")
    packets = wire_packets(enc, cfg, fec="equal", drop=(drop,))
    assert len(packets) == len(enc.packets)


def test_udp_end_to_end_no_loss():
    cfg, video, model, tables, enc = tiny_stream()
    _, tx = E.fec_scheme("none", enc.packets, cfg, {})
    dgrams, frame_of = D.datagrams_from_tx(tx, enc.packets)
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    probe.bind(("127.0.0.1", 0))
    addr = f"127.0.0.1:{probe.getsockname()[1]}"
    probe.close()
    rx = D.Receiver(addr, model, tables, cfg, "hybrid")
    out: queue.Queue = queue.Queue()
    th = threading.Thread(target=rx.run, args=(out,), daemon=True)
    th.start()
    D.Sender(dgrams, frame_of, addr, video.fps, 100.0).start()  # speed 100: no pacing delay
    got = {}
    deadline = time.time() + 30
    while True:
        item = out.get(timeout=10)
        if item is None or time.time() > deadline:
            break
        t, y, cb, cr, lost = item
        got[t] = (y, lost)
    th.join(timeout=5)
    assert sorted(got) == list(range(video.n_frames))
    assert all(np.array_equal(got[t][0], enc.y[t]) for t in got)
    assert all(not got[t][1].any() for t in got)


@pytest.mark.parametrize("model", ["bernoulli", "gilbert"])
def test_proxy_drop_models_match_network_channel(model):
    drops = P._drops(200_000, 0.05, model, np.random.default_rng(0))
    assert drops.mean() == pytest.approx(0.05, abs=0.005)
    if model == "gilbert":
        starts = np.sum(drops[1:] & ~drops[:-1])
        assert drops.sum() / starts == pytest.approx(4, rel=0.1)
