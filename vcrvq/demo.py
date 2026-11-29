"""Live demo: encode -> lossy UDP wire -> decode -> watch it degrade.

The encoder produces the same real packets as the experiments, the proxy
(`proxy.py`) plays the lossy wire, and the receiver decodes from whatever
survives, with the chosen error concealment. A 3-up view shows the original,
the decoded frame (lost groups tinted red), and the amplified error.

    python main.py demo --seq foreman --loss 5 --model gilbert --conceal hybrid

Wire format (all little endian, datagrams bounded by the 1200-byte MTU):

    data     : <H seq> <packet bytes from Packet.to_bytes()>     seq < 0xFFF0
    parity   : <H 0xFFFF, H n> n * <H member seq> <XOR payload>
    manifest : <H 0xFFFE, H n> n * <H seq, H frame>
    end      : <H 0xFFFD>

`seq` is the packet's index in the transmission order. The manifest (sent
first, not exposed to loss) maps every seq to its frame so the receiver can
decode a frame as soon as the next frame starts arriving and can tell which
parity blocks are eligible to recover it.
"""
from __future__ import annotations

import logging
import queue
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from . import codec as C
from . import experiments as E
from . import network as N
from .data import load_sequence
from .metrics import psnr_y

log = logging.getLogger("demo")

PARITY_MARK = 0xFFFF
MANIFEST_MARK = 0xFFFE
END_MARK = 0xFFFD
SEQ = struct.Struct("<H")
PARITY_HDR = struct.Struct("<HH")


def datagrams_from_tx(tx, packets) -> tuple[list[bytes], list[int]]:
    """Serialize a transmission (experiments format) into wire datagrams.

    Returns (datagrams, frame_of) with one datagram per tx entry; parity and
    manifest datagrams map to the highest frame of their members so the sender
    paces them correctly. `tx` entries reference packets by index.
    """
    frame_of_pkt = [p.frame for p in packets]
    manifest = [MANIFEST_MARK, len(packets)]
    for i, f in enumerate(frame_of_pkt):
        manifest += [i, f]
    out = [struct.pack(f"<{len(manifest)}H", *manifest)]
    frame_of = [-1]
    for kind, x in tx:
        if kind == "data":
            out.append(SEQ.pack(x) + packets[x].to_bytes())
            frame_of.append(frame_of_pkt[x])
        else:
            out.append(PARITY_HDR.pack(PARITY_MARK, len(x.members))
                       + b"".join(SEQ.pack(m) for m in x.members) + x.payload)
            frame_of.append(max(frame_of_pkt[j] for j in x.members))
    return out, frame_of


def parse_datagram(raw: bytes):
    """One wire datagram -> ("data", seq, packet_bytes) | ("parity", members, payload)."""
    (mark,) = SEQ.unpack_from(raw)
    if mark == PARITY_MARK:
        _, n = PARITY_HDR.unpack_from(raw)
        off = PARITY_HDR.size
        members = list(struct.unpack(f"<{n}H", raw[off:off + 2 * n]))
        return "parity", members, raw[off + 2 * n:]
    return "data", mark, raw[SEQ.size:]


def recover_data(data: dict[int, bytes], parities) -> dict[int, bytes]:
    """Apply XOR parity: recover any block with exactly one missing member."""
    out = dict(data)
    for members, payload in parities:
        missing = [m for m in members if m not in out]
        if len(missing) == 1 and all(m in out for m in members if m != missing[0]):
            out[missing[0]] = N.recover_one(payload, [out[m] for m in members if m != missing[0]])
            log.info("parity recovered packet seq %d", missing[0])
    return out


def packets_from_data(data: dict[int, bytes]) -> list[C.Packet]:
    packets = []
    for seq, raw in sorted(data.items()):
        frame, layer, first, n = C.PKT_HEADER.unpack_from(raw)
        packets.append(C.Packet(frame, layer, -1, first, n, raw[C.PKT_HEADER.size:]))
    return packets


class Sender(threading.Thread):
    def __init__(self, datagrams, frame_of, target, fps, speed):
        super().__init__(daemon=True)
        self.datagrams, self.frame_of = datagrams, frame_of
        host, port = target.rsplit(":", 1)
        self.target = (host, int(port))
        self.fps, self.speed = fps, speed
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def run(self):
        t0 = time.perf_counter()
        for dgram, frame in zip(self.datagrams, self.frame_of):
            self.sock.sendto(dgram, self.target)
            due = frame / (self.fps * self.speed)
            elapsed = time.perf_counter() - t0
            if due > elapsed:
                time.sleep(due - elapsed)
        self.sock.sendto(SEQ.pack(END_MARK), self.target)


class Receiver:
    """Listens for datagrams, decodes frames as they complete, feeds a queue."""

    def __init__(self, bind_addr, model, tables, cfg, conceal):
        self.model, self.tables, self.cfg, self.conceal = model, tables, cfg, conceal
        self.decoder = C.StreamDecoder(model, cfg, conceal)
        host, port = bind_addr.rsplit(":", 1)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 22)
        self.sock.bind((host, int(port)))
        self.sock.settimeout(0.2)
        self.pending: dict[int, list[bytes]] = {}
        self.parities: list[tuple[list[int], bytes]] = []
        self.seq_frame: dict[int, int] = {}
        self.decoded_t = -1
        self.max_frame = -1

    def _decode_frame(self, t: int, out: queue.Queue) -> None:
        dgrams = self.pending.pop(t, [])
        data = {}
        for d in dgrams:
            kind, a, b = parse_datagram(d)
            if kind == "data":
                data[a] = b
        data = recover_data(data, self._eligible_parity(t))
        packets = packets_from_data(data)
        pf = C.parse_frame(packets, t % self.cfg.gop == 0, self.tables, self.cfg)
        # parse_frame sees only what arrived, so pf.has_layer already is the
        # delivery mask: pass received=None (otherwise every layer looks OK).
        y, cb, cr, lost = self.decoder.decode_frame(pf, None)
        out.put((t, y, cb, cr, lost))

    def _eligible_parity(self, t: int):
        """Parity blocks whose members are all known to belong to frames <= t."""
        eligible, keep = [], []
        for members, payload in self.parities:
            frames = [self.seq_frame.get(m) for m in members]
            if all(f is not None and f <= t for f in frames):
                eligible.append((members, payload))
            else:
                keep.append((members, payload))
        self.parities = keep
        return eligible

    def run(self, out: queue.Queue) -> None:
        while True:
            try:
                dgram, _ = self.sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                break
            (mark,) = SEQ.unpack_from(dgram)
            if mark == END_MARK:
                for t in range(self.decoded_t + 1, self.max_frame + 1):
                    self._decode_frame(t, out)
                break
            if mark == MANIFEST_MARK:
                n = struct.unpack_from("<H", dgram, SEQ.size)[0]
                flat = struct.unpack(f"<{2 * n}H", dgram[2 * SEQ.size:2 * SEQ.size + 4 * n])
                self.seq_frame = dict(zip(flat[::2], flat[1::2]))
                continue
            kind, a, b = parse_datagram(dgram)
            if kind == "parity":
                self.parities.append((a, b))
                continue
            frame = C.PKT_HEADER.unpack_from(b)[0]
            self.seq_frame.setdefault(a, frame)
            self.pending.setdefault(frame, []).append(dgram)
            self.max_frame = max(self.max_frame, frame)
            if frame > self.decoded_t + 1:
                for t in range(self.decoded_t + 1, frame):
                    self._decode_frame(t, out)
                self.decoded_t = frame - 1
        out.put(None)


def overlay_lost(y: np.ndarray, lost: np.ndarray) -> np.ndarray:
    rgb = np.stack([y] * 3, axis=-1).astype(np.float32)
    mask = np.kron(lost.reshape(C.NBY, C.NBX), np.ones((C.B, C.B), bool))
    rgb[mask] = 0.6 * rgb[mask] + 0.4 * np.array([255, 0, 0])
    return rgb.astype(np.uint8)


def view(stream: queue.Queue, video, headless: Path | None, speed: float) -> None:
    import matplotlib

    if headless:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    try:
        fig.canvas.manager.set_window_title("RVQ codec over a lossy wire")
    except AttributeError:
        pass
    for ax, title in zip(axes, ("encoder view (original)", "decoder view (red = lost group)",
                                "error x4")):
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    im0 = axes[0].imshow(np.zeros((C.H, C.W)), cmap="gray", vmin=0, vmax=255)
    im1 = axes[1].imshow(np.zeros((C.H, C.W, 3), np.uint8))
    im2 = axes[2].imshow(np.zeros((C.H, C.W)), cmap="hot", vmin=0, vmax=255)
    stats = fig.suptitle("")
    plt.tight_layout()
    plt.show(block=False)
    plt.pause(0.01)

    saved, lost_total = [], 0
    while True:
        item = stream.get()
        if item is None:
            break
        t, y, cb, cr, lost = item
        lost_total += int(lost.sum())
        ref = video.y[t]
        err = np.clip(np.abs(y.astype(np.int16) - ref.astype(np.int16)) * 4, 0, 255).astype(np.uint8)
        im0.set_data(ref)
        im1.set_data(overlay_lost(y, lost))
        im2.set_data(err)
        q = "  PSNR-Y   inf dB" if np.array_equal(ref, y) else f"  PSNR-Y {psnr_y(ref, y):6.2f} dB"
        stats.set_text(f"frame {t + 1}/{video.n_frames}{q}  lost blocks {lost_total} "
                       f"({100.0 * lost_total / ((t + 1) * C.NB):.1f}%)")
        fig.canvas.draw()
        if headless:
            saved.append(np.asarray(fig.canvas.buffer_rgba()).copy())
        else:
            plt.pause(max(0.001, 1.0 / (video.fps * speed) - 0.005))
    if headless:
        from PIL import Image
        imgs = [Image.fromarray(f) for f in saved]
        headless.parent.mkdir(parents=True, exist_ok=True)
        imgs[0].save(headless, save_all=True, append_images=imgs[1:],
                     duration=int(1000 / video.fps), loop=0)
        log.info("saved %s (%d frames)", headless, len(imgs))
    plt.close(fig)


def run_demo(seq="foreman", frames=90, lam=100.0, loss=5.0, model="gilbert", conceal="hybrid",
             fec="none", seed=0, speed=1.0, headless: Path | None = None, gop=10,
             listen="127.0.0.1:9000", target="127.0.0.1:9001", spawn_proxy=True) -> None:
    if conceal not in C.CONCEALMENT:
        raise ValueError(f"conceal must be one of {C.CONCEALMENT}")
    video = load_sequence(seq, max_frames=frames)
    cfg = C.Config(gop=gop)
    log.info("loading model K=%d and tables (lambda=%g)", cfg.k, lam)
    model_cb = C.Model.load(E.model_prefix(cfg.k))
    tables = C.Tables.load(E.tables_path(C.Config(), lam))  # tables are GOP-agnostic; use the cached fit
    mvs = E.motion_cached(video, cfg)
    log.info("encoding %d frames (lambda=%g)", video.n_frames, lam)
    enc = C.encode_sequence(video, model_cb, tables, cfg, lam, mvs)
    scheme, tx = E.fec_scheme(fec, enc.packets, cfg, {})
    dgrams, frame_of = datagrams_from_tx(tx, enc.packets)
    log.info("stream: %d packets -> %d datagrams, %d bytes (%.0f kbps)",
             len(enc.packets), len(dgrams) - 1, sum(len(d) for d in dgrams),
             8 * sum(len(d) for d in dgrams) * video.fps / video.n_frames / 1000)

    proxy = None
    if spawn_proxy:
        proxy = subprocess.Popen([sys.executable, str(Path(__file__).resolve().parent / "proxy.py"),
                                  "--listen", listen, "--target", target,
                                  "--loss", str(loss), "--model", model, "--seed", str(seed)],
                                 stdout=sys.stdout, stderr=sys.stderr)
        time.sleep(0.4)  # let the proxy bind before the first datagrams arrive

    stream: queue.Queue = queue.Queue()
    rx = Receiver(target, model_cb, tables, cfg, conceal)
    threading.Thread(target=rx.run, args=(stream,), daemon=True).start()
    Sender(dgrams, frame_of, listen, video.fps, speed).start()
    try:
        view(stream, video, headless, speed)
    finally:
        if proxy is not None:
            proxy.terminate()
