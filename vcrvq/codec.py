from __future__ import annotations

import logging
import struct
import time
from dataclasses import dataclass, field

import numpy as np

from .blocks import chroma_to_blocks, frames_to_blocks
from .huffman import BitReader, HuffmanTable, pack_codes
from .motion import Predictor, estimate_motion
from .vq import RVQCodec, nearest_codeword

log = logging.getLogger(__name__)

H, W, B = 288, 352, 8
NBY, NBX = H // B, W // B
NB = NBY * NBX
PKT_HEADER = struct.Struct("<HBBB")
SEQ_HEADER_BYTES = 24


@dataclass(frozen=True)
class Config:
    k: int = 64
    luma_stages: int = 8
    chroma_stages: int = 4
    radius: int = 15
    gop: int = 30
    layers: tuple = (1, 2, 5)
    mtu: int = 1200
    max_rows: int = 12
    me_lambda: float = 4.0
    max_depth: int = 0
    fixed_depth: bool = False

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    @property
    def layer_of_stage(self) -> np.ndarray:
        return np.repeat(np.arange(self.n_layers), self.layers)[:self.luma_stages]

    def stages_of_layer(self, layer: int) -> list[int]:
        return [s for s in range(self.luma_stages) if self.layer_of_stage[s] == layer]

    @property
    def n_mode_i(self) -> int:
        return (self.luma_stages + 1) * (self.chroma_stages + 1)

    @property
    def n_mode_p(self) -> int:
        return NBX + 3 * self.n_mode_i

    @property
    def n_mvd(self) -> int:
        return (4 * self.radius + 1) ** 2


@dataclass
class Model:
    luma_intra: RVQCodec
    luma_inter: RVQCodec
    chroma_intra: RVQCodec
    chroma_inter: RVQCodec

    def codebook_bytes(self) -> int:
        return sum(c.model_bytes() for c in (self.luma_intra, self.luma_inter, self.chroma_intra, self.chroma_inter))

    def save(self, prefix) -> None:
        for name in ("luma_intra", "luma_inter", "chroma_intra", "chroma_inter"):
            getattr(self, name).save(f"{prefix}_{name}.npz")

    @classmethod
    def load(cls, prefix) -> "Model":
        return cls(*(RVQCodec.load(f"{prefix}_{n}.npz") for n in ("luma_intra", "luma_inter", "chroma_intra", "chroma_inter")))


class Tables:
    SINGLE = ("mode_i", "mode_p", "mvd")
    STAGED = ("li", "lp", "ci", "cp")

    def __init__(self, tables: dict, skip_bits: float):
        self.t, self.skip_bits = tables, float(skip_bits)

    def __getattr__(self, name):
        try:
            return self.__dict__["t"][name]
        except KeyError as e:
            raise AttributeError(name) from e

    @staticmethod
    def sizes(cfg: Config) -> dict:
        return dict(mode_i=cfg.n_mode_i, mode_p=cfg.n_mode_p, mvd=cfg.n_mvd)

    @classmethod
    def fit(cls, cfg: Config, symbols: dict | None = None) -> "Tables":
        symbols = symbols or {}
        empty = np.zeros(0, np.int64)
        t = {n: HuffmanTable.fit(symbols.get(n, empty), k) for n, k in cls.sizes(cfg).items()}
        for n in cls.STAGED:
            n_st = cfg.luma_stages if n[0] == "l" else cfg.chroma_stages
            t[n] = [HuffmanTable.fit(symbols.get(n, [empty] * n_st)[s], cfg.k) for s in range(n_st)]
        skip_bits = 1.0
        if "skip_blocks" in symbols and symbols["skip_blocks"] > 0:
            runs = symbols["mode_p"][symbols["mode_p"] < NBX]
            skip_bits = float(t["mode_p"].lengths[runs].sum()) / symbols["skip_blocks"]
        return cls(t, skip_bits)

    def table_bytes(self) -> int:
        n = sum(self.t[k].table_bytes() for k in self.SINGLE)
        return n + sum(tb.table_bytes() for k in self.STAGED for tb in self.t[k])

    def save(self, path) -> None:
        arrs = {k: self.t[k].lengths for k in self.SINGLE}
        arrs.update({f"{k}_{s}": tb.lengths for k in self.STAGED for s, tb in enumerate(self.t[k])})
        np.savez(path, skip_bits=np.array(self.skip_bits), **arrs)

    @classmethod
    def load(cls, path) -> "Tables":
        with np.load(path) as f:
            t = {k: HuffmanTable(f[k]) for k in cls.SINGLE}
            for k in cls.STAGED:
                n = len([x for x in f.files if x.startswith(k + "_")])
                t[k] = [HuffmanTable(f[f"{k}_{s}"]) for s in range(n)]
            return cls(t, float(f["skip_bits"]))


@dataclass
class FrameCode:
    intra_frame: bool
    inter: np.ndarray
    mv: np.ndarray
    d: np.ndarray
    c: np.ndarray
    lidx: np.ndarray
    cidx: np.ndarray


def mv_predictor(inter: np.ndarray, mv: np.ndarray) -> np.ndarray:
    mvz = np.where(inter[:, None], mv, 0).reshape(NBY, NBX, 2)
    pred = np.zeros_like(mvz)
    pred[:, 1:] = mvz[:, :-1]
    return pred.reshape(NB, 2)


def mvd_symbol(mvd: np.ndarray, radius: int) -> np.ndarray:
    span = 4 * radius + 1
    return (mvd[:, 0] + 2 * radius) * span + (mvd[:, 1] + 2 * radius)


def mvd_from_symbol(sym: np.ndarray, radius: int) -> np.ndarray:
    span = 4 * radius + 1
    return np.stack([sym // span - 2 * radius, sym % span - 2 * radius], axis=1).astype(np.int32)


def block_types(fc: FrameCode, radius: int):
    mvd = fc.mv - mv_predictor(fc.inter, fc.mv)
    explicit = fc.inter & np.any(mvd != 0, axis=1)
    t = np.where(fc.inter, np.where(explicit, 2, 1), 0)
    return t, explicit, mvd_symbol(mvd, radius)


def rvq_sweep(codec: RVQCodec, x: np.ndarray, tables):
    r = np.array(x, np.float32, copy=True)
    n, s_max = len(x), codec.n_stages
    idx = np.empty((s_max, n), np.int32)
    sse = np.empty((n, s_max + 1), np.float32)
    bits = np.zeros((n, s_max + 1), np.float32)
    sse[:, 0] = np.einsum("ij,ij->i", r, r)
    for s, cb in enumerate(codec.codebooks):
        idx[s] = nearest_codeword(r, cb)
        r -= cb[idx[s]]
        sse[:, s + 1] = np.einsum("ij,ij->i", r, r)
        bits[:, s + 1] = bits[:, s] + tables[s].lengths[idx[s]]
    return idx, sse, bits


def _depth_masks(cfg: Config, jl: np.ndarray, jc: np.ndarray):
    lmax = cfg.max_depth or cfg.luma_stages
    jl[:, lmax + 1:] = np.inf
    if cfg.fixed_depth:
        jl[:, :lmax] = np.inf
        jc[:, :cfg.chroma_stages] = np.inf


def decide_frame(model: Model, tables: Tables, cfg: Config, lam: float, x, xc, pred, mv_me, intra_frame):
    L, Lc = cfg.luma_stages, cfg.chroma_stages
    li, li_sse, li_bits = rvq_sweep(model.luma_intra, x, tables.li)
    ci, ci_sse, ci_bits = rvq_sweep(model.chroma_intra, xc, tables.ci)
    jli, jci = li_sse + lam * li_bits, ci_sse + lam * ci_bits
    _depth_masks(cfg, jli, jci)
    if intra_frame:
        mode = tables.mode_i.lengths.reshape(L + 1, Lc + 1).astype(np.float32)
        j = jli[:, :, None] + jci[:, None, :] + lam * mode[None]
        d, c = np.divmod(np.argmin(j.reshape(NB, -1), axis=1), Lc + 1)
        inter = np.zeros(NB, bool)
        mv = np.zeros((NB, 2), np.int32)
        lidx, cidx = li, ci
    else:
        p, pc = pred.luma(mv_me), pred.chroma(mv_me)
        lp, lp_sse, lp_bits = rvq_sweep(model.luma_inter, x + 128.0 - p, tables.lp)
        cp, cp_sse, cp_bits = rvq_sweep(model.chroma_inter, xc + 128.0 - pc, tables.cp)
        jlp, jcp = lp_sse + lam * lp_bits, cp_sse + lam * cp_bits
        _depth_masks(cfg, jlp, jcp)
        mode = tables.mode_p.lengths[NBX:].reshape(3, L + 1, Lc + 1).astype(np.float32)
        left = mv_predictor(np.ones(NB, bool), mv_me)
        same = np.all(mv_me == left, axis=1)
        mvd_bits = np.where(same, 0.0, tables.mvd.lengths[mvd_symbol(mv_me - left, cfg.radius)])
        inter_mode = np.where(same[:, None, None], mode[1][None], mode[2][None]).copy()
        inter_mode[same, 0, 0] = tables.skip_bits
        j_intra = jli[:, :, None] + jci[:, None, :] + lam * mode[0][None]
        j_inter = jlp[:, :, None] + jcp[:, None, :] + lam * (inter_mode + mvd_bits[:, None, None])
        best = np.argmin(np.concatenate([j_intra.reshape(NB, -1), j_inter.reshape(NB, -1)], axis=1), axis=1)
        inter = best >= (L + 1) * (Lc + 1)
        d, c = np.divmod(best % ((L + 1) * (Lc + 1)), Lc + 1)
        mv = np.where(inter[:, None], mv_me, 0).astype(np.int32)
        lidx = np.where(inter[None], lp, li)
        cidx = np.where(inter[None], cp, ci)
    lidx = np.where(np.arange(L)[:, None] < d[None], lidx, 0).astype(np.int32)
    cidx = np.where(np.arange(Lc)[:, None] < c[None], cidx, 0).astype(np.int32)
    return FrameCode(intra_frame, inter, mv, d.astype(np.int32), c.astype(np.int32), lidx, cidx)


def _to_plane(v: np.ndarray, b: int, h: int, w: int) -> np.ndarray:
    x = v.reshape(h // b, w // b, b, b).transpose(0, 2, 1, 3).reshape(h, w)
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def reconstruct(model: Model, pred: Predictor | None, inter, mv, d, c, lidx, cidx):
    yv = np.full((NB, B * B), 128.0, np.float32)
    cv = np.full((NB, 2 * (B // 2) ** 2), 128.0, np.float32)
    if inter.any():
        which = np.flatnonzero(inter)
        yv[which] = pred.luma(mv[which], which)
        cv[which] = pred.chroma(mv[which], which)
    for vec, depth, idx, intra_c, inter_c in ((yv, d, lidx, model.luma_intra, model.luma_inter),
                                              (cv, c, cidx, model.chroma_intra, model.chroma_inter)):
        for s in range(len(idx)):
            m = depth > s
            if not m.any():
                break
            mi, mp = m & ~inter, m & inter
            vec[mi] += intra_c.codebooks[s][idx[s][mi]]
            vec[mp] += inter_c.codebooks[s][idx[s][mp]]
    q = (B // 2) ** 2
    return (_to_plane(yv, B, H, W), _to_plane(cv[:, :q], B // 2, H // 2, W // 2),
            _to_plane(cv[:, q:], B // 2, H // 2, W // 2))


@dataclass
class Packet:
    frame: int
    layer: int
    group: int
    first: int
    n_slices: int
    payload: bytes

    @property
    def size(self) -> int:
        return PKT_HEADER.size + len(self.payload)

    def to_bytes(self) -> bytes:
        return PKT_HEADER.pack(self.frame, self.layer, self.first, self.n_slices) + self.payload


def slice_events(fc: FrameCode, types: np.ndarray, cfg: Config) -> list[list[int]]:
    L, Lc = cfg.luma_stages, cfg.chroma_stages
    if fc.intra_frame:
        sym = (fc.d * (Lc + 1) + fc.c).reshape(NBY, NBX)
        return [row.tolist() for row in sym]
    sym = (NBX + (types * (L + 1) + fc.d) * (Lc + 1) + fc.c).reshape(NBY, NBX).tolist()
    skip = ((types == 1) & (fc.d == 0) & (fc.c == 0)).reshape(NBY, NBX).tolist()
    out = []
    for row_sym, row_skip in zip(sym, skip):
        ev, i = [], 0
        while i < NBX:
            if row_skip[i]:
                j = i
                while j < NBX and row_skip[j]:
                    j += 1
                ev.append(j - i - 1)
                i = j
            else:
                ev.append(row_sym[i])
                i += 1
        out.append(ev)
    return out


def _stage_streams(fc: FrameCode, tables: Tables, s: int, lo: int, hi: int, cfg: Config):
    inter = fc.inter[lo:hi]
    parts = []
    srcs = [(fc.d, fc.lidx, tables.lp, tables.li)]
    if s < cfg.chroma_stages:
        srcs.append((fc.c, fc.cidx, tables.cp, tables.ci))
    for depth, idx, t_inter, t_intra in srcs:
        m = depth[lo:hi] > s
        for sel, tab in ((m & inter, t_inter[s]), (m & ~inter, t_intra[s])):
            sym = idx[s, lo:hi][sel]
            parts.append((tab.codes[sym], tab.lengths[sym]))
    return parts


def frame_symbol_stats(fc: FrameCode, cfg: Config) -> dict:
    types, explicit, mvd = block_types(fc, cfg.radius)
    ev = np.concatenate([np.asarray(e, np.int64) for e in slice_events(fc, types, cfg)])
    out = {"mode_i" if fc.intra_frame else "mode_p": ev, "mvd": mvd[explicit],
           "skip_blocks": 0 if fc.intra_frame else int(((types == 1) & (fc.d == 0) & (fc.c == 0)).sum())}
    for name, depth, idx, want_inter in (("li", fc.d, fc.lidx, False), ("lp", fc.d, fc.lidx, True),
                                         ("ci", fc.c, fc.cidx, False), ("cp", fc.c, fc.cidx, True)):
        sel = fc.inter == want_inter
        out[name] = [idx[s][(depth > s) & sel] for s in range(len(idx))]
    return out


def packetize_frame(t: int, fc: FrameCode, tables: Tables, cfg: Config) -> list[Packet]:
    types, explicit, mvd = block_types(fc, cfg.radius)
    events = slice_events(fc, types, cfg)
    mode_tab = tables.mode_i if fc.intra_frame else tables.mode_p
    nl = cfg.n_layers

    bits = np.zeros((nl, NBY))
    bits[0] += [int(mode_tab.lengths[e].sum()) for e in events]
    mvd_len = np.where(explicit, tables.mvd.lengths[mvd], 0)
    bits[0] += mvd_len.reshape(NBY, NBX).sum(1)
    for s in range(cfg.luma_stages):
        lay = cfg.layer_of_stage[s]
        for depth, idx, ti, tp, ok in ((fc.d, fc.lidx, tables.li, tables.lp, True),
                                       (fc.c, fc.cidx, tables.ci, tables.cp, s < cfg.chroma_stages)):
            if not ok:
                continue
            ln = np.where(fc.inter, tp[s].lengths[idx[s]], ti[s].lengths[idx[s]])
            bits[lay] += np.where(depth > s, ln, 0).reshape(NBY, NBX).sum(1)

    budget = 8 * (cfg.mtu - PKT_HEADER.size)
    groups, start = [], 0
    while start < NBY:
        end = start + 1
        while (end < NBY and end - start < cfg.max_rows
               and np.all(np.ceil(bits[:, start:end + 1].sum(1) / 8) * 8 <= budget)):
            end += 1
        groups.append((start, end))
        start = end

    packets = []
    for layer in range(nl):
        for g, (r0, r1) in enumerate(groups):
            lo, hi = r0 * NBX, r1 * NBX
            parts = []
            if layer == 0:
                for r in range(r0, r1):
                    e = np.asarray(events[r], np.int64)
                    parts.append((mode_tab.codes[e], mode_tab.lengths[e]))
                sym = mvd[lo:hi][explicit[lo:hi]]
                parts.append((tables.mvd.codes[sym], tables.mvd.lengths[sym]))
            for s in cfg.stages_of_layer(layer):
                parts += _stage_streams(fc, tables, s, lo, hi, cfg)
            codes = np.concatenate([p[0] for p in parts]) if parts else np.zeros(0, np.int64)
            lens = np.concatenate([p[1] for p in parts]) if parts else np.zeros(0, np.int64)
            if layer > 0 and len(codes) == 0:
                continue
            packets.append(Packet(t, layer, g, r0, r1 - r0, pack_codes(codes, lens)))
    return packets


@dataclass
class ParsedFrame:
    fc: FrameCode
    group_of_block: np.ndarray
    groups: list = field(default_factory=list)
    has_layer: np.ndarray = None


def _parse_group_layer0(pkt: Packet, fc: FrameCode, tables: Tables, cfg: Config):
    L, Lc = cfg.luma_stages, cfg.chroma_stages
    rd = BitReader(pkt.payload)
    lo, hi = pkt.first * NBX, (pkt.first + pkt.n_slices) * NBX
    types = np.zeros(hi - lo, np.int64)
    mode_tab = tables.mode_i if fc.intra_frame else tables.mode_p
    pos = 0
    for _ in range(pkt.n_slices):
        covered = [0]

        def more(sym):
            covered[0] += sym + 1 if (not fc.intra_frame and sym < NBX) else 1
            if covered[0] > NBX:
                raise ValueError("skip run crosses the slice end")
            return covered[0] < NBX

        for sym in rd.read_while(mode_tab, more):
            if fc.intra_frame:
                d, c = divmod(sym, Lc + 1)
                fc.d[lo + pos], fc.c[lo + pos] = d, c
                pos += 1
            elif sym < NBX:
                types[pos:pos + sym + 1] = 1
                fc.inter[lo + pos:lo + pos + sym + 1] = True
                fc.d[lo + pos:lo + pos + sym + 1] = 0
                fc.c[lo + pos:lo + pos + sym + 1] = 0
                pos += sym + 1
            else:
                v, c = divmod(sym - NBX, Lc + 1)
                ty, d = divmod(v, L + 1)
                types[pos], fc.inter[lo + pos], fc.d[lo + pos], fc.c[lo + pos] = ty, ty > 0, d, c
                pos += 1
    explicit = types == 2
    mvd = np.zeros((hi - lo, 2), np.int32)
    mvd[explicit] = mvd_from_symbol(rd.read(tables.mvd, int(explicit.sum())), cfg.radius)
    inter = fc.inter[lo:hi].tolist()
    mvd_l = mvd.tolist()
    mv = np.zeros((hi - lo, 2), np.int32)
    for i in range(hi - lo):
        if inter[i]:
            py, px = (mv[i - 1] if (i % NBX and inter[i - 1]) else (0, 0))
            mv[i] = (py + mvd_l[i][0], px + mvd_l[i][1])
    fc.mv[lo:hi] = mv
    _parse_stages(rd, fc, tables, cfg, cfg.stages_of_layer(0), lo, hi)


def _parse_stages(rd: BitReader, fc: FrameCode, tables: Tables, cfg: Config, stages, lo, hi):
    inter = fc.inter[lo:hi]
    for s in stages:
        srcs = [(fc.d, fc.lidx, tables.lp, tables.li)]
        if s < cfg.chroma_stages:
            srcs.append((fc.c, fc.cidx, tables.cp, tables.ci))
        for depth, idx, t_inter, t_intra in srcs:
            m = depth[lo:hi] > s
            for sel, tab in ((m & inter, t_inter[s]), (m & ~inter, t_intra[s])):
                where = lo + np.flatnonzero(sel)
                idx[s, where] = rd.read(tab, len(where))


def parse_frame(packets: list[Packet], intra_frame: bool, tables: Tables, cfg: Config) -> ParsedFrame:
    L, Lc = cfg.luma_stages, cfg.chroma_stages
    fc = FrameCode(intra_frame, np.zeros(NB, bool), np.zeros((NB, 2), np.int32), np.zeros(NB, np.int32),
                   np.zeros(NB, np.int32), np.zeros((L, NB), np.int32), np.zeros((Lc, NB), np.int32))
    gob = np.full(NB, -1, np.int64)
    base = {p.first: p for p in packets if p.layer == 0}
    groups = sorted((p.first, p.n_slices) for p in base.values())
    gid = {first: g for g, (first, _) in enumerate(groups)}
    has = np.zeros((len(groups), cfg.n_layers), bool)
    for first, n in groups:
        _parse_group_layer0(base[first], fc, tables, cfg)
        gob[first * NBX:(first + n) * NBX] = gid[first]
        has[gid[first], 0] = True
    for p in sorted((p for p in packets if p.layer > 0 and p.first in gid), key=lambda p: p.layer):
        lo, hi = p.first * NBX, (p.first + p.n_slices) * NBX
        _parse_stages(BitReader(p.payload), fc, tables, cfg, cfg.stages_of_layer(p.layer), lo, hi)
        has[gid[p.first], p.layer] = True
    return ParsedFrame(fc, gob, groups, has)


def motion_field(video, cfg: Config) -> np.ndarray:
    mvs = np.zeros((video.n_frames, NB, 2), np.int32)
    for t in range(1, video.n_frames):
        mvs[t] = estimate_motion(video.y[t], video.y[t - 1], B, cfg.radius, cfg.me_lambda)
    return mvs


@dataclass
class Encoded:
    packets: list
    frames: list
    y: np.ndarray
    cb: np.ndarray
    cr: np.ndarray
    seconds: float

    @property
    def stream_bytes(self) -> int:
        return SEQ_HEADER_BYTES + sum(p.size for p in self.packets)


def encode_sequence(video, model: Model, tables: Tables, cfg: Config, lam: float, mvs: np.ndarray,
                    packetize: bool = True) -> Encoded:
    t0 = time.perf_counter()
    T = video.n_frames
    ry, rcb, rcr = np.empty_like(video.y), np.empty_like(video.cb), np.empty_like(video.cr)
    packets, frames, pred = [], [], None
    for t in range(T):
        intra = t % cfg.gop == 0
        x = frames_to_blocks(video.y[t:t + 1])
        xc = chroma_to_blocks(video.cb[t:t + 1], video.cr[t:t + 1])
        fc = decide_frame(model, tables, cfg, lam, x, xc, pred, mvs[t], intra)
        ry[t], rcb[t], rcr[t] = reconstruct(model, pred, fc.inter, fc.mv, fc.d, fc.c, fc.lidx, fc.cidx)
        pred = Predictor(ry[t], rcb[t], rcr[t], cfg.radius)
        frames.append(fc)
        if packetize:
            packets += packetize_frame(t, fc, tables, cfg)
    return Encoded(packets, frames, ry, rcb, rcr, time.perf_counter() - t0)


class KalmanMV:
    def __init__(self, n: int, q: float = 0.5, r: float = 1.0):
        self.m = np.zeros((n, 2))
        self.p = np.full(n, 4.0)
        self.q, self.r = q, r

    def predict(self) -> np.ndarray:
        self.p += self.q
        return np.rint(self.m).astype(np.int32)

    def update(self, mask: np.ndarray, z: np.ndarray) -> None:
        k = self.p[mask] / (self.p[mask] + self.r)
        self.m[mask] += k[:, None] * (z[mask] - self.m[mask])
        self.p[mask] *= 1 - k


def spatial_mvs(valid: np.ndarray, mv: np.ndarray):
    v = valid.reshape(NBY, NBX)
    f = mv.reshape(NBY, NBX, 2).astype(np.float64)
    above, has_a = np.zeros((NBY, NBX, 2)), np.zeros((NBY, NBX), bool)
    below, has_b = np.zeros((NBY, NBX, 2)), np.zeros((NBY, NBX), bool)
    for r in range(1, NBY):
        take = v[r - 1]
        above[r] = np.where(take[:, None], f[r - 1], above[r - 1])
        has_a[r] = take | has_a[r - 1]
    for r in range(NBY - 2, -1, -1):
        take = v[r + 1]
        below[r] = np.where(take[:, None], f[r + 1], below[r + 1])
        has_b[r] = take | has_b[r + 1]
    n = has_a.astype(float) + has_b
    s = above * has_a[..., None] + below * has_b[..., None]
    out = np.rint(s / np.maximum(n, 1)[..., None]).astype(np.int32)
    return out.reshape(NB, 2), (n > 0).ravel()


CONCEALMENT = ("copy", "spatial", "kalman", "hybrid")


class StreamDecoder:
    """Stateful decoder for one video stream, one frame at a time.

    Holds the reference-frame predictor and the Kalman motion tracker across
    calls so a live receiver can decode frames as they arrive. `decode_sequence`
    is a thin loop over this class; both share the exact decode path.
    """

    def __init__(self, model: Model, cfg: Config, conceal: str = "hybrid"):
        self.model, self.cfg, self.conceal = model, cfg, conceal
        gray = (np.full((H, W), 128, np.uint8), np.full((H // 2, W // 2), 128, np.uint8),
                np.full((H // 2, W // 2), 128, np.uint8))
        self.pred = Predictor(gray[0], gray[1], gray[2], cfg.radius)
        self.tracker = KalmanMV(NB)
        self.stage_layer = cfg.layer_of_stage
        self.lost_blocks = 0

    def decode_frame(self, pf: ParsedFrame, received_row=None):
        cfg = self.cfg
        fc = pf.fc
        ok = pf.has_layer if received_row is None else (received_row | ~pf.has_layer)
        n_layers_ok = np.where(ok.all(1), cfg.n_layers, np.argmin(ok, axis=1))
        stages_ok = np.array([int(np.sum(self.stage_layer < n)) for n in n_layers_ok] + [0])
        gob = pf.group_of_block
        lost = (gob < 0) | (n_layers_ok[gob] == 0) if len(n_layers_ok) else np.ones(NB, bool)
        avail = stages_ok[np.where(gob < 0, -1, gob)]
        d, c = np.minimum(fc.d, avail), np.minimum(fc.c, avail)
        inter, mv = fc.inter.copy(), fc.mv.copy()
        kal = self.tracker.predict()
        if lost.any():
            self.lost_blocks += int(lost.sum())
            if self.conceal == "copy":
                cmv = np.zeros((NB, 2), np.int32)
            elif self.conceal == "kalman":
                cmv = kal
            else:
                smv, found = spatial_mvs(~lost & fc.inter, fc.mv)
                cmv = smv if self.conceal == "spatial" else np.where(found[:, None], smv, kal)
            inter[lost], mv[lost], d[lost], c[lost] = True, cmv[lost], 0, 0
        y, cb, cr = reconstruct(self.model, self.pred, inter, mv, d, c, fc.lidx, fc.cidx)
        self.tracker.update(~lost & fc.inter, fc.mv.astype(np.float64))
        self.pred = Predictor(y, cb, cr, cfg.radius)
        return y, cb, cr, lost


def decode_sequence(parsed: list[ParsedFrame], received: list[np.ndarray] | None, model: Model, cfg: Config,
                    conceal: str = "hybrid"):
    T = len(parsed)
    ys = np.empty((T, H, W), np.uint8)
    cbs, crs = np.empty((T, H // 2, W // 2), np.uint8), np.empty((T, H // 2, W // 2), np.uint8)
    dec = StreamDecoder(model, cfg, conceal)
    for t, pf in enumerate(parsed):
        ys[t], cbs[t], crs[t], _ = dec.decode_frame(pf, None if received is None else received[t])
    return ys, cbs, crs, dec.lost_blocks / (T * NB)


def parse_sequence(packets: list[Packet], n_frames: int, tables: Tables, cfg: Config) -> list[ParsedFrame]:
    by_frame = [[] for _ in range(n_frames)]
    for p in packets:
        by_frame[p.frame].append(p)
    return [parse_frame(by_frame[t], t % cfg.gop == 0, tables, cfg) for t in range(n_frames)]


def packet_slots(parsed: list[ParsedFrame], packets: list[Packet]) -> list[tuple[int, int, int]]:
    out = []
    for p in packets:
        groups = parsed[p.frame].groups
        out.append((p.frame, [g for g, (f, _) in enumerate(groups) if f == p.first][0], p.layer))
    return out


def received_arrays(parsed: list[ParsedFrame], slots, delivered: np.ndarray) -> list[np.ndarray]:
    rec = [np.zeros_like(pf.has_layer) for pf in parsed]
    for (t, g, layer), ok in zip(slots, delivered):
        if ok:
            rec[t][g, layer] = True
    return rec


def training_vectors(videos, cfg: Config, stride: int = 2, min_energy: float = 4.0, mv_fields=None):
    xi, ci, xr, cr = [], [], [], []
    for n, v in enumerate(videos):
        xi.append(frames_to_blocks(v.y[::stride]))
        ci.append(chroma_to_blocks(v.cb[::stride], v.cr[::stride]))
        for t in range(1, v.n_frames, stride):
            mv = (mv_fields[n][t] if mv_fields is not None
                  else estimate_motion(v.y[t], v.y[t - 1], B, cfg.radius, cfg.me_lambda))
            p = Predictor(v.y[t - 1], v.cb[t - 1], v.cr[t - 1], cfg.radius)
            x = frames_to_blocks(v.y[t:t + 1]) + 128.0 - p.luma(mv)
            xc = chroma_to_blocks(v.cb[t:t + 1], v.cr[t:t + 1]) + 128.0 - p.chroma(mv)
            keep = np.mean(x ** 2, axis=1) > min_energy
            xr.append(x[keep])
            cr.append(xc[keep])
    return (np.concatenate(xi), np.concatenate(ci), np.concatenate(xr).astype(np.float32),
            np.concatenate(cr).astype(np.float32))


def train_model(videos, cfg: Config, seed: int = 0, mv_fields=None) -> Model:
    xi, ci, xr, cr = training_vectors(videos, cfg, mv_fields=mv_fields)
    log.info("final-codec training vectors: intra %d, chroma %d, inter residual %d", len(xi), len(ci), len(xr))
    k, L, Lc = cfg.k, cfg.luma_stages, cfg.chroma_stages
    parts = {}
    for name, x, n_st, blk in (("luma_intra", xi, L, 8), ("chroma_intra", ci, Lc, 4),
                               ("luma_inter", xr, L, 8), ("chroma_inter", cr, Lc, 4)):
        log.info("training %s: K=%d, %d stages, dim %d", name, k, n_st, x.shape[1])
        parts[name] = RVQCodec.train(x, k, n_st, seed=seed, int8=True, block=blk)
    return Model(parts["luma_intra"], parts["luma_inter"], parts["chroma_intra"], parts["chroma_inter"])


def merge_stats(stats: list[dict]) -> dict:
    out = {}
    for key in ("mode_i", "mode_p", "mvd"):
        arrs = [s[key] for s in stats if key in s]
        out[key] = np.concatenate(arrs) if arrs else np.zeros(0, np.int64)
    out["skip_blocks"] = sum(s["skip_blocks"] for s in stats)
    for key in Tables.STAGED:
        n_st = len(stats[0][key])
        out[key] = [np.concatenate([s[key][i] for s in stats]) for i in range(n_st)]
    return out


def fit_tables(model: Model, cfg: Config, videos, lam: float, mv_fields, passes: int = 2) -> Tables:
    tables = Tables.fit(cfg)
    for _ in range(passes):
        stats = []
        for v, mvs in zip(videos, mv_fields):
            enc = encode_sequence(v, model, tables, cfg, lam, mvs, packetize=False)
            stats += [frame_symbol_stats(fc, cfg) for fc in enc.frames]
        tables = Tables.fit(cfg, merge_stats(stats))
    return tables
