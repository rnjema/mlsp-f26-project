from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from . import codec as C
from .baselines import mjpeg
from .data import SPLITS, load_sequence, split_of
from .metrics import psnr_y, ssim_y

log = logging.getLogger("experiments")
ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
CACHE = ROOT / "cache"

VARIANTS = {
    "main": {},
    "intra-only": {"gop": 1},
    "gop10": {"gop": 10},
    "gop300": {"gop": 300},
    "L1": {"max_depth": 1},
    "L2": {"max_depth": 2},
    "L4": {"max_depth": 4},
    "fixed-depth": {"fixed_depth": True},
}


def config_for(k: int, variant: str) -> C.Config:
    return replace(C.Config(k=k), **VARIANTS[variant])


def _tag(cfg: C.Config) -> str:
    return hashlib.sha1(json.dumps(asdict(cfg), sort_keys=True, default=str).encode()).hexdigest()[:10]


def motion_cached(video, cfg: C.Config) -> np.ndarray:
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"mv_{video.name}_r{cfg.radius}_l{cfg.me_lambda:g}.npy"
    if path.exists():
        mvs = np.load(path)
        if len(mvs) >= video.n_frames:
            return mvs[:video.n_frames]
    full = load_sequence(video.name)
    mvs = C.motion_field(full, cfg)
    np.save(path, mvs)
    return mvs[:video.n_frames]


def model_prefix(k: int) -> Path:
    return MODELS / f"final_k{k}"


def get_model(k: int, retrain: bool = False, seed: int = 0) -> C.Model:
    prefix = model_prefix(k)
    if not retrain and Path(f"{prefix}_luma_intra.npz").exists() and Path(f"{prefix}_chroma_inter.npz").exists():
        return C.Model.load(prefix)
    t0 = time.perf_counter()
    cfg = C.Config(k=k)
    vids = [load_sequence(n) for n in SPLITS["train"]]
    model = C.train_model(vids, cfg, seed=seed, mv_fields=[motion_cached(v, cfg) for v in vids])
    MODELS.mkdir(exist_ok=True)
    model.save(prefix)
    log.info("trained final model K=%d in %.0fs (codebooks %.1f KB as int8)", k, time.perf_counter() - t0,
             model.codebook_bytes() / 1024)
    return model


def tables_path(cfg: C.Config, lam: float) -> Path:
    return MODELS / "tables" / f"tables_k{cfg.k}_{_tag(cfg)}_lam{lam:g}.npz"


def get_tables(model: C.Model, cfg: C.Config, lam: float, table_frames: int) -> C.Tables:
    path = tables_path(cfg, lam)
    if path.exists():
        return C.Tables.load(path)
    vids = [load_sequence(n, max_frames=table_frames) for n in SPLITS["train"]]
    t0 = time.perf_counter()
    tables = C.fit_tables(model, cfg, vids, lam, [motion_cached(v, cfg) for v in vids])
    path.parent.mkdir(parents=True, exist_ok=True)
    tables.save(path)
    log.info("fitted tables K=%d lam=%g %s in %.0fs", cfg.k, lam, _tag(cfg), time.perf_counter() - t0)
    return tables


def quality(video, y, cb, cr, ssim_stride: int = 1) -> dict:
    py, pu, pv = psnr_y(video.y, y), psnr_y(video.cb, cb), psnr_y(video.cr, cr)
    return dict(psnr_y=py, psnr_u=pu, psnr_v=pv, psnr_yuv=(6 * py + pu + pv) / 8,
                ssim_y=ssim_y(video.y[::ssim_stride], y[::ssim_stride]))


def rate_fields(video, stream_bytes: int, model_bytes: int) -> dict:
    n_pix = video.y.size
    return dict(stream_bytes=stream_bytes, model_bytes=model_bytes,
                bpp=8 * (stream_bytes + model_bytes) / n_pix, bpp_stream=8 * stream_bytes / n_pix,
                kbps=8 * stream_bytes * video.fps / video.n_frames / 1000)


def _init_worker():
    os.environ["OMP_NUM_THREADS"] = "1"
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:  # noqa: BLE001
        pass
    logging.basicConfig(level=logging.WARNING)


def rd_task(task: dict) -> dict:
    video = load_sequence(task["seq"], max_frames=task.get("max_frames"))
    if task["codec"] == "MJPEG":
        y, cb, cr, n_bytes, te, td = mjpeg(video, task["q"])
        row = dict(sequence=video.name, split=split_of(video.name), codec="MJPEG", variant="mjpeg", K=0,
                   lam=task["q"], frames=video.n_frames, **rate_fields(video, n_bytes, 0),
                   **quality(video, y, cb, cr), enc_fps=video.n_frames / te, dec_fps=video.n_frames / td)
        return row
    cfg = config_for(task["k"], task["variant"])
    model = C.Model.load(model_prefix(task["k"]))
    tables = C.Tables.load(tables_path(cfg, task["lam"]))
    mvs = motion_cached(video, cfg)
    enc = C.encode_sequence(video, model, tables, cfg, task["lam"], mvs)
    t0 = time.perf_counter()
    parsed = C.parse_sequence(enc.packets, video.n_frames, tables, cfg)
    y, cb, cr, _ = C.decode_sequence(parsed, None, model, cfg)
    t_dec = time.perf_counter() - t0
    if not (np.array_equal(y, enc.y) and np.array_equal(cb, enc.cb) and np.array_equal(cr, enc.cr)):
        raise RuntimeError(f"{video.name} {task}: decoder does not match encoder")
    frames = enc.frames
    p_frames = [f for f in frames if not f.intra_frame] or frames
    layer_bytes = np.bincount([p.layer for p in enc.packets], weights=[p.size for p in enc.packets],
                              minlength=cfg.n_layers)
    model_bytes = model.codebook_bytes() + tables.table_bytes()
    row = dict(sequence=video.name, split=split_of(video.name), codec="RVQ-hybrid", variant=task["variant"],
               K=cfg.k, lam=task["lam"], frames=video.n_frames, **rate_fields(video, enc.stream_bytes, model_bytes),
               **quality(video, y, cb, cr), enc_fps=video.n_frames / enc.seconds, dec_fps=video.n_frames / t_dec,
               packets=len(enc.packets),
               inter_frac=float(np.mean([f.inter.mean() for f in p_frames])),
               skip_frac=float(np.mean([(f.inter & (f.d == 0) & (f.c == 0)).mean() for f in p_frames])),
               mean_luma_stages=float(np.mean([f.d.mean() for f in frames])),
               mean_chroma_stages=float(np.mean([f.c.mean() for f in frames])))
    for layer, b in enumerate(layer_bytes):
        row[f"layer{layer}_share"] = float(b / layer_bytes.sum())
    return row


def run_pool(fn, tasks, workers: int):
    if workers <= 1:
        _init_worker()
        return [fn(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        return list(ex.map(fn, tasks))


def tables_task(task: dict) -> str:
    cfg = config_for(task["k"], task["variant"])
    get_tables(C.Model.load(model_prefix(task["k"])), cfg, task["lam"], task["table_frames"])
    return f"K={task['k']} {task['variant']} lam={task['lam']:g}"


FEC_GROUP = 6
_STREAM_CACHE: dict = {}


def _stream(seq, k, variant, lam, max_frames):
    key = (seq, k, variant, lam, max_frames)
    if key not in _STREAM_CACHE:
        video = load_sequence(seq, max_frames=max_frames)
        cfg = config_for(k, variant)
        model = C.Model.load(model_prefix(k))
        tables = C.Tables.load(tables_path(cfg, lam))
        enc = C.encode_sequence(video, model, tables, cfg, lam, motion_cached(video, cfg))
        parsed = C.parse_sequence(enc.packets, video.n_frames, tables, cfg)
        slots = C.packet_slots(parsed, enc.packets)
        _STREAM_CACHE.clear()
        _STREAM_CACHE[key] = (video, cfg, model, tables, enc, parsed, slots, {})
    return _STREAM_CACHE[key]


def fec_scheme(name: str, packets, cfg: C.Config, cache: dict):
    from . import network as N
    if name in cache:
        return cache[name]
    data = sum(p.size for p in packets)
    if name == "none":
        scheme = {}
    elif name == "equal":
        scheme = {layer: FEC_GROUP for layer in range(cfg.n_layers)}
    elif name == "uep":
        target = N.tx_bytes(packets, N.build_transmission(packets, fec_scheme("equal", packets, cfg, cache)[0])) - data
        best = min(range(1, 4 * FEC_GROUP), key=lambda g: abs(
            N.tx_bytes(packets, N.build_transmission(packets, {0: g})) - data - target))
        scheme = {0: best}
    else:
        raise ValueError(name)
    tx = N.build_transmission(packets, scheme)
    cache[name] = (scheme, tx)
    return cache[name]


def loss_task(task: dict) -> dict:
    from . import network as N
    video, cfg, model, tables, enc, parsed, slots, fec_cache = _stream(
        task["seq"], task["k"], task["variant"], task["lam"], task.get("max_frames"))
    scheme, tx = fec_scheme(task["fec"], enc.packets, cfg, fec_cache)
    seed = int(hashlib.sha1(repr((task["seq"], task["variant"], task["channel"], task["loss"], task["trial"],
                                  task["fec"])).encode()).hexdigest()[:8], 16)
    delivered_tx = N.channel(len(tx), task["loss"] / 100, task["channel"], np.random.default_rng(seed))
    ok = N.deliver(enc.packets, tx, delivered_tx, verify=task["trial"] == 0)
    received = C.received_arrays(parsed, slots, ok)
    y, cb, cr, lost_frac = C.decode_sequence(parsed, received, model, cfg, task["conceal"])
    total = C.SEQ_HEADER_BYTES + N.tx_bytes(enc.packets, tx)
    q = quality(video, y, cb, cr, ssim_stride=5)
    return dict(sequence=video.name, variant=task["variant"], K=cfg.k, lam=task["lam"], channel=task["channel"],
                loss=task["loss"], conceal=task["conceal"], fec=task["fec"],
                fec_groups=json.dumps(scheme), trial=task["trial"],
                kbps=8 * total * video.fps / video.n_frames / 1000,
                overhead=total / enc.stream_bytes - 1,
                tx_lost=float(1 - delivered_tx.mean()), data_lost=float(1 - ok.mean()),
                blocks_concealed=lost_frac, **q)


def loss_tasks(seqs, k, lam, rates, trials, max_frames=None):
    tasks = []
    base = dict(k=k, lam=lam, max_frames=max_frames)

    def add(**kw):
        n = 1 if kw["loss"] == 0 else trials
        tasks.extend({**base, **kw, "trial": i} for i in range(n))

    for seq in seqs:
        for loss in rates:
            for channel in ("bernoulli", "gilbert"):
                for conceal in C.CONCEALMENT:
                    add(seq=seq, variant="main", channel=channel, loss=loss, conceal=conceal, fec="none")
                for fec in ("equal", "uep"):
                    add(seq=seq, variant="main", channel=channel, loss=loss, conceal="hybrid", fec=fec)
            for variant in ("gop10", "intra-only"):
                add(seq=seq, variant=variant, channel="bernoulli", loss=loss, conceal="hybrid", fec="none")
    tasks.sort(key=lambda t: (t["seq"], t["variant"]))
    return tasks
