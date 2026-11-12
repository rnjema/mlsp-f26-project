"""Entry point for all experiments.

    python main.py                 # = all: train -> validate -> test -> report
    python main.py train           # fit codebooks + Huffman tables on the train split
    python main.py validate        # sweeps on the validation split, select RVQ K
    python main.py test            # frozen configurations, evaluated once on the test split
    python main.py report          # plots + results/summary.md from the CSVs
    python main.py all --max-frames 10 --repeats 1   # quick smoke run

Protocol (proposal Sec. IV): models are fitted on train sequences only;
validation selects K; the frozen configurations get one test evaluation.
Mid-term covers protocol stages (1) identity round trip, (2) VQ K sweep,
(3) RVQ L and K sweeps, (4) serialized rates. Later stages (inter coding,
loss, parity) should be added here as new stages.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from bitstream import pack, read_stream, unpack
from blocks import blocks_to_frames, frames_to_blocks
from data import SPLITS, download, load_sequence, split_of
from huffman import HuffmanTable, load_tables, save_tables
from metrics import bd_quality, bd_rate, psnr_y, shared_range, ssim_y
from plots import plot_rd, plot_throughput
from vq import RVQCodec

log = logging.getLogger("main")
ROOT = Path(__file__).resolve().parent
STAGES = ["all", "train", "validate", "test", "report"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", nargs="?", default="all", choices=STAGES)
    p.add_argument("--vq-ks", nargs="+", type=int, default=[16, 64, 256, 1024], help="VQ baseline K sweep")
    p.add_argument("--rvq-ks", nargs="+", type=int, default=[16, 64, 256], help="RVQ K candidates")
    p.add_argument("--rvq-ref-k", type=int, default=256, help="reference K for selecting RVQ K")
    p.add_argument("--rvq-stages", type=int, default=6, help="max RVQ stages L (every prefix is evaluated)")
    p.add_argument("--train-stride", type=int, default=2,
                   help="use every n-th training frame (consecutive frames are near-duplicates)")
    p.add_argument("--max-frames", type=int, default=None, help="limit frames per sequence (smoke runs)")
    p.add_argument("--repeats", type=int, default=3, help="timing runs per configuration (median)")
    p.add_argument("--models-dir", type=Path, default=ROOT / "models")
    p.add_argument("--out-dir", type=Path, default=ROOT / "results")
    p.add_argument("--retrain", action="store_true", help="ignore cached models")
    p.add_argument("--keep-streams", action="store_true", help="keep .rvq files in results/streams")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


# --- models ----------------------------------------------------------------------
def model_specs(args):
    """(name, K, L) of every model the experiments need."""
    specs = [(f"vq_k{k}", k, 1) for k in args.vq_ks]
    specs += [(f"rvq_k{k}_l{args.rvq_stages}", k, args.rvq_stages) for k in args.rvq_ks]
    return specs


class Models:
    """Loads cached models from models/ or trains them on the train split."""

    def __init__(self, args):
        self.args = args
        self._x = None

    def training_vectors(self):
        if self._x is None:
            xs = [frames_to_blocks(load_sequence(n).y[::self.args.train_stride]) for n in SPLITS["train"]]
            self._x = np.concatenate(xs)
            log.info("training vectors: %d x %d", *self._x.shape)
        return self._x

    def get(self, name, k, n_stages):
        a = self.args
        codec_path, table_path = a.models_dir / f"{name}.npz", a.models_dir / f"{name}_huffman.npz"
        if codec_path.exists() and table_path.exists() and not a.retrain:
            codec = RVQCodec.load(codec_path)
            if codec.sizes == [k] * n_stages:
                return codec, load_tables(table_path)
        x = self.training_vectors()
        log.info("training %s (K=%d, L=%d)", name, k, n_stages)
        t0 = time.perf_counter()
        codec = RVQCodec.train(x, k, n_stages, seed=a.seed)
        idx = codec.quantize(x)
        tables = [HuffmanTable.fit(idx[s], k) for s in range(n_stages)]
        for s, t in enumerate(tables):
            log.info("  stage %d Huffman: %.3f bits/index (fixed-length %d)",
                     s + 1, t.mean_length(idx[s]), int(np.ceil(np.log2(k))))
        a.models_dir.mkdir(parents=True, exist_ok=True)
        codec.save(codec_path)
        save_tables(table_path, tables)
        log.info("trained %s in %.1fs", name, time.perf_counter() - t0)
        return codec, tables


def build_configs(models: Models, args, vq_ks, rvq_ks):
    configs = []
    for k in vq_ks:
        codec, tables = models.get(f"vq_k{k}", k, 1)
        configs.append(dict(method="VQ", K=k, L=1, codec=codec, tables=tables))
    for k in rvq_ks:
        codec, tables = models.get(f"rvq_k{k}_l{args.rvq_stages}", k, args.rvq_stages)
        for n in range(1, args.rvq_stages + 1):  # stage-wise training: the L-stage model is a prefix
            configs.append(dict(method="RVQ", K=k, L=n, codec=codec.prefix(n), tables=tables[:n]))
    return configs


# --- evaluation --------------------------------------------------------------------
def evaluate(video, cfg, stream_path: Path, repeats: int) -> dict:
    codec, tables, y = cfg["codec"], cfg["tables"], video.y
    t = {"quantize": [], "huff_enc": [], "huff_dec": [], "reconstruct": []}
    with threadpool_limits(limits=1):  # single-thread timing, reproducible across machines
        for _ in range(max(1, repeats)):
            t0 = time.perf_counter()
            indices = codec.encode(y)
            t1 = time.perf_counter()
            buf = pack(indices, tables, codec.height, codec.width, codec.block)
            t2 = time.perf_counter()
            back, _ = unpack(buf, tables)
            t3 = time.perf_counter()
            recon = codec.decode(back)
            t4 = time.perf_counter()
            for key, dt in zip(t, (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
                t[key].append(dt)

    # The real file: write, read back, decode, and check it matches the encoder.
    stream_path.write_bytes(buf)
    n_bytes = stream_path.stat().st_size
    from_file, _ = read_stream(stream_path, tables)
    if not (np.array_equal(from_file, indices) and np.array_equal(back, indices)):
        raise RuntimeError(f"{video.name} {cfg['method']} K={cfg['K']} L={cfg['L']}: bitstream mismatch")

    n_frames, n_pix = y.shape[0], y.size
    med = {k: float(np.median(v)) for k, v in t.items()}
    model_bytes = codec.model_bytes() + sum(tb.table_bytes() for tb in tables)
    total_bits = 8 * (n_bytes + model_bytes)  # frozen model counted once per sequence
    ops = codec.ops_per_block()
    return dict(
        sequence=video.name, split=split_of(video.name), method=cfg["method"], K=cfg["K"], L=cfg["L"],
        frames=n_frames, stream_bytes=n_bytes, model_bytes=model_bytes,
        bpp=total_bits / n_pix, bpp_stream=8 * n_bytes / n_pix,
        kbps=total_bits * video.fps / n_frames / 1000,
        psnr_y=psnr_y(y, recon), ssim_y=ssim_y(y, recon),
        enc_fps=n_frames / (med["quantize"] + med["huff_enc"]),
        dec_fps=n_frames / (med["huff_dec"] + med["reconstruct"]),
        quantize_ms_per_frame=1000 * med["quantize"] / n_frames,
        huff_enc_ms_per_frame=1000 * med["huff_enc"] / n_frames,
        huff_dec_ms_per_frame=1000 * med["huff_dec"] / n_frames,
        reconstruct_ms_per_frame=1000 * med["reconstruct"] / n_frames,
        enc_ops_per_block=ops["encode"], dec_ops_per_block=ops["decode"],
        codebook_kb=codec.model_bytes() / 1024,
    )


def run_split(split, configs, args):
    stream_dir = args.out_dir / "streams"
    stream_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for seq in SPLITS[split]:
        video = load_sequence(seq, max_frames=args.max_frames)
        # protocol stage (1): identity round trip through blocking
        if not np.array_equal(blocks_to_frames(frames_to_blocks(video.y), video.y.shape), video.y):
            raise RuntimeError(f"{seq}: block round trip is not exact")
        log.info("%s: identity round trip exact (raw luma 8 bpp)", seq)
        for cfg in configs:
            path = stream_dir / f"{seq}_{cfg['method'].lower()}_k{cfg['K']}_l{cfg['L']}.rvq"
            r = evaluate(video, cfg, path, args.repeats)
            if not args.keep_streams:
                path.unlink()
            rows.append(r)
            log.info("%-13s %-3s K=%-4d L=%d  %.4f bpp (stream %.4f)  PSNR %.2f dB  SSIM %.4f  "
                     "enc %.0f fps  dec %.0f fps", seq, r["method"], r["K"], r["L"], r["bpp"],
                     r["bpp_stream"], r["psnr_y"], r["ssim_y"], r["enc_fps"], r["dec_fps"])
    return rows


# --- CSV ---------------------------------------------------------------------------
def write_rows(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def read_rows(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k not in ("sequence", "split", "method"):
                r[k] = int(v) if v.lstrip("-").isdigit() else float(v)
    return rows


def curve(rows, seq, method, k=None, rate="bpp", quality="psnr_y"):
    pts = sorted((r for r in rows if r["sequence"] == seq and r["method"] == method
                  and (k is None or r["K"] == k)), key=lambda r: r[rate])
    return np.array([r[rate] for r in pts]), np.array([r[quality] for r in pts])


# --- stages ------------------------------------------------------------------------
def stage_train(args, models):
    for name, k, n in model_specs(args):
        models.get(name, k, n)


def stage_validate(args, models):
    configs = build_configs(models, args, args.vq_ks, args.rvq_ks)
    rows = run_split("val", configs, args)
    write_rows(args.out_dir / "validation.csv", rows)

    # Select RVQ K: BD-rate (PSNR-Y, rate incl. model) vs the reference K on the
    # shared PSNR range, averaged over validation sequences. Lowest wins.
    bd, ranges = {}, {}
    for k in args.rvq_ks:
        vals = []
        for seq in SPLITS["val"]:
            ref, cand = curve(rows, seq, "RVQ", args.rvq_ref_k), curve(rows, seq, "RVQ", k)
            vals.append(0.0 if k == args.rvq_ref_k else bd_rate(*ref, *cand))
            ranges[k] = shared_range(ref[1], cand[1])
        bd[k] = float(np.nanmean(vals)) if not np.all(np.isnan(vals)) else float("nan")
    valid = {k: v for k, v in bd.items() if not np.isnan(v)}
    selected = min(valid, key=valid.get)
    selection = dict(
        criterion=f"lowest BD-rate (PSNR-Y, bpp incl. model) vs RVQ K={args.rvq_ref_k} on validation",
        validation=SPLITS["val"], bd_rate_percent={str(k): v for k, v in bd.items()},
        shared_psnr_range={str(k): (list(r) if r else None) for k, r in ranges.items()},
        rvq_k=selected, rvq_stages=args.rvq_stages, vq_ks=args.vq_ks)
    (args.out_dir / "selection.json").write_text(json.dumps(selection, indent=2))
    log.info("selected RVQ K=%d (BD-rate vs K=%d: %s)", selected, args.rvq_ref_k,
             ", ".join(f"K={k}: {v:+.1f}%" for k, v in bd.items()))


def stage_test(args, models):
    sel_path = args.out_dir / "selection.json"
    if not sel_path.exists():
        raise SystemExit("run `python main.py validate` first (needs results/selection.json)")
    sel = json.loads(sel_path.read_text())
    configs = build_configs(models, args, sel["vq_ks"], [sel["rvq_k"]])
    write_rows(args.out_dir / "test.csv", run_split("test", configs, args))


def _md_table(rows, cols):
    head = "| " + " | ".join(c for c, _ in cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "".join("| " + " | ".join(fmt(r) for _, fmt in cols) + " |\n" for r in rows)


RESULT_COLS = [
    ("method", lambda r: r["method"]), ("K", lambda r: str(r["K"])), ("L", lambda r: str(r["L"])),
    ("bpp", lambda r: f"{r['bpp']:.4f}"), ("bpp (stream only)", lambda r: f"{r['bpp_stream']:.4f}"),
    ("kbps", lambda r: f"{r['kbps']:.0f}"), ("PSNR-Y dB", lambda r: f"{r['psnr_y']:.2f}"),
    ("SSIM-Y", lambda r: f"{r['ssim_y']:.4f}"),
]
COMPLEXITY_COLS = [
    ("method", lambda r: r["method"]), ("K", lambda r: str(r["K"])), ("L", lambda r: str(r["L"])),
    ("enc ops/block", lambda r: f"{r['enc_ops_per_block']:,}"),
    ("dec ops/block", lambda r: f"{r['dec_ops_per_block']:,}"),
    ("codebook KB", lambda r: f"{r['codebook_kb']:.1f}"),
    ("enc fps", lambda r: f"{r['enc_fps']:.0f}"), ("dec fps", lambda r: f"{r['dec_fps']:.0f}"),
    ("quantize ms/f", lambda r: f"{r['quantize_ms_per_frame']:.1f}"),
    ("Huffman enc ms/f", lambda r: f"{r['huff_enc_ms_per_frame']:.1f}"),
    ("Huffman dec ms/f", lambda r: f"{r['huff_dec_ms_per_frame']:.1f}"),
]


def stage_report(args, models=None):
    out = args.out_dir
    md = ["# Mid-term results\n",
          "Rates are luma only. `bpp` counts the stream plus the frozen codebooks and Huffman tables "
          "once per sequence; `bpp (stream only)` is the file alone. Timing: 1 thread, median of runs, "
          "file I/O excluded. ops = arithmetic operations per 8x8 block (multiply-add = 2).\n"]
    for split, csv_name in (("validation", "validation.csv"), ("test", "test.csv")):
        path = out / csv_name
        if not path.exists():
            continue
        rows = read_rows(path)
        tag = "val" if split == "validation" else "test"
        plot_rd(rows, "psnr_y", "PSNR-Y (dB)", "bpp", "bits per pixel (luma, stream + model)",
                out / f"{tag}_rd_psnr.png", f"{split.title()}: PSNR-Y vs rate (model counted)")
        plot_rd(rows, "psnr_y", "PSNR-Y (dB)", "bpp_stream", "bits per pixel (luma, stream only)",
                out / f"{tag}_rd_psnr_stream_only.png", f"{split.title()}: PSNR-Y vs rate (stream only)")
        plot_rd(rows, "ssim_y", "SSIM-Y", "bpp", "bits per pixel (luma, stream + model)",
                out / f"{tag}_rd_ssim.png", f"{split.title()}: SSIM-Y vs rate (model counted)")
        first = rows[0]["sequence"]
        plot_throughput([r for r in rows if r["sequence"] == first], out / f"{tag}_throughput.png",
                        f"Throughput on {first}")
        for seq in dict.fromkeys(r["sequence"] for r in rows):
            md += [f"\n## {split.title()}: {seq}\n\n", _md_table([r for r in rows if r["sequence"] == seq],
                                                                RESULT_COLS)]
        md += [f"\n### Complexity ({first})\n\n",
               _md_table([r for r in rows if r["sequence"] == first], COMPLEXITY_COLS)]
        if split == "test":
            k = next(r["K"] for r in rows if r["method"] == "RVQ")
            md.append(f"\n### BD metrics: RVQ K={k} (L=1..{args.rvq_stages}) vs VQ baseline\n\n"
                      "| sequence | rate | BD-rate | BD-PSNR | shared PSNR range (dB) |\n|---|---|---|---|---|\n")
            for seq in dict.fromkeys(r["sequence"] for r in rows):
                for rate, name in (("bpp", "stream + model"), ("bpp_stream", "stream only")):
                    vq, rvq = curve(rows, seq, "VQ", rate=rate), curve(rows, seq, "RVQ", k, rate=rate)
                    rng = shared_range(vq[1], rvq[1])
                    md.append(f"| {seq} | {name} | {bd_rate(*vq, *rvq):+.1f}% | {bd_quality(*vq, *rvq):+.2f} dB "
                              f"| {'-' if rng is None else f'{rng[0]:.2f} to {rng[1]:.2f}'} |\n")
    sel = out / "selection.json"
    if sel.exists():
        s = json.loads(sel.read_text())
        md.append(f"\n## Selection (validation)\n\n{s['criterion']}: "
                  + ", ".join(f"K={k}: {v:+.1f}%" for k, v in s["bd_rate_percent"].items())
                  + f". **Selected K={s['rvq_k']}.**\n")
    (out / "summary.md").write_text("".join(md), encoding="utf-8")
    log.info("wrote plots and summary.md in %s", out)


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage != "report":
        download()
    models = Models(args)
    stages = ["train", "validate", "test", "report"] if args.stage == "all" else [args.stage]
    for stage in stages:
        log.info("=== %s ===", stage)
        globals()[f"stage_{stage}"](args, models)


if __name__ == "__main__":
    main()
