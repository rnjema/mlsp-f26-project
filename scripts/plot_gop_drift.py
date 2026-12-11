#!/usr/bin/env python
"""Frame-by-frame PSNR across one 8-frame GOP (frozen K=64 model, no loss).

Encodes the test sequences with the frozen final model, GOP 8, and plots
PSNR-Y per frame from the I-frame through P1..P7 to visualize how
quantization noise accumulates within a GOP (RQ2). Results land in
results/gop_drift.csv and report/figures/final_gop_drift.png.
"""
import csv
import logging
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vcrvq import codec as C
from vcrvq.data import SPLITS, load_sequence
from vcrvq.experiments import get_model, get_tables, motion_cached
from vcrvq.metrics import psnr_y

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

ROOT = Path(__file__).resolve().parents[1]
GOP = 8
K = 64
LAMBDAS = [12, 100]
SEQS = SPLITS["test"]
FRAME_LABELS = ["I"] + [f"P{t}" for t in range(1, GOP)]


def main():
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharex=True)
    for ax, seq in zip(axes, SEQS):
        video = load_sequence(seq)
        cfg = C.Config(k=K, gop=GOP)
        model = get_model(K)
        mvs = motion_cached(video, cfg)
        for lam in LAMBDAS:
            tables = get_tables(model, cfg, lam, table_frames=90)
            enc = C.encode_sequence(video, model, tables, cfg, lam, mvs)
            parsed = C.parse_sequence(enc.packets, video.n_frames, tables, cfg)
            y, _, _, _ = C.decode_sequence(parsed, None, model, cfg)
            if not np.array_equal(y, enc.y):
                raise RuntimeError(f"{seq} lam={lam}: decoder does not match encoder")
            psnr = [psnr_y(video.y[t:t + 1], y[t:t + 1]) for t in range(GOP)]
            kbps = 8 * enc.stream_bytes * video.fps / video.n_frames / 1000
            for t, p in enumerate(psnr):
                rows.append(dict(sequence=seq, lam=lam, frame=t, frame_label=FRAME_LABELS[t],
                                 psnr_y=f"{p:.4f}", kbps=f"{kbps:.1f}"))
            ax.plot(range(GOP), psnr, marker="o", ms=3, lw=1.2,
                    label=rf"$\lambda={lam:g}$ ({kbps:.0f} kbit/s)")
            logging.info("%s lam=%g: I-frame %.2f dB, P7 %.2f dB, %.0f kbit/s",
                         seq, lam, psnr[0], psnr[-1], kbps)
        ax.set_title(seq)
        ax.grid(alpha=0.3)
        ax.set_ylabel("PSNR-Y (dB)", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=7, frameon=False)
    axes[1].set_ylabel("")
    for ax in axes:
        ax.set_xticks(range(GOP))
        ax.set_xticklabels(FRAME_LABELS, fontsize=8)
        ax.set_xlabel("frame in GOP", fontsize=8)
    fig.tight_layout()
    out_csv = ROOT / "results" / "gop_drift.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out_png = ROOT / "report" / "figures" / "final_gop_drift.png"
    fig.savefig(out_png, dpi=200)
    logging.info("wrote %s and %s", out_csv, out_png)


if __name__ == "__main__":
    main()
