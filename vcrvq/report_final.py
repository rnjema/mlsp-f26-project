from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .metrics import bd_quality, bd_rate  # noqa: E402
from .plots import INK, INK_2, PALETTE, _style  # noqa: E402

log = logging.getLogger(__name__)

MAIN_COLOR = PALETTE[6]
SERIES_COLORS = {
    "RVQ hybrid (IP, GOP 30)": MAIN_COLOR, "RVQ hybrid, intra only": PALETTE[1], "MJPEG (libjpeg)": PALETTE[7],
    "Mid-term VQ (intra, luma only)": PALETTE[0], "Mid-term RVQ K=64 (intra, luma only)": PALETTE[2],
}
VARIANT_LABELS = {
    "main": "proposed (GOP 30, L<=8, RD depth)", "gop10": "GOP 10", "gop300": "GOP 300 (one I frame)",
    "intra-only": "intra only (GOP 1)", "L1": "L <= 1 stage", "L2": "L <= 2 stages", "L4": "L <= 4 stages",
    "fixed-depth": "fixed depth (all 8 stages)",
}
CONCEAL_LABELS = {"copy": "copy co-located", "spatial": "spatial MV recovery", "kalman": "Kalman MV tracking",
                  "hybrid": "hybrid (spatial, else Kalman)"}
FEC_LABELS = {"none": "no parity", "equal": "equal parity (all layers)", "uep": "unequal parity (layer 0 only)"}


def _logx(ax):
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _curve(rows, rate="bpp", q="psnr_y", **match):
    pts = sorted((r for r in rows if all(r.get(k) == v for k, v in match.items())), key=lambda r: r[rate])
    return np.array([r[rate] for r in pts], float), np.array([r[q] for r in pts], float)


def _line(ax, x, y, label, color, dashed=False, marker="o"):
    if len(x) == 0:
        return
    ax.plot(x, y, color=color, linewidth=2, linestyle="--" if dashed else "-", marker=marker, markersize=5,
            markeredgecolor="white", markeredgewidth=0.8, label=label)


def rd_series(final_rows, mid_rows, seq, rate, q):
    out = {
        "RVQ hybrid (IP, GOP 30)": (*_curve(final_rows, rate, q, sequence=seq, codec="RVQ-hybrid", variant="main",
                                            K=64), False),
        "RVQ hybrid, intra only": (*_curve(final_rows, rate, q, sequence=seq, codec="RVQ-hybrid",
                                           variant="intra-only", K=64), False),
        "MJPEG (libjpeg)": (*_curve(final_rows, rate, q, sequence=seq, codec="MJPEG"), False),
    }
    if mid_rows and q in ("psnr_y", "ssim_y"):
        mid_rate = "bpp_stream" if rate == "bpp_stream" else "bpp"
        k = next((r["K"] for r in mid_rows if r["method"] == "RVQ"), 64)
        out["Mid-term VQ (intra, luma only)"] = (*_curve(mid_rows, mid_rate, q, sequence=seq, method="VQ"), True)
        out[f"Mid-term RVQ K={k} (intra, luma only)"] = (*_curve(mid_rows, mid_rate, q, sequence=seq, method="RVQ",
                                                                 K=k), True)
    return out


def plot_final_rd(final_rows, mid_rows, seqs, q, ylabel, path, rate="bpp", title=""):
    fig, axes = plt.subplots(1, len(seqs), figsize=(4.9 * len(seqs) + 0.4, 4.3), squeeze=False)
    for ax, seq in zip(axes[0], seqs):
        _style(ax)
        for name, (x, y, dashed) in rd_series(final_rows, mid_rows, seq, rate, q).items():
            _line(ax, x, y, name, SERIES_COLORS.get(name, PALETTE[2]), dashed, "s" if dashed else "o")
        _logx(ax)
        ax.set_title(seq, fontsize=11, color=INK, loc="left")
        ax.set_xlabel("bits per pixel (Y+Cb+Cr bits / luma pixels, model counted)" if rate == "bpp"
                      else "kbit/s at 30 fps (stream only)", fontsize=8.5, color=INK_2)
        ax.set_ylabel(ylabel, fontsize=9, color=INK_2)
    axes[0][0].legend(frameon=False, fontsize=7.5, loc="best")
    if title:
        fig.suptitle(title, fontsize=12, x=0.01, ha="left")
    _save(fig, path)


def plot_variants(rows, seqs, groups: list[tuple[str, list]], path, title):
    fig, axes = plt.subplots(len(seqs), len(groups), figsize=(4.6 * len(groups), 3.8 * len(seqs)), squeeze=False)
    for i, seq in enumerate(seqs):
        for j, (gtitle, members) in enumerate(groups):
            ax = axes[i][j]
            _style(ax)
            for n, (label, match) in enumerate(members):
                color = MAIN_COLOR if match.get("variant") == "main" and match.get("K", 64) == 64 \
                    else PALETTE[[0, 1, 2, 3, 4, 5, 7][n % 7]]
                _line(ax, *_curve(rows, "bpp", "psnr_y", sequence=seq, codec="RVQ-hybrid", **match), label, color)
            _logx(ax)
            ax.set_title(f"{seq}: {gtitle}", fontsize=10, color=INK, loc="left")
            ax.set_xlabel("bits per pixel (model counted)", fontsize=8.5, color=INK_2)
            ax.set_ylabel("PSNR-Y (dB)", fontsize=9, color=INK_2)
            if i == 0:
                ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.suptitle(title, fontsize=12, x=0.01, ha="left")
    _save(fig, path)


def _loss_stats(rows, metric="psnr_y", **match):
    sel = [r for r in rows if all(r.get(k) == v for k, v in match.items())]
    rates = sorted({r["loss"] for r in sel})
    mean = np.array([np.mean([r[metric] for r in sel if r["loss"] == x]) for x in rates])
    std = np.array([np.std([r[metric] for r in sel if r["loss"] == x]) for x in rates])
    return np.array(rates), mean, std


def plot_loss(rows, seqs, key, labels, fixed: dict, path, title, channels=("bernoulli", "gilbert"),
              colors=None):
    fig, axes = plt.subplots(len(channels), len(seqs), figsize=(4.8 * len(seqs), 3.7 * len(channels)), squeeze=False)
    for i, ch in enumerate(channels):
        for j, seq in enumerate(seqs):
            ax = axes[i][j]
            _style(ax)
            for n, (val, label) in enumerate(labels.items()):
                x, m, s = _loss_stats(rows, sequence=seq, channel=ch, **{key: val}, **fixed)
                if len(x) == 0:
                    continue
                color = (colors or {}).get(val, PALETTE[[0, 1, 2, 6, 7][n % 5]])
                ax.plot(x, m, color=color, linewidth=2, marker="o", markersize=4, label=label)
                ax.fill_between(x, m - s, m + s, color=color, alpha=0.15, linewidth=0)
            ax.set_title(f"{seq}, {ch} loss", fontsize=10, color=INK, loc="left")
            ax.set_xlabel("packet loss rate (%)", fontsize=9, color=INK_2)
            ax.set_ylabel("PSNR-Y (dB), mean +/- std", fontsize=9, color=INK_2)
    axes[0][-1].legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.suptitle(title, fontsize=12, x=0.01, ha="left")
    _save(fig, path)


def _fmt_bd(v, unit="%"):
    return "n/a" if v is None or np.isnan(v) else (f"{v:+.1f}%" if unit == "%" else f"{v:+.2f} dB")


def bd_pair(ref, test):
    if len(ref[0]) < 2 or len(test[0]) < 2:
        return float("nan"), float("nan")
    return bd_rate(*ref, *test), bd_quality(*ref, *test)


def write_summary(out: Path, final_rows, mid_rows, loss_rows, block_rows, seqs, lam_loss):
    md = ["# Final results\n\n",
          "Rates: `bpp` = (stream + codebooks + Huffman tables) bits / luma pixels, the model counted once per "
          "sequence; `kbps` = stream only at the sequence frame rate. The final codec codes Y, Cb and Cr. "
          "PSNR-YUV = (6 PSNR-Y + PSNR-U + PSNR-V) / 8. Every final-codec stream was decoded from its packets and "
          "checked bit-exact against the encoder's reconstruction.\n"]
    main = [r for r in final_rows if r["codec"] == "RVQ-hybrid" and r["variant"] == "main" and r["K"] == 64]
    for seq in dict.fromkeys(r["sequence"] for r in main):
        md.append(f"\n## {seq} ({next(r['split'] for r in main if r['sequence'] == seq)}): proposed codec\n\n"
                  "| lambda | kbps | bpp | PSNR-Y | PSNR-YUV | SSIM-Y | inter % | skip % | luma stages | "
                  "layer 0 share | enc fps | dec fps |\n|" + "---|" * 12 + "\n")
        for r in sorted((r for r in main if r["sequence"] == seq), key=lambda r: r["lam"]):
            md.append(f"| {r['lam']:g} | {r['kbps']:.0f} | {r['bpp']:.4f} | {r['psnr_y']:.2f} | {r['psnr_yuv']:.2f} "
                      f"| {r['ssim_y']:.4f} | {100 * r['inter_frac']:.0f} | {100 * r['skip_frac']:.0f} "
                      f"| {r['mean_luma_stages']:.2f} | {100 * r['layer0_share']:.0f}% | {r['enc_fps']:.0f} "
                      f"| {r['dec_fps']:.0f} |\n")
        mj = sorted((r for r in final_rows if r["codec"] == "MJPEG" and r["sequence"] == seq), key=lambda r: r["lam"])
        me = out / "final_me_timing.json"
        if me.exists():
            info = json.loads(me.read_text())
            if seq in info["ms_per_frame"]:
                md.append(f"\nEncoder fps excludes the cached motion search, which takes "
                          f"{info['ms_per_frame'][seq]:.0f} ms/frame (+/-{info['radius']} full search, 1 thread).\n")
        md.append("\nMJPEG: " + "; ".join(f"q={r['lam']:g}: {r['kbps']:.0f} kbps, {r['psnr_y']:.2f} dB, "
                                          f"SSIM {r['ssim_y']:.3f}" for r in mj) + "\n")

    md.append("\n## BD metrics of the proposed codec (PSNR-Y, bpp with model) against each alternative\n\n"
              "Negative BD-rate = the proposed codec needs fewer bits for the same PSNR-Y.\n\n"
              "| sequence | reference | BD-rate | BD-PSNR |\n|---|---|---|---|\n")
    for seq in seqs:
        mine = _curve(final_rows, sequence=seq, codec="RVQ-hybrid", variant="main", K=64)
        refs = {"MJPEG": _curve(final_rows, sequence=seq, codec="MJPEG"),
                "intra only (GOP 1)": _curve(final_rows, sequence=seq, codec="RVQ-hybrid", variant="intra-only", K=64)}
        if mid_rows:
            refs["mid-term VQ, luma only*"] = _curve(mid_rows, sequence=seq, method="VQ")
        for name, ref in refs.items():
            br, bq = bd_pair(ref, mine)
            md.append(f"| {seq} | {name} | {_fmt_bd(br)} | {_fmt_bd(bq, 'dB')} |\n")
    md.append("\n\\* the mid-term baseline codes luma only, so its rate omits chroma; the comparison favours it.\n")

    md.append("\n## Ablations (test): BD-rate of each variant against the proposed codec (PSNR-Y, bpp with model)\n\n"
              "Positive = the variant needs more bits than the proposed codec.\n\n| variant | "
              + " | ".join(seqs) + " |\n|---|" + "---|" * len(seqs) + "\n")
    variants = [("variant", v, 64) for v in VARIANT_LABELS if v != "main"]
    variants += [("K", "main", k) for k in sorted({r["K"] for r in final_rows if r["codec"] == "RVQ-hybrid"}) if k != 64]
    for kind, v, k in variants:
        label = VARIANT_LABELS[v] if kind == "variant" else f"K = {k} (vs 64)"
        cells = []
        for seq in seqs:
            ref = _curve(final_rows, sequence=seq, codec="RVQ-hybrid", variant="main", K=64)
            test = _curve(final_rows, sequence=seq, codec="RVQ-hybrid", variant=v, K=k)
            br, bq = bd_pair(ref, test)
            cells.append(f"{_fmt_bd(br)} ({_fmt_bd(bq, 'dB')})")
        md.append(f"| {label} | " + " | ".join(cells) + " |\n")

    if block_rows:
        md.append("\n## Block size (intra luma RVQ, K=64, L=1..6, luma only)\n\n| sequence | BD-rate of 4x4 vs 8x8 "
                  "| BD-PSNR | max PSNR-Y 4x4 / 8x8 |\n|---|---|---|---|\n")
        for seq in dict.fromkeys(r["sequence"] for r in block_rows):
            b8 = _curve(block_rows, sequence=seq, method="RVQ 8x8")
            b4 = _curve(block_rows, sequence=seq, method="RVQ 4x4")
            br, bq = bd_pair(b8, b4)
            md.append(f"| {seq} | {_fmt_bd(br)} | {_fmt_bd(bq, 'dB')} | {b4[1].max():.2f} / {b8[1].max():.2f} |\n")

    if loss_rows:
        md.append(f"\n## Packet loss (test, lambda = {lam_loss:g}): PSNR-Y in dB, mean +/- std over trials\n")
        rates = sorted({r["loss"] for r in loss_rows})
        head = "| setting | kbps | " + " | ".join(f"{x:g}%" for x in rates) + " |\n|---|---|" + "---|" * len(rates) + "\n"
        for seq in seqs:
            for ch in ("bernoulli", "gilbert"):
                md.append(f"\n### {seq}, {ch}\n\n" + head)
                settings = [(f"conceal: {CONCEAL_LABELS[c]}", dict(variant="main", conceal=c, fec="none"))
                            for c in CONCEAL_LABELS]
                settings += [(f"parity: {FEC_LABELS[f]}", dict(variant="main", conceal="hybrid", fec=f))
                             for f in ("equal", "uep")]
                if ch == "bernoulli":
                    settings += [(f"{VARIANT_LABELS[v]}, hybrid", dict(variant=v, conceal="hybrid", fec="none"))
                                 for v in ("gop10", "intra-only")]
                for label, match in settings:
                    sel = [r for r in loss_rows if r["sequence"] == seq and r["channel"] == ch
                           and all(r[k] == v for k, v in match.items())]
                    if not sel:
                        continue
                    cells = []
                    for x in rates:
                        v = [r["psnr_y"] for r in sel if r["loss"] == x]
                        cells.append(f"{np.mean(v):.2f} +/- {np.std(v):.2f}" if len(v) > 1 else
                                     (f"{v[0]:.2f}" if v else "-"))
                    md.append(f"| {label} | {np.mean([r['kbps'] for r in sel]):.0f} | " + " | ".join(cells) + " |\n")
        fec = {}
        for r in loss_rows:
            if r["fec"] != "none" and r["variant"] == "main":
                fec[(r["sequence"], r["fec"])] = (r["overhead"], r["fec_groups"])
        md.append("\nParity overhead (bytes added to the stream): "
                  + "; ".join(f"{s} {f}: {100 * o:.1f}% (block sizes {g})" for (s, f), (o, g) in sorted(fec.items()))
                  + "\n")
    (out / "final_summary.md").write_text("".join(md), encoding="utf-8")


def example_frames(out: Path, seq="foreman", frame=95, lam=100.0, loss=5.0, k=64):
    import codec as C
    import experiments as E
    import network as N
    from baselines import mjpeg
    from data import load_sequence
    video = load_sequence(seq)
    cfg = E.config_for(k, "main")
    model = C.Model.load(E.model_prefix(k))
    tables = C.Tables.load(E.tables_path(cfg, lam))
    enc = C.encode_sequence(video, model, tables, cfg, lam, E.motion_cached(video, cfg))
    parsed = C.parse_sequence(enc.packets, video.n_frames, tables, cfg)
    slots = C.packet_slots(parsed, enc.packets)
    tx = N.build_transmission(enc.packets, {})
    best = None
    for seed in range(40):
        ok = N.deliver(enc.packets, tx, N.channel(len(tx), loss / 100, "bernoulli", np.random.default_rng(seed)))
        hit = sum(1 for (t, _, layer), o in zip(slots, ok) if not o and layer == 0 and frame - 6 <= t <= frame)
        if best is None or hit > best[0]:
            best = (hit, ok)
    rec = C.received_arrays(parsed, slots, best[1])
    copy = C.decode_sequence(parsed, rec, model, cfg, "copy")[0]
    hyb = C.decode_sequence(parsed, rec, model, cfg, "hybrid")[0]
    kbps = 8 * enc.stream_bytes * video.fps / video.n_frames / 1000
    best_q = None
    for q in (5, 10, 20, 35, 50, 70, 85):
        jy, _, _, nb, _, _ = mjpeg(type(video)(video.name, video.y[frame:frame + 1], video.cb[frame:frame + 1],
                                               video.cr[frame:frame + 1], video.fps), q)
        r = 8 * nb * video.fps / 1000
        if best_q is None or abs(np.log(r / kbps)) < best_q[0]:
            best_q = (abs(np.log(r / kbps)), q, jy[0], r)

    def ps(a):
        return 10 * np.log10(255 ** 2 / np.mean((a.astype(float) - video.y[frame]) ** 2))

    panels = [("original", video.y[frame]),
              (f"RVQ hybrid, no loss\n{kbps:.0f} kbps, {ps(enc.y[frame]):.1f} dB", enc.y[frame]),
              (f"MJPEG q={best_q[1]} (intra)\n~{best_q[3]:.0f} kbps, {ps(best_q[2]):.1f} dB", best_q[2]),
              (f"{loss:g}% loss, copy concealment\n{ps(copy[frame]):.1f} dB", copy[frame]),
              (f"{loss:g}% loss, hybrid concealment\n{ps(hyb[frame]):.1f} dB", hyb[frame])]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 3.2))
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=9, color=INK)
        ax.axis("off")
    fig.suptitle(f"{seq}, frame {frame} (luma)", fontsize=11, x=0.01, ha="left")
    _save(fig, out / "final_example_frames.png")
    return json.dumps({"kbps": kbps, "mjpeg_q": best_q[1]})


def make_all(out: Path, final_rows, mid_rows, loss_rows, block_rows, test_seqs, val_seqs, lam_loss):
    seqs = [s for s in test_seqs if any(r["sequence"] == s for r in final_rows)]
    vseqs = [s for s in val_seqs if any(r["sequence"] == s for r in final_rows)]
    if seqs:
        plot_final_rd(final_rows, mid_rows, seqs, "psnr_y", "PSNR-Y (dB)", out / "final_rd_psnr.png",
                      title="Test: PSNR-Y vs rate")
        plot_final_rd(final_rows, mid_rows, seqs, "ssim_y", "SSIM-Y", out / "final_rd_ssim.png",
                      title="Test: SSIM-Y vs rate")
        plot_final_rd(final_rows, None, seqs, "psnr_yuv", "PSNR-YUV (dB)", out / "final_rd_psnr_yuv.png",
                      title="Test: PSNR-YUV (6:1:1) vs rate")
        plot_final_rd(final_rows, None, seqs, "psnr_y", "PSNR-Y (dB)", out / "final_rd_kbps.png",
                      rate="kbps", title="Test: PSNR-Y vs stream bitrate")
        plot_variants(final_rows, seqs, [
            ("prediction structure", [(VARIANT_LABELS[v], dict(variant=v, K=64))
                                      for v in ("main", "gop10", "gop300", "intra-only")]),
            ("RVQ stages", [(VARIANT_LABELS[v], dict(variant=v, K=64)) for v in ("main", "L4", "L2", "L1",
                                                                              "fixed-depth")]),
            ("codebook size K", [(f"K = {k}" + (" (proposed)" if k == 64 else ""), dict(variant="main", K=k))
                                 for k in sorted({r["K"] for r in final_rows if r["codec"] == "RVQ-hybrid"})]),
        ], out / "final_ablations.png", "Ablations of the final codec (test)")
    if vseqs:
        plot_final_rd(final_rows, mid_rows, vseqs, "psnr_y", "PSNR-Y (dB)", out / "final_val_rd_psnr.png",
                      title="Validation: PSNR-Y vs rate")
    if block_rows:
        fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.0), squeeze=False)
        for ax, seq in zip(axes[0], dict.fromkeys(r["sequence"] for r in block_rows)):
            _style(ax)
            for n, m in enumerate(("RVQ 8x8", "RVQ 4x4")):
                _line(ax, *_curve(block_rows, sequence=seq, method=m), f"{m}, K=64, L=1..6", PALETTE[[2, 1][n]])
            ax.set_title(seq, fontsize=11, color=INK, loc="left")
            ax.set_xlabel("bits per pixel (luma, model counted)", fontsize=9, color=INK_2)
            ax.set_ylabel("PSNR-Y (dB)", fontsize=9, color=INK_2)
        axes[0][0].legend(frameon=False, fontsize=8, loc="lower right")
        fig.suptitle("Block size ablation (intra luma RVQ, test)", fontsize=12, x=0.01, ha="left")
        _save(fig, out / "ablation_block.png")
    if loss_rows:
        lseqs = list(dict.fromkeys(r["sequence"] for r in loss_rows))
        plot_loss(loss_rows, lseqs, "conceal", CONCEAL_LABELS, dict(variant="main", fec="none"),
                  out / "final_loss_conceal.png", "Concealment under packet loss (no parity)",
                  colors={"copy": PALETTE[0], "spatial": PALETTE[1], "kalman": PALETTE[2], "hybrid": MAIN_COLOR})
        plot_loss(loss_rows, lseqs, "fec", FEC_LABELS, dict(variant="main", conceal="hybrid"),
                  out / "final_loss_fec.png", "Parity protection (hybrid concealment)",
                  colors={"none": MAIN_COLOR, "equal": PALETTE[1], "uep": PALETTE[2]})
        plot_loss(loss_rows, lseqs, "variant", {v: VARIANT_LABELS[v] for v in ("main", "gop10", "intra-only")},
                  dict(conceal="hybrid", fec="none"), out / "final_loss_gop.png",
                  "Prediction structure under loss (hybrid concealment, no parity)", channels=("bernoulli",),
                  colors={"main": MAIN_COLOR, "gop10": PALETTE[1], "intra-only": PALETTE[2]})
    write_summary(out, final_rows, mid_rows, loss_rows, block_rows, seqs, lam_loss)
