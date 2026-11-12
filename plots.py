"""Matplotlib figures for results rows (dicts as written to the results CSVs)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical palette in fixed order; colour follows the entity, never its rank.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
FIXED = {"VQ": 0, "RVQ K=256": 1, "RVQ K=64": 2, "RVQ K=16": 3}
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def series_name(r) -> str:
    return "VQ" if r["method"] == "VQ" else f"RVQ K={r['K']}"


def color_for(name: str, names: list[str]) -> str:
    if name in FIXED:
        return PALETTE[FIXED[name]]
    extra = sorted(n for n in names if n not in FIXED)
    return PALETTE[(len(FIXED) + extra.index(name)) % len(PALETTE)]


def _style(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9a9994")
    ax.tick_params(colors=INK_2, labelsize=9)


def plot_rd(rows, metric, ylabel, rate_col, rate_label, path, title):
    seqs = list(dict.fromkeys(r["sequence"] for r in rows))
    names = list(dict.fromkeys(series_name(r) for r in rows))
    fig, axes = plt.subplots(1, len(seqs), figsize=(4.8 * len(seqs) + 0.6, 4.2), squeeze=False)
    for ax, seq in zip(axes[0], seqs):
        _style(ax)
        for name in names:
            pts = sorted((r for r in rows if r["sequence"] == seq and series_name(r) == name),
                         key=lambda r: r[rate_col])
            if not pts:
                continue
            vq = name == "VQ"
            label = "VQ (L=1, varying K)" if vq else f"{name} (varying L)"
            ax.plot([r[rate_col] for r in pts], [r[metric] for r in pts], color=color_for(name, names),
                    marker="o" if vq else "s", markersize=6, linewidth=2, label=label,
                    markeredgecolor="white", markeredgewidth=1)
            end = pts[-1]  # label the high-rate end of each curve
            ax.annotate(f"K={end['K']}" if vq else f"L={end['L']}", (end[rate_col], end[metric]),
                        fontsize=8, color=INK_2, xytext=(-6, 6) if vq else (6, -12),
                        ha="right" if vq else "left", textcoords="offset points")
        ax.set_title(seq, fontsize=11, color=INK, loc="left")
        ax.set_xlabel(rate_label, fontsize=9, color=INK_2)
        ax.set_ylabel(ylabel, fontsize=9, color=INK_2)
    axes[0][-1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(title, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_throughput(rows, path, title):
    """Encode/decode frames per second per configuration (single thread)."""
    keys = list(dict.fromkeys((r["method"], r["K"], r["L"]) for r in rows))
    pick = {(r["method"], r["K"], r["L"]): r for r in rows}  # rows of one sequence
    labels = [f"{m} K={k} L={n}" for m, k, n in keys]
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.28 * len(keys) + 1.6), sharey=True)
    for ax, col, sub in ((axes[0], "enc_fps", "Encode (quantize + Huffman)"),
                         (axes[1], "dec_fps", "Decode (Huffman + reconstruct)")):
        _style(ax)
        ax.grid(False, axis="y")
        vals = [pick[k][col] for k in keys]
        ax.barh(labels, vals, color=PALETTE[0], height=0.6)
        for i, v in enumerate(vals):
            ax.text(v, i, f" {v:.0f}", va="center", fontsize=7.5, color=INK_2)
        ax.set_title(sub, fontsize=10, loc="left")
        ax.set_xlabel("frames per second (1 thread, median of runs)", fontsize=9, color=INK_2)
    axes[0].invert_yaxis()
    axes[0].tick_params(axis="y", labelsize=8)
    fig.suptitle(title, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
