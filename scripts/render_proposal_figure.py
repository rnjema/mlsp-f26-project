"""Render the proposal-level pipeline figure (Figure 1 of the consolidated proposal).

Deliberately coarse: it shows the shape of the plan (offline fitting, online
codec, packetization, lossy channel, loss-aware decoding, evaluation), not
implementation internals. The detailed block-level diagram belongs in the
midterm report.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "proposal" / "figures" / "rvq-pipeline-proposal.png"

plt.rcParams["font.family"] = ["Inter", "Liberation Sans", "Arial", "DejaVu Sans"]

NAVY, BLUE, TEAL, AMBER = "#17324D", "#2F6B8A", "#4FA3A5", "#E8B44C"
PALE, INK, MUTED = "#F4F7F9", "#1E2B37", "#4A5865"

W, H = 9.4, 5.2
fig = plt.figure(figsize=(W, H), dpi=250)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def box(x, y, w, h, title, lines, accent=BLUE, dashed=False, fill=PALE):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.09",
            fc=fill, ec=accent, lw=1.6, ls="--" if dashed else "-", zorder=2,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (x, y + h - 0.09), w, 0.09, boxstyle="round,pad=0,rounding_size=0.045",
            fc=accent, ec=accent, lw=0, zorder=3,
        )
    )
    ax.text(x + 0.14, y + h - 0.25, title, fontsize=11.5, fontweight="bold", color=NAVY, va="center", zorder=4)
    for i, line in enumerate(lines):
        ax.text(x + 0.14, y + h - 0.53 - i * 0.215, line, fontsize=10, color=INK, va="center", zorder=4)


def arrow(p, q, dashed=False, color=NAVY):
    ax.annotate(
        "", xy=q, xytext=p,
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, ls="--" if dashed else "-", shrinkA=0, shrinkB=0, mutation_scale=13),
        zorder=1,
    )


def line(xs, ys, dashed=False, color=NAVY):
    ax.plot(xs, ys, color=color, lw=1.6, ls="--" if dashed else "-", solid_capstyle="butt", zorder=1)


# columns (width 2.7, gap 0.4)
COL = [0.05, 3.15, 6.25]
CW = 2.7

# ---- offline tier --------------------------------------------------------
OFF_Y, OFF_H = 4.28, 0.88
box(COL[0], OFF_Y, CW, OFF_H, "Training sequences", ["Akiyo, News,", "Mother & Daughter"], accent=MUTED, dashed=True)
box(COL[1], OFF_Y, CW, OFF_H, "Offline model fitting", ["RVQ codebooks (Lloyd/k-means)", "Canonical Huffman tables"], accent=MUTED, dashed=True)
box(COL[2], OFF_Y, CW, OFF_H, "Frozen models", ["Shared by encoder", "and decoder"], accent=BLUE)
arrow((COL[0] + CW, OFF_Y + OFF_H / 2), (COL[1], OFF_Y + OFF_H / 2))
arrow((COL[1] + CW, OFF_Y + OFF_H / 2), (COL[2], OFF_Y + OFF_H / 2))

# ---- online row A: encoder ----------------------------------------------
A_Y, A_H = 2.80, 1.10
box(COL[0], A_Y, CW, A_H, "1  Preprocess", ["YUV420 source frames", "8×8 luma, 4×4 chroma blocks"], accent=BLUE)
box(COL[1], A_Y, CW, A_H, "2  Intra or inter", ["Intra: current block", "Inter: prediction residual"], accent=TEAL)
box(COL[2], A_Y, CW, A_H, "3  Multi-stage RVQ", ["L codebook stages (L = 1 is VQ)", "Each stage refines the residual"], accent=BLUE)
arrow((COL[0] + CW, A_Y + A_H / 2), (COL[1], A_Y + A_H / 2))
arrow((COL[1] + CW, A_Y + A_H / 2), (COL[2], A_Y + A_H / 2))
arrow((COL[2] + CW / 2, OFF_Y), (COL[2] + CW / 2, A_Y + A_H), dashed=True, color=BLUE)

# ---- online row B: transport and decoder --------------------------------
B_Y, B_H = 1.25, 1.10
box(COL[0], B_Y, CW, B_H, "4  Huffman coding + packets", ["Measured Huffman bitstream", "Packets by frame, plane, stage", "Optional parity protection"], accent=TEAL)
box(COL[1], B_Y, CW, B_H, "5  Lossy channel", ["Simulated packet loss, 0–5%", "Independent and burst patterns"], accent=AMBER)
box(COL[2], B_Y, CW, B_H, "6  Decode + conceal", ["Longest surviving RVQ prefix", "Temporal-copy concealment"], accent=BLUE)
arrow((COL[0] + CW, B_Y + B_H / 2), (COL[1], B_Y + B_H / 2))
arrow((COL[1] + CW, B_Y + B_H / 2), (COL[2], B_Y + B_H / 2))

# serpentine connector: box 3 -> box 4
mid = (A_Y + B_Y + B_H) / 2
x3, x4 = COL[2] + CW / 2, COL[0] + CW / 2
line([x3, x3], [A_Y, mid])
line([x3, x4], [mid, mid])
arrow((x4, mid), (x4, B_Y + B_H))

# frozen models also feed the decoder (route along the right margin)
xr = W - 0.12
line([COL[2] + CW, xr], [OFF_Y + 0.25, OFF_Y + 0.25], dashed=True, color=BLUE)
line([xr, xr], [OFF_Y + 0.25, B_Y + B_H / 2], dashed=True, color=BLUE)
arrow((xr, B_Y + B_H / 2), (COL[2] + CW, B_Y + B_H / 2), dashed=True, color=BLUE)

# ---- evaluation ----------------------------------------------------------
E_Y, E_H = 0.08, 0.80
ax.add_patch(
    FancyBboxPatch((COL[0], E_Y), COL[2] + CW - COL[0], E_H, boxstyle="round,pad=0,rounding_size=0.09", fc="#FDF6E6", ec=AMBER, lw=1.6, zorder=2)
)
ax.text(COL[0] + 0.14, E_Y + E_H - 0.24, "Evaluation against the original video", fontsize=11.5, fontweight="bold", color=NAVY, va="center", zorder=4)
ax.text(COL[0] + 0.14, E_Y + E_H - 0.54, "PSNR-Y and SSIM-Y vs measured rate and vs loss rate; runtime, memory, and model storage", fontsize=10, color=INK, va="center", zorder=4)
xd = COL[2] + CW / 2
arrow((xd, B_Y), (xd, E_Y + E_H))
ax.text(xd + 0.1, (B_Y + E_Y + E_H) / 2, "reconstructed video", fontsize=9, color=MUTED, va="center", style="italic")

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=250, facecolor="white")
print(OUT)
