from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "proposal" / "figures" / "rvq-compression-pipeline.png"

W, H = 1600, 650
NAVY = "#17324D"
BLUE = "#2F6B8A"
TEAL = "#4FA3A5"
AMBER = "#E8B44C"
PALE = "#F4F7F9"
INK = "#36434E"
MUTED = "#51606D"
WHITE = "#FFFFFF"


def font(name: str, size: int):
    return ImageFont.truetype(str(Path("C:/Windows/Fonts") / name), size)


F_TITLE = font("arialbd.ttf", 30)
F_SUBTITLE = font("arial.ttf", 18)
F_BOX_TITLE = font("arialbd.ttf", 19)
F_BODY = font("arial.ttf", 16)
F_SMALL = font("arial.ttf", 14)
F_LABEL = font("arialbd.ttf", 17)


im = Image.new("RGB", (W, H), WHITE)
d = ImageDraw.Draw(im)


def arrow(x1, y1, x2, y2, color=NAVY, width=3):
    d.line((x1, y1, x2, y2), fill=color, width=width)
    if abs(x2 - x1) >= abs(y2 - y1):
        s = 1 if x2 >= x1 else -1
        pts = [(x2, y2), (x2 - 12 * s, y2 - 7), (x2 - 12 * s, y2 + 7)]
    else:
        s = 1 if y2 >= y1 else -1
        pts = [(x2, y2), (x2 - 7, y2 - 12 * s), (x2 + 7, y2 - 12 * s)]
    d.polygon(pts, fill=color)


def camera(x, y):
    d.rounded_rectangle((x, y, x + 70, y + 50), radius=9, outline=NAVY, width=3)
    d.ellipse((x + 22, y + 9, x + 40, y + 27), outline=NAVY, width=3)
    d.arc((x + 14, y + 25, x + 49, y + 53), start=185, end=355, fill=NAVY, width=3)
    d.line((x + 70, y + 15, x + 91, y + 4, x + 91, y + 46, x + 70, y + 35), fill=NAVY, width=3, joint="curve")


def box(x, title, lines, accent, width=270):
    y, height = 210, 190
    d.rounded_rectangle((x, y, x + width, y + height), radius=16, fill=PALE, outline=BLUE, width=2)
    d.rounded_rectangle((x, y, x + width, y + 12), radius=6, fill=accent)
    d.text((x + 20, y + 31), title, font=F_BOX_TITLE, fill=NAVY)
    line_y = y + 72
    for text, style in lines:
        if style == "small":
            d.text((x + 20, line_y), text, font=F_SMALL, fill=MUTED)
            line_y += 27
        elif style == "blue-dot":
            d.ellipse((x + 21, line_y + 5, x + 33, line_y + 17), fill=BLUE)
            d.text((x + 43, line_y), text, font=F_BODY, fill=INK)
            line_y += 38
        elif style == "teal-dot":
            d.ellipse((x + 21, line_y + 5, x + 33, line_y + 17), fill=TEAL)
            d.text((x + 43, line_y), text, font=F_BODY, fill=INK)
            line_y += 38
        else:
            d.text((x + 20, line_y), text, font=F_BODY, fill=INK)
            line_y += 31


d.text((32, 28), "Proposed multi-stage RVQ video-compression pipeline", font=F_TITLE, fill=NAVY)
d.text(
    (32, 68),
    "A controlled comparison of single-stage VQ, multi-stage RVQ, and intra- versus inter-frame representations.",
    font=F_SUBTITLE,
    fill=MUTED,
)

camera(74, 112)
d.text((179, 119), "Source video", font=F_LABEL, fill=NAVY)
d.text((179, 143), "Raw YUV 4:2:0 frames", font=F_SMALL, fill=MUTED)
arrow(109, 167, 109, 202)

x_positions = [32, 352, 672, 992, 1312]
box(x_positions[0], "1. Preprocessing", [
    ("Split Y, Cb and Cr planes", "body"),
    ("8×8 luma blocks", "body"),
    ("4×4 chroma blocks", "body"),
    ("Sequence-disjoint data split", "small"),
], BLUE)
box(x_positions[1], "2. Frame representation", [
    ("Intra: current blocks", "blue-dot"),
    ("Inter: prediction residuals", "teal-dot"),
    ("Reconstructed reference for inter", "small"),
], TEAL)
box(x_positions[2], "3. VQ / RVQ encoding", [
    ("Stage 1: coarse codeword", "body"),
    ("Stages 2–L: residual refinement", "body"),
    ("Transmit codeword indices", "body"),
    ("Lloyd/k-means codebooks", "small"),
], BLUE)
box(x_positions[3], "4. Entropy coding", [
    ("Canonical Huffman tables", "body"),
    ("Indices and motion data", "body"),
    ("Serializable bitstream", "body"),
    ("Count actual transmitted bytes", "small"),
], TEAL)
box(x_positions[4], "5. Decode & reconstruct", [
    ("Codebook lookup", "body"),
    ("Sum RVQ stages", "body"),
    ("Add prediction and repatch", "body"),
    ("Reconstructed YUV frames", "small"),
], AMBER, width=256)

for left, right in zip([302, 622, 942, 1262], [342, 662, 982, 1302]):
    arrow(left, 305, right, 305)

d.rounded_rectangle((32, 462, 1212, 610), radius=16, fill=PALE, outline=AMBER, width=2)
d.text((54, 485), "Evaluation and controlled comparisons", font=F_BOX_TITLE, fill=NAVY)
d.text((54, 526), "Baselines: identity → single-stage VQ → multi-stage RVQ", font=F_BODY, fill=INK)
d.text((54, 562), "Variables: block size, codebook size, stage count, and intra versus inter prediction", font=F_BODY, fill=INK)
d.text((755, 526), "Quality: PSNR-Y and SSIM-Y", font=F_SMALL, fill=MUTED)
d.text((755, 562), "Rate and cost: bpp, kbps, BD-rate, runtime, memory", font=F_SMALL, fill=MUTED)

arrow(1440, 400, 1440, 450)
camera(1328, 478)
d.text((1435, 486), "Reconstructed", font=F_LABEL, fill=NAVY)
d.text((1435, 509), "video", font=F_LABEL, fill=NAVY)

OUT.parent.mkdir(parents=True, exist_ok=True)
im.save(OUT, format="PNG", optimize=True)
print(OUT)
