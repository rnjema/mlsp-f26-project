"""Build the one-page IEEE-style proposal as a .docx.

Mirrors the one-page LaTeX proposal (proposal/onepage/rvq_one_page_proposal_overleaf.zip):
title and authors in a single-column block, then a two-column body with the
pipeline figure. Markup in the strings below: **bold**, _italic_.
"""
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "proposal" / "onepage" / "pipeline_figure.png"
OUT = ROOT / "proposal" / "onepage" / "rvq_one_page_proposal.docx"

FONT = "Times New Roman"
TITLE = "Robust RVQ Video Compression over Lossy Packet Networks"
AUTHORS = [
    ("Adrine Uwera", "auwera@andrew.cmu.edu"),
    ("Ramsey Njema", "rnjema@andrew.cmu.edu"),
    ("Sylvia Kipkemoi", "skipkemo@andrew.cmu.edu"),
]


# --------------------------------------------------------------------------- #
def fonts(rpr, name=FONT):
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rpr.rFonts.set(qn(attr), name)
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        if rpr.rFonts.get(qn(attr)) is not None:
            del rpr.rFonts.attrib[qn(attr)]


def add_marked(p, text, size=10, bold=False, italic=False):
    """Add text to paragraph p, honouring **bold** and _italic_ markup."""
    for tok in re.split(r"(\*\*.+?\*\*|_.+?_)", text):
        if not tok:
            continue
        b, i = bold, italic
        if tok.startswith("**"):
            add_marked(p, tok[2:-2], size, True, italic)
            continue
        elif tok.startswith("_") and tok.endswith("_") and len(tok) > 2:
            tok, i = tok[1:-1], not italic
        run = p.add_run(tok)
        run.font.name = FONT
        fonts(run._element.get_or_add_rPr())
        run.font.size = Pt(size)
        run.bold = b
        run.italic = i
        run.font.color.rgb = RGBColor(0, 0, 0)
    return p


def para(doc, text, size=10, bold=False, italic=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
         indent=0.15, after=0, before=0):
    p = doc.add_paragraph()
    p.alignment = align
    f = p.paragraph_format
    f.first_line_indent = Inches(indent)
    f.space_before, f.space_after = Pt(before), Pt(after)
    f.line_spacing = 1.0
    f.widow_control = True
    add_marked(p, text, size, bold, italic)
    return p


def heading(doc, text):
    p = doc.add_paragraph(style="Heading 1")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.font.name = FONT
    fonts(run._element.get_or_add_rPr())
    run.font.size = Pt(10)
    run.font.bold = False
    run.font.color.rgb = RGBColor(0, 0, 0)
    run.font.small_caps = True
    return p


# --------------------------------------------------------------------------- #
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.left_margin = sec.right_margin = Inches(0.75)
sec.top_margin, sec.bottom_margin = Inches(0.7), Inches(0.7)

normal = doc.styles["Normal"]
normal.font.name = FONT
fonts(normal.element.get_or_add_rPr())
normal.font.size = Pt(10)

h1 = doc.styles["Heading 1"]
h1.font.name = FONT
fonts(h1.element.get_or_add_rPr())
h1.font.size = Pt(10)
h1.font.bold = False
h1.font.color.rgb = RGBColor(0, 0, 0)
h1.paragraph_format.space_before = Pt(7)
h1.paragraph_format.space_after = Pt(3)
h1.paragraph_format.keep_with_next = True

doc.core_properties.title = TITLE
doc.core_properties.author = ""
doc.core_properties.subject = "11-755 Machine Learning for Signal Processing, one-page proposal"

# ---- title block (single column) ----------------------------------------- #
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(6)
p.paragraph_format.line_spacing = 0.95
add_marked(p, TITLE, size=17)

table = doc.add_table(rows=1, cols=3)
table.alignment = WD_TABLE_ALIGNMENT.CENTER
for cell, (name, email) in zip(table.rows[0].cells, AUTHORS):
    lines = [(name, 11, {}), ("Carnegie Mellon University", 9, dict(italic=True)), (email, 9, {})]
    for k, (line, size, kw) in enumerate(lines):
        q = cell.paragraphs[0] if k == 0 else cell.add_paragraph()
        q.alignment = WD_ALIGN_PARAGRAPH.CENTER
        q.paragraph_format.space_before = Pt(0)
        q.paragraph_format.space_after = Pt(0)
        q.paragraph_format.line_spacing = 1.0
        add_marked(q, line, size=size, **kw)
spacer = doc.add_paragraph()
spacer.paragraph_format.space_after = Pt(0)
spacer.paragraph_format.line_spacing = Pt(4)

# ---- two-column body ------------------------------------------------------ #
body = doc.add_section(WD_SECTION.CONTINUOUS)
cols = body._sectPr.xpath("./w:cols")[0]
cols.set(qn("w:num"), "2")
cols.set(qn("w:space"), str(int(0.25 * 1440)))

para(
    doc,
    "_Abstract_—We study non-neural video compression with vector quantization (VQ) and residual VQ "
    "(RVQ). We compare single-stage VQ with intra- and inter-frame RVQ on public CIF video, sending the "
    "packetized stream through a simulated lossy channel with concealment and reporting PSNR-Y, SSIM-Y, "
    "bitrate, loss resilience, and cost.",
    size=9, bold=True, indent=0, after=3,
)
para(
    doc,
    "_Index Terms_—vector quantization, residual VQ, video coding, packet loss",
    size=9, bold=True, indent=0, after=2, align=WD_ALIGN_PARAGRAPH.LEFT,
)

heading(doc, "I. Introduction")
para(
    doc,
    "VQ replaces an image block with the index of its nearest codeword [1]; RVQ chains codebooks so each "
    "stage quantizes the error left by earlier stages, making any prefix of stages decodable [2]. RVQ can "
    "code blocks directly (intra) or after motion-compensated prediction (inter). Later stages refine "
    "earlier ones, so stages form a natural priority order under packet loss.",
)
para(
    doc,
    "We use CIF (352×288) YUV420 sequences from Xiph [3]: Akiyo, News, and Mother & Daughter train; Hall "
    "Monitor validates; Foreman and Football are held out.",
)

heading(doc, "II. Methodology")
para(
    doc,
    "Fig. 1 shows the pipeline; stagewise Lloyd/k-means codebooks [1] and canonical Huffman tables [4] are "
    "fitted offline.",
)
fp = doc.add_paragraph()
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
fp.paragraph_format.space_before = Pt(4)
fp.paragraph_format.space_after = Pt(1)
fp.paragraph_format.keep_with_next = True
pic = fp.add_run().add_picture(str(FIG), width=Inches(3.3))
pic._inline.docPr.set(
    "descr",
    "Pipeline: YUV420 video, blocks (8x8 luma, 4x4 chroma), intra or inter prediction, multi-stage RVQ, "
    "Huffman coding and packets, lossy channel at 0 to 5 percent loss, decode and conceal, evaluate. "
    "Offline-trained RVQ codebooks and Huffman tables are frozen and shared.",
)
para(doc, "Fig. 1. Proposed pipeline; the decoded video is scored against the original.",
     size=8, align=WD_ALIGN_PARAGRAPH.CENTER, indent=0, after=3)
para(
    doc,
    "**Blocks.** Y uses non-overlapping 8×8 blocks (64-element vectors) and Cb/Cr use 4×4 blocks; "
    "under 4:2:0 they cover the same region, so sizes do not compete. 8×8 luma is primary; 4×4 luma is a "
    "secondary matched-bitrate ablation (four times as many indices). Luma and chroma have separate "
    "codebooks; samples are shifted by −128 (the decoder adds 128 and clips).",
)
para(
    doc,
    "**Baseline and RVQ.** The baseline is single-stage VQ (_L_=1, _K_ codewords); RVQ sums _L_ stage "
    "codewords. Inter codes the block minus an integer-pixel motion-compensated prediction from the "
    "previous reconstructed frame.",
)
para(
    doc,
    "**Transmission.** The Huffman-coded stream (indices, motion vectors, headers) is packetized by frame, "
    "plane, and stage. A simulated channel drops 0–5% of packets (independent and Gilbert burst [5]); the "
    "decoder uses the longest surviving stage prefix and conceals lost blocks by temporal copy [6]. "
    "Optional Reed–Solomon parity [7] compares equal and stage-weighted protection at equal bytes.",
)

heading(doc, "III. Evaluations, Research Questions & Hypotheses")
para(
    doc,
    "**RQ1: Does multistage RVQ beat single-stage VQ, and how do stage count _L_ and codebook size _K_ "
    "matter?** Expect diminishing returns that bits, storage, and search cost may offset.",
    indent=0,
)
para(
    doc,
    "**RQ2: When does inter beat intra coding?** It should win on predictable motion and fade as residual "
    "and motion-vector costs grow.",
    indent=0, before=2,
)
para(
    doc,
    "**RQ3: How does quality degrade under loss, and does protecting early stages more help?** "
    "Stage-weighted parity should beat equal parity at equal bytes, especially in bursts; with no loss, no "
    "parity should win.",
    indent=0, before=2,
)
para(
    doc,
    "**Metrics.** PSNR-Y from pooled luma error (primary), mean SSIM-Y [8], and quality versus loss rate over "
    "paired seeds; bits per pixel and kbps of the serialized stream (headers and parity included; frozen "
    "models counted once); BD-rate [9] on shared quality ranges; runtime, memory, and storage.",
    indent=0, before=2,
)

heading(doc, "IV. Proposed Experimental Protocol")
para(
    doc,
    "Models are fitted on training sequences only; validation selects _K_, _L_, and prediction settings; "
    "frozen configurations get one test evaluation. Stages: (1) identity round trip; (2) VQ, _K_ ∈ "
    "{16, 64, 256, 1024}; (3) RVQ, _K_=256, _L_ ∈ {1, 2, 4, 6}, and _L_=4, _K_ ∈ {16, 64, 256}; "
    "(4) serialized rates; (5) matched intra and inter; (6) loss at 0, 1, 3, 5% (independent and burst, ten "
    "paired seeds) with no, equal, and stage-weighted parity; (7) optional 4×4-luma ablation.",
)

heading(doc, "References")
REFS = [
    "Y. Linde, A. Buzo, and R. M. Gray, “An algorithm for vector quantizer design,” _IEEE Trans. Commun._, vol. 28, no. 1, pp. 84–95, 1980.",
    "C. F. Barnes, S. A. Rizvi, and N. M. Nasrabadi, “Advances in residual vector quantization: A review,” _IEEE Trans. Image Process._, vol. 5, pp. 226–262, 1996.",
    "Xiph.Org Foundation, “Xiph.org video test media,” https://media.xiph.org/video/derf/.",
    "E. S. Schwartz and B. Kallick, “Generating a canonical prefix encoding,” _Commun. ACM_, vol. 7, no. 3, pp. 166–169, 1964.",
    "E. N. Gilbert, “Capacity of a burst-noise channel,” _Bell Syst. Tech. J._, vol. 39, no. 5, pp. 1253–1265, 1960.",
    "Y. Wang and Q.-F. Zhu, “Error control and concealment for video communication: A review,” _Proc. IEEE_, vol. 86, no. 5, pp. 974–997, 1998.",
    "I. S. Reed and G. Solomon, “Polynomial codes over certain finite fields,” _J. Soc. Ind. Appl. Math._, vol. 8, no. 2, pp. 300–304, 1960.",
    "Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli, “Image quality assessment: From error visibility to structural similarity,” _IEEE Trans. Image Process._, vol. 13, no. 4, pp. 600–612, 2004.",
    "G. Bjøntegaard, “Calculation of average PSNR differences between RD-curves,” ITU-T VCEG, Tech. Rep. VCEG-M33, Apr. 2001.",
]
for n, ref in enumerate(REFS, 1):
    q = doc.add_paragraph()
    q.alignment = WD_ALIGN_PARAGRAPH.LEFT
    f = q.paragraph_format
    f.left_indent = Inches(0.25)
    f.first_line_indent = Inches(-0.25)
    f.space_before = f.space_after = Pt(0)
    f.line_spacing = 1.0
    f.tab_stops.add_tab_stop(Inches(0.25))
    add_marked(q, f"[{n}]\t" + ref, size=7)

OUT.parent.mkdir(parents=True, exist_ok=True)
doc.save(OUT)
print(OUT)
