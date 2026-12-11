"""Build the consolidated RVQ video-compression proposal as a .docx.

Consolidation rule: every idea has exactly one home.

  concept of VQ / RVQ ............ Introduction
  intra vs inter (what they are) .. Introduction;  (how they work) Methodology
  data and splits ................. Introduction (sequences + roles)
  block geometry, 8x8 vs 4x4 ...... Methodology / Data and block representation
  bitstream contents .............. Methodology / Serialization and decoding
  rate accounting ................. Evaluation / Metrics
  hedging about outcomes .......... Evaluation lead-in
  staged experiment plan .......... Evaluation / Experimental protocol

Figure 1 (proposal/figures/rvq-pipeline-proposal.png, drawn by
scripts/render_proposal_figure.py) carries the overall flow, so the Methodology
prose records only the design choices the figure cannot show. To change the
figure, rerun the render script, then this one.
"""
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "docx" / "rvq_video_compression_proposal_consolidated.docx"
# Proposal-level figure drawn by scripts/render_proposal_figure.py. The detailed
# block-level diagram (rvq-pipeline-overview.jpg) is kept for the midterm report.
FIGURE = ROOT / "proposal" / "figures" / "rvq-pipeline-proposal.png"
FIGURE_WIDTH_IN = 7.0  # text width is 7.06 in

TITLE = "Rate Distortion, Complexity, and Loss Resilience in Multistage RVQ Video Compression"
FONT = "Aptos"
FONT_DISPLAY = "Aptos Display"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def set_fonts(element_rpr, name):
    fonts = element_rpr.rFonts
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(attr), name)


def set_run_font(run, name=FONT, size=10.5, bold=None, italic=None):
    run.font.name = name
    set_fonts(run._element.get_or_add_rPr(), name)
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor(0, 0, 0)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def spacing(p, after=6, before=0, line=1.08):
    fmt = p.paragraph_format
    fmt.space_before = Pt(before)
    fmt.space_after = Pt(after)
    fmt.line_spacing = line


def body(doc, text, after=7):
    p = doc.add_paragraph(style="Body Text")
    p.add_run(text)
    spacing(p, after=after)
    return p


def question(doc, text, hypothesis):
    p = doc.add_paragraph(style="List Number")
    p.add_run(text).bold = True
    spacing(p, after=2)
    p.paragraph_format.keep_with_next = True
    h = doc.add_paragraph(style="Body Text")
    h.paragraph_format.left_indent = Inches(0.28)
    h.add_run(hypothesis)
    spacing(h, after=6)


def bullet(doc, text):
    p = doc.add_paragraph(text, style="List Bullet")
    spacing(p, after=2)
    return p


def add_figure(doc):
    if not FIGURE.exists():
        raise FileNotFoundError(f"Figure 1 is referenced in the text but missing: {FIGURE}")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True  # keep picture and caption together
    pic = p.add_run().add_picture(str(FIGURE), width=Inches(FIGURE_WIDTH_IN))
    pic._inline.docPr.set(
        "descr",
        "Proposed pipeline: offline fitting of frozen RVQ codebooks and Huffman tables; online "
        "preprocessing, intra or inter prediction, multi-stage RVQ, Huffman coding and packetization; a "
        "simulated lossy channel with 0 to 5 percent packet loss; decoding from the longest surviving "
        "stage prefix with concealment; and evaluation against the original video.",
    )
    spacing(p, after=2)

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(cap.add_run("Figure 1. "), size=9, bold=True)
    set_run_font(
        cap.add_run(
            "Proposed pipeline. Offline training (top) fits the frozen RVQ codebooks and Huffman tables "
            "shared by encoder and decoder; the online codec encodes in intra or inter mode, serializes "
            "and packetizes the stream, sends it through a simulated lossy channel, and decodes from the "
            "packets that arrive, scored against the original video."
        ),
        size=9,
    )
    spacing(cap, after=8)


# --------------------------------------------------------------------------- #
# document setup
# --------------------------------------------------------------------------- #
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.top_margin = sec.bottom_margin = Inches(0.7)
sec.left_margin = sec.right_margin = Inches(0.72)

for name, size in (("Normal", 10.5), ("Body Text", 10.5)):
    st = doc.styles[name]
    st.font.name = FONT
    set_fonts(st.element.get_or_add_rPr(), FONT)
    st.font.size = Pt(size)
    st.font.color.rgb = RGBColor(0, 0, 0)

for name, size in (("Title", 20), ("Heading 1", 14), ("Heading 2", 12)):
    st = doc.styles[name]
    st.font.name = FONT_DISPLAY
    set_fonts(st.element.get_or_add_rPr(), FONT_DISPLAY)
    st.font.size = Pt(size)
    st.font.bold = True
    st.font.color.rgb = RGBColor(0, 0, 0)
    if name != "Title":
        st.paragraph_format.keep_with_next = True
        st.paragraph_format.space_before = Pt(10 if name == "Heading 1" else 8)
        st.paragraph_format.space_after = Pt(4)

doc.core_properties.title = TITLE
doc.core_properties.author = ""
doc.core_properties.subject = "11-755 Machine Learning for Signal Processing"

# --------------------------------------------------------------------------- #
# title block
# --------------------------------------------------------------------------- #
p = doc.add_paragraph(style="Title")
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.add_run(TITLE)
spacing(p, after=4)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
set_run_font(p.add_run("11-755 Machine Learning for Signal Processing"), bold=True)
spacing(p, after=10)

# --------------------------------------------------------------------------- #
# abstract: the study in brief; no concept re-explanation
# --------------------------------------------------------------------------- #
doc.add_heading("Abstract", level=1)
body(
    doc,
    "This project studies classical, non-neural video compression with vector quantization (VQ) and "
    "residual vector quantization (RVQ), in which each added stage quantizes the error left by the "
    "stages before it. We build a reproducible codec for public CIF sequences in YUV420 and compare "
    "single-stage VQ with intra- and inter-frame RVQ across codebook sizes and stage counts, including "
    "reconstruction from partial stage prefixes, and test when motion-compensated inter coding improves "
    "on intra coding. Canonical Huffman coding produces a real serialized stream, so rate–distortion "
    "results reflect measured bytes rather than theoretical index rates. The stream is then packetized "
    "and sent through a simulated lossy channel to measure how gracefully quality degrades and whether "
    "protecting early RVQ stages more strongly helps. We evaluate PSNR-Y, SSIM-Y, bitrate, loss "
    "resilience, storage, runtime, and memory. The aim is a controlled characterization of where "
    "multistage RVQ helps, where its returns diminish, what it costs, and how it degrades under loss.",
)
p = doc.add_paragraph()
set_run_font(p.add_run("Keywords: "), bold=True)
set_run_font(
    p.add_run(
        "vector quantization, residual vector quantization, video compression, rate distortion, "
        "motion compensation, packet loss"
    )
)
spacing(p, after=8)

# --------------------------------------------------------------------------- #
# introduction: concepts, data, central question (each stated once)
# --------------------------------------------------------------------------- #
doc.add_heading("Introduction", level=1)
body(
    doc,
    "Video carries substantial spatial and temporal redundancy, so storing or transmitting every pixel "
    "is wasteful. VQ replaces an image block with the index of its nearest codeword in a learned "
    "codebook, an interpretable classical baseline, although one codeword may leave considerable "
    "error. RVQ chains several codebooks: the first stage gives a coarse approximation and each later "
    "stage quantizes what the earlier stages left behind, so reconstruction improves progressively as "
    "stages are added.",
)
body(
    doc,
    "RVQ can operate in two modes. Intra mode quantizes blocks of the current frame directly. Inter "
    "mode first predicts each block from a previously reconstructed frame and quantizes the prediction "
    "residual. Because each RVQ stage refines the ones before it, the stages form a natural priority "
    "order for transmission: losing an early stage should hurt more than losing a later refinement. "
    "This motivates testing the codec over a lossy packet network, not only at zero loss.",
)
body(
    doc,
    "The experiments use public CIF (352 × 288) sequences in YUV420 format from the Xiph collection. "
    "Akiyo, News, and Mother & Daughter train the codebooks and entropy tables; Hall Monitor is used "
    "for validation; Foreman and Football are held out for final evaluation. Together they range from "
    "nearly static scenes to fast motion. Our central questions are whether multistage RVQ offers a "
    "better measured rate–distortion and complexity trade-off than single-stage VQ, under which "
    "motion and configuration conditions that advantage appears, and how gracefully the stream "
    "degrades when packets are lost.",
)

# --------------------------------------------------------------------------- #
# methodology: only the design choices Figure 1 cannot show
# --------------------------------------------------------------------------- #
doc.add_heading("Proposed Methodology", level=1)
body(
    doc,
    "The system separates offline model fitting from the online codec (Figure 1). Training sequences "
    "supply block and residual samples for stagewise Lloyd/k-means codebook training and for fitting "
    "canonical Huffman tables; the resulting frozen models are shared by encoder and decoder. Online, "
    "each input sequence is preprocessed, coded in intra or inter mode by a shared L-stage RVQ encoder "
    "(L = 1 is the single-stage VQ baseline), serialized and packetized, sent through a simulated lossy "
    "channel, decoded from whatever arrives, and evaluated against the original. The subsections below "
    "record only the design choices that the figure cannot show.",
)

doc.add_heading("Data and block representation", level=2)
body(
    doc,
    "Each YUV420 frame is split into a full-resolution luma plane Y and Cb and Cr planes at half the "
    "width and height. The primary codec uses non-overlapping 8 × 8 luma blocks, flattened to "
    "64-element vectors, and 4 × 4 blocks (16 elements) for each chroma plane. These two sizes "
    "do not compete: under 4:2:0 subsampling, one 8 × 8 luma block and its 4 × 4 Cb and Cr "
    "blocks cover the same image region, so a CIF frame yields 1,584 aligned block triples. Because "
    "the vectors differ in dimension, luma and chroma use separate codebooks. Development begins with "
    "luma and extends to chroma once the luma pipeline is validated. Samples are level-shifted by "
    "−128 before quantization; the decoder adds 128 and clips to the 8-bit range after "
    "reconstruction.",
)
body(
    doc,
    "The genuine block-size question is therefore the luma size, and we fix 8 × 8 as the primary "
    "setting. It gives one index and one motion vector per 64 pixels and a quarter as many blocks to "
    "search and encode as 4 × 4. A 4 × 4 luma block (16 elements) may adapt better to local "
    "detail and motion, but at the same K and L it emits four times as many indices per frame before "
    "entropy coding, so the two sizes are compared at matched measured bitrate rather than matched "
    "(K, L). This comparison is a secondary, luma-only ablation, run once the baseline and main "
    "comparisons are complete.",
)

# Figure 1 sits after the first subsection so that it follows the text that
# introduces it and never strands a half-empty page 1 (it is ~5 in tall).
add_figure(doc)

doc.add_heading("Quantization and prediction", level=2)
body(
    doc,
    "VQ assigns each vector to its nearest codeword under squared Euclidean distance. RVQ repeats this "
    "on the remaining residual at every stage, using a separately trained codebook per stage, and the "
    "decoder sums the codewords selected by the received indices. Any prefix of stages is therefore "
    "decodable. Codebooks are frozen after training.",
)
body(
    doc,
    "In intra mode the RVQ input is the level-shifted current block. In inter mode, integer-pixel "
    "motion estimation searches the previous reconstructed frame, motion compensation forms the "
    "prediction, and RVQ encodes the current block minus that prediction. Encoder and decoder both "
    "predict from reconstructed frames so that their loops stay synchronized.",
)

doc.add_heading("Serialization, channel, and decoding", level=2)
body(
    doc,
    "Canonical Huffman tables fitted to training indices code the RVQ indices, which are serialized "
    "with motion vectors and mode and frame headers into the measured bitstream. The bitstream is "
    "split into packets by frame, plane, and RVQ stage and passed through a simulated channel that "
    "drops packets independently or in bursts at loss rates from 0 to 5%. Optional Reed–Solomon "
    "parity packets allow no protection, equal protection, and stage-weighted protection to be "
    "compared.",
)
body(
    doc,
    "The decoder uses the longest surviving prefix of RVQ stages for each block and falls back to "
    "temporal-copy concealment when even the first stage is lost. Intact blocks add any "
    "motion-compensated prediction to inter-coded residuals before the +128 shift, clipping, and "
    "reassembly of the YUV planes (Figure 1, steps 4–6).",
)

# --------------------------------------------------------------------------- #
# evaluation: questions, metrics, protocol
# --------------------------------------------------------------------------- #
doc.add_heading("Evaluation Research Questions and Hypotheses", level=1)
body(
    doc,
    "Four research questions structure the evaluation. Each hypothesis is an expectation rather than a "
    "promised outcome; a result in which overhead or complexity removes the expected advantage would "
    "still show where classical RVQ succeeds or fails.",
)
question(
    doc,
    "Does multistage RVQ improve the measured rate–distortion trade-off over single-stage VQ?",
    "Later stages should refine the error left by earlier ones, but the gain may be offset by "
    "additional index bits, codebook storage, and search cost.",
)
question(
    doc,
    "How do stage count and codebook size affect quality, progressive reconstruction, and complexity?",
    "More stages or codewords should reduce quantization error, with diminishing returns from later "
    "stages. Quality and rate are measured after every available stage rather than assuming a fixed "
    "residual-decay pattern, so each stage prefix is also a usable reconstruction.",
)
question(
    doc,
    "When does inter-frame prediction improve on intra-frame coding?",
    "Inter coding should help most when motion is predictable and adjacent frames are similar. Its "
    "advantage may shrink on fast or irregular motion, where prediction error, motion-vector overhead, "
    "and runtime grow.",
)
question(
    doc,
    "How does quality degrade under packet loss, and does protecting earlier RVQ stages more strongly "
    "help?",
    "Losing an early stage should cost more than losing a later refinement, so stage-weighted "
    "protection should beat equal protection at the same transmitted bytes, especially under burst "
    "loss, although content and packet grouping may produce regimes where it does not. Parity also "
    "spends bits that could have bought source quality, so at zero loss the unprotected stream should "
    "win, with a loss rate beyond which parity pays off that depends on motion and inter-frame error "
    "propagation.",
)

doc.add_heading("Metrics", level=2)
body(
    doc,
    "The primary quality metric is sequence-level PSNR-Y computed from pooled luma squared error. Mean "
    "frame SSIM-Y and per-frame traces add structural and temporal views, and Cb and Cr quality are "
    "reported separately once chroma is coded. Under packet loss, quality is reported against loss rate "
    "and averaged over paired channel seeds, together with the usable stage prefix.",
)
body(
    doc,
    "Rate is measured on the actual serialized stream in bits per pixel and kilobits per second, "
    "covering indices, motion vectors, headers, padding, and any parity, counted as transmitted. "
    "Frozen codebooks and entropy tables are "
    "shared bootstrap metadata, reported separately and counted once per sequence. Per-sequence "
    "rate–distortion curves are reported, with BD-rate only when at least four valid points share a "
    "quality interval.",
)
body(
    doc,
    "Computational cost comprises training time, per-frame encoding and decoding time, peak memory, and "
    "codebook and entropy-table storage. Hardware, thread count, seed, and configuration and artifact "
    "hashes are logged for every run.",
)

doc.add_heading("Experimental protocol", level=2)
body(
    doc,
    "Codebooks and Huffman tables are fitted on the training sequences only. Validation selects stage "
    "count, codebook size, and prediction settings; the chosen configurations are then frozen for a "
    "single final evaluation on the held-out sequences. Three training initializations (seeds 0, 1, "
    "and 2) are run per codebook, and the one with the lowest training distortion is kept without "
    "consulting test data.",
)
p = body(doc, "", after=3)
set_run_font(p.add_run("Experiments proceed in stages, each adding one component while all other settings stay matched:"), bold=True)
p.paragraph_format.keep_with_next = True
bullet(doc, "Identity round trip: split and reassemble blocks without quantization to verify exactness.")
bullet(doc, "Single-stage VQ with K ∈ {16, 64, 256, 1024}.")
bullet(doc, "RVQ with K = 256 and L ∈ {1, 2, 4, 6}, plus a codebook ablation at L = 4 with K ∈ {16, 64, 256}.")
bullet(doc, "Canonical Huffman serialization, so that reported rates are measured bytes.")
bullet(doc, "Intra- and inter-frame coding in otherwise matched configurations, so that differences are attributable to temporal prediction.")
bullet(
    doc,
    "Packetized transmission at 0, 1, 3, and 5% loss under independent and burst models, with ten "
    "paired channel seeds so that every protection policy faces identical loss patterns; a "
    "rate-matched comparison asks whether the parity bytes would be better spent on source quality.",
)
bullet(doc, "Optional luma-only 4 × 4 block ablation at matched bitrate, if time allows.")

# final pass: consistent fonts, widow control
for para in doc.paragraphs:
    for run in para.runs:
        if run.font.name is None:
            set_run_font(run, size=run.font.size.pt if run.font.size else 10.5)
    para.paragraph_format.widow_control = True

OUT.parent.mkdir(parents=True, exist_ok=True)
doc.save(OUT)
print(OUT)
