const fs = require("fs");
const path = require("path");
const {
  AlignmentType,
  BorderStyle,
  Document,
  Footer,
  HeadingLevel,
  PageNumber,
  Packer,
  Paragraph,
  ShadingType,
  Table,
  TableCell,
  TableLayoutType,
  TableRow,
  TextRun,
  WidthType,
} = require("docx");

const outputPath = path.resolve(
  __dirname,
  "..",
  "output",
  "docx",
  "rvq_video_compression_proposal_full_draft.docx",
);

const COLORS = {
  navy: "183B56",
  blue: "2E6F95",
  teal: "2C7A7B",
  paleBlue: "EAF3F8",
  paleTeal: "E8F5F2",
  paleGold: "FFF7E3",
  paleGray: "F4F6F7",
  rule: "8EA6B5",
  text: "17232D",
  muted: "53636F",
  white: "FFFFFF",
};

const pageWidth = 12240;
const margin = 1440;
const contentWidth = pageWidth - 2 * margin;

function text(textValue, options = {}) {
  return new TextRun({
    text: textValue,
    font: "Aptos",
    size: 22,
    color: COLORS.text,
    ...options,
  });
}

function paragraph(children, options = {}) {
  return new Paragraph({
    children: Array.isArray(children) ? children : [text(children)],
    alignment: AlignmentType.JUSTIFIED,
    spacing: { after: 125, line: 276 },
    ...options,
  });
}

function sectionHeading(label, pageBreakBefore = false) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_1,
    pageBreakBefore,
    keepNext: true,
    children: [text(label, { bold: true, size: 28, color: COLORS.navy })],
    spacing: { before: pageBreakBefore ? 0 : 210, after: 70, line: 300 },
    border: {
      bottom: { style: BorderStyle.SINGLE, size: 7, color: COLORS.blue, space: 3 },
    },
  });
}

function subheading(label) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_2,
    keepNext: true,
    children: [text(label, { bold: true, size: 23, color: COLORS.blue })],
    spacing: { before: 155, after: 55, line: 260 },
  });
}

function caption(label) {
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    children: [text(label, { italic: true, size: 18, color: COLORS.muted })],
    spacing: { before: 45, after: 145, line: 210 },
  });
}

function boxCell(children, width, fill = COLORS.paleBlue, options = {}) {
  return new TableCell({
    width: { size: width, type: WidthType.DXA },
    shading: { type: ShadingType.CLEAR, fill },
    margins: { top: 95, bottom: 95, left: 85, right: 85 },
    verticalAlign: "center",
    borders: {
      top: { style: BorderStyle.SINGLE, size: 7, color: COLORS.rule },
      bottom: { style: BorderStyle.SINGLE, size: 7, color: COLORS.rule },
      left: { style: BorderStyle.SINGLE, size: 7, color: COLORS.rule },
      right: { style: BorderStyle.SINGLE, size: 7, color: COLORS.rule },
    },
    children: Array.isArray(children) ? children : [children],
    ...options,
  });
}

function arrowCell(symbol, width) {
  return new TableCell({
    width: { size: width, type: WidthType.DXA },
    margins: { top: 20, bottom: 20, left: 0, right: 0 },
    borders: {
      top: { style: BorderStyle.NONE, size: 0, color: COLORS.white },
      bottom: { style: BorderStyle.NONE, size: 0, color: COLORS.white },
      left: { style: BorderStyle.NONE, size: 0, color: COLORS.white },
      right: { style: BorderStyle.NONE, size: 0, color: COLORS.white },
    },
    children: [
      new Paragraph({
        alignment: AlignmentType.CENTER,
        spacing: { after: 0, line: 240 },
        children: [text(symbol, { bold: true, size: 24, color: COLORS.blue })],
      }),
    ],
  });
}

function flowBox(title, detail, width, fill) {
  return boxCell(
    [
      new Paragraph({
        alignment: AlignmentType.CENTER,
        spacing: { after: 25, line: 210 },
        children: [text(title, { bold: true, size: 19, color: COLORS.navy })],
      }),
      new Paragraph({
        alignment: AlignmentType.CENTER,
        spacing: { after: 0, line: 190 },
        children: [text(detail, { size: 17, color: COLORS.muted })],
      }),
    ],
    width,
    fill,
  );
}

const flowWidths = [2100, 300, 2100, 300, 2100, 300, 2100];
const flowDiagram = new Table({
  width: { size: contentWidth, type: WidthType.DXA },
  columnWidths: flowWidths,
  layout: TableLayoutType.FIXED,
  rows: [
    new TableRow({
      cantSplit: true,
      children: [
        flowBox("Source video", "Exact Xiph YUV420 sequences", flowWidths[0], COLORS.paleBlue),
        arrowCell("→", flowWidths[1]),
        flowBox("Preprocessing", "Audit, split, planes and blocks", flowWidths[2], COLORS.paleTeal),
        arrowCell("→", flowWidths[3]),
        flowBox("Intra / inter input", "Pixels or prediction residuals", flowWidths[4], COLORS.paleGold),
        arrowCell("→", flowWidths[5]),
        flowBox("Multi-stage RVQ", "Coarse stage plus refinements", flowWidths[6], COLORS.paleBlue),
      ],
    }),
    new TableRow({
      cantSplit: true,
      children: [
        arrowCell("", flowWidths[0]),
        arrowCell("", flowWidths[1]),
        arrowCell("", flowWidths[2]),
        arrowCell("", flowWidths[3]),
        arrowCell("", flowWidths[4]),
        arrowCell("", flowWidths[5]),
        arrowCell("↓", flowWidths[6]),
      ],
    }),
    new TableRow({
      cantSplit: true,
      children: [
        flowBox("Evaluate", "Rate, quality, recovery and cost", flowWidths[0], COLORS.paleTeal),
        arrowCell("←", flowWidths[1]),
        flowBox("Decode + conceal", "Recover RVQ prefix and reconstruct", flowWidths[2], COLORS.paleBlue),
        arrowCell("←", flowWidths[3]),
        flowBox("Protection + loss", "RS parity through IID / burst channel", flowWidths[4], COLORS.paleGold),
        arrowCell("←", flowWidths[5]),
        flowBox("Entropy + packets", "Huffman indices and stage packets", flowWidths[6], COLORS.paleTeal),
      ],
    }),
  ],
});

function callout(label, statement, fill) {
  return new Table({
    width: { size: contentWidth, type: WidthType.DXA },
    columnWidths: [1450, contentWidth - 1450],
    layout: TableLayoutType.FIXED,
    rows: [
      new TableRow({
        cantSplit: true,
        children: [
          boxCell(
            new Paragraph({
              alignment: AlignmentType.CENTER,
              spacing: { after: 0, line: 230 },
              children: [text(label, { bold: true, size: 20, color: COLORS.navy })],
            }),
            1450,
            fill,
          ),
          boxCell(
            new Paragraph({
              alignment: AlignmentType.LEFT,
              spacing: { after: 0, line: 245 },
              children: [text(statement, { size: 20 })],
            }),
            contentWidth - 1450,
            COLORS.white,
          ),
        ],
      }),
    ],
  });
}

function spacer(points = 75) {
  return new Paragraph({ spacing: { after: points }, children: [] });
}

function simpleCell(value, width, options = {}) {
  return new TableCell({
    width: { size: width, type: WidthType.DXA },
    shading: {
      type: ShadingType.CLEAR,
      fill: options.header ? COLORS.navy : options.alt ? COLORS.paleGray : COLORS.white,
    },
    margins: { top: 65, bottom: 65, left: 80, right: 80 },
    borders: {
      top: { style: BorderStyle.SINGLE, size: 5, color: COLORS.rule },
      bottom: { style: BorderStyle.SINGLE, size: 5, color: COLORS.rule },
      left: { style: BorderStyle.SINGLE, size: 5, color: COLORS.rule },
      right: { style: BorderStyle.SINGLE, size: 5, color: COLORS.rule },
    },
    children: [
      new Paragraph({
        alignment: options.center ? AlignmentType.CENTER : AlignmentType.LEFT,
        spacing: { after: 0, line: 230 },
        children: [
          text(value, {
            bold: options.header || options.bold,
            size: options.header ? 19 : 20,
            color: options.header ? COLORS.white : COLORS.text,
          }),
        ],
      }),
    ],
  });
}

function dataTable(headers, rows, widths) {
  return new Table({
    width: { size: widths.reduce((a, b) => a + b, 0), type: WidthType.DXA },
    columnWidths: widths,
    layout: TableLayoutType.FIXED,
    rows: [
      new TableRow({
        cantSplit: true,
        children: headers.map((header, i) => simpleCell(header, widths[i], { header: true, center: true })),
      }),
      ...rows.map(
        (row, rowIndex) =>
          new TableRow({
            cantSplit: true,
            children: row.map((value, i) =>
              simpleCell(value, widths[i], {
                alt: rowIndex % 2 === 1,
                center: i === 0,
                bold: i === 0,
              }),
            ),
          }),
      ),
    ],
  });
}

const splitTable = dataTable(
  ["Role", "Sequences", "Purpose"],
  [
    ["Training", "Akiyo, News, Mother & Daughter (CIF)", "Fit VQ/RVQ codebooks and entropy tables only"],
    ["Validation", "Hall Monitor (CIF)", "Choose configurations, protection policies and practical runtime limits"],
    ["Final test", "Foreman CIF and Football CIF", "Evaluate frozen choices after development is complete"],
  ],
  [1450, 3400, 4510],
);

const experimentTable = dataTable(
  ["Study", "Question / hypothesis", "Comparison", "Main evidence"],
  [
    ["E0", "Codec correctness", "Identity and zero-loss round trips", "Exact reconstruction and deterministic artifacts"],
    ["E1", "RQ1: compression baseline", "VQ K={16,64,256,1024}; RVQ L={1,2,4,6}", "Measured-byte rate-quality curves"],
    ["E2", "H1: progressive value", "Stage ablation and K/L sensitivity", "Residual error and usable-prefix quality"],
    ["E3", "H2: temporal prediction", "Matched intra versus inter coding", "Rate-quality, runtime and drift after loss"],
    ["E4", "H3: protection allocation", "No protection, equal protection and UEP", "Paired quality under IID and burst loss"],
    ["E5", "H4: budget trade-off", "More source quality versus 10/20/30% parity", "Loss-rate crossover at equal total bitrate"],
    ["E6", "Generalization", "Frozen Foreman and Football tests", "Per-sequence results, uncertainty and failures"],
  ],
  [850, 2250, 3150, 3110],
);

const metricTable = dataTable(
  ["Metric family", "What it answers"],
  [
    ["Pooled PSNR-Y", "Primary reconstruction fidelity from sequence-level luma MSE"],
    ["SSIM-Y and chroma quality", "Whether spatial structure and color are preserved alongside pixel error"],
    ["Transmitted bpp / kbps", "Actual communication cost, including payload, headers, padding, motion, parity and lost packets"],
    ["Recovery and usable prefix", "Which RVQ stages survived and how quickly quality returns after isolated loss"],
    ["Runtime and memory", "Training, encode/decode cost and practical reproducibility"],
    ["BD-rate when estimable", "A curve-level rate-quality summary without extrapolating outside shared quality ranges"],
  ],
  [2600, 6760],
);

const children = [
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { after: 85, line: 360 },
    children: [text("Robust Multi-Stage RVQ Video Compression over Lossy Packet Networks", { bold: true, size: 40, color: COLORS.navy })],
  }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { after: 20, line: 250 },
    children: [text("Adrine Uwera  |  Ramsey Njema  |  Sylvia Kipkemoi", { bold: true, size: 22 })],
  }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { after: 250, line: 220 },
    children: [text("Carnegie Mellon University - 11-755 Machine Learning for Signal Processing", { size: 19, color: COLORS.muted })],
  }),

  sectionHeading("Abstract"),
  paragraph("Modern video contains far more pixel data than is practical to transmit directly. Compression reduces that burden, but an unreliable network creates a second problem: a compact representation can be fragile when important packets disappear. This project studies that tension using a classical, non-neural codec built around vector quantization (VQ) and multi-stage residual vector quantization (RVQ). VQ represents a block with a learned codebook index; RVQ follows the first approximation with additional stages that describe what is still missing. We will apply this idea to both intra-frame pixels and inter-frame prediction residuals, convert the indices into real entropy-coded packets, pass all source and protection packets through controlled loss channels, and reconstruct the video at the receiver. Our main question is whether earlier RVQ stages should receive more protection because later refinements depend on them. We will compare equal and unequal protection at the same total transmitted bitrate and also ask when protection is worth more than using those bits for improved source quality."),
  paragraph([
    text("Keywords: ", { bold: true, color: COLORS.blue }),
    text("video compression, vector quantization, residual vector quantization, packet loss, unequal error protection", { italic: true }),
  ]),

  sectionHeading("1. Introduction"),
  paragraph("A video can be viewed as a sequence of images, but storing or transmitting every pixel in every image is expensive. Neighboring pixels often look alike, many small regions repeat across a frame, and consecutive frames usually share substantial content. Video compression tries to exploit that redundancy: instead of sending every value independently, the encoder sends a smaller description from which the decoder can produce an acceptable reconstruction."),
  paragraph("Vector quantization offers a direct way to build such a description. A small image block is treated as one vector and matched to the closest entry in a learned dictionary, or codebook. The encoder then sends the entry's index rather than all of the original samples. This is attractive for our project because it is explainable, can be implemented without a neural network, and makes the connection between codebook size, rate, distortion and computation visible."),
  paragraph("A single codeword may still leave a large approximation error. RVQ handles this by working progressively. The first stage provides a coarse approximation, the second stage quantizes the error left by the first, and later stages continue refining what remains. This structure gives us both a compression method and an ordered representation: Stage 1 carries the foundation, while the later stages add detail. That ordering motivates our resilience question. If a later packet depends on an earlier stage, then recovering refinement data while losing the foundation may provide little usable value."),
  paragraph("The temporal dimension introduces a separate decision. In intra coding, RVQ works on the current frame's blocks without relying on another frame. In inter coding, the encoder first predicts the current block from a previously reconstructed frame and then applies RVQ to the prediction error. Inter coding may reduce the source rate when motion is predictable, but it can also allow a damaged reference to affect future frames. We therefore treat intra/inter prediction and RVQ refinement as two different parts of the codec rather than calling them two RVQ stages."),
  paragraph("Finally, protection is not free and it is not encryption. Reed-Solomon parity adds recovery information that can reconstruct some missing packets, but those parity packets use the same communication budget and may themselves be lost. The scientific problem is therefore a resource-allocation problem: for a fixed total number of transmitted bits, how much should describe the video, how much should protect it, and where should that protection be placed?"),

  sectionHeading("2. Research Questions and Hypotheses"),
  paragraph("The proposal is organized around four questions. Each question has a corresponding hypothesis, but the experiments are designed so that a negative or content-dependent answer is still informative."),
  callout("RQ1 / H1", "How does progressive RVQ compare with a single-stage VQ baseline? We expect additional stages to reduce residual error, with diminishing improvements as the residual becomes smaller.", COLORS.paleBlue),
  spacer(),
  callout("RQ2 / H2", "How does temporal prediction change the trade-off? We expect inter RVQ to improve rate-quality performance for predictable motion, while high-motion sequences and lost reference frames reduce that advantage and increase error propagation.", COLORS.paleTeal),
  spacer(),
  callout("RQ3 / H3", "At one source stream and parity budget, does stage-aware unequal protection outperform equal protection? We expect stronger protection of earlier RVQ stages to improve expected quality, especially during burst loss, but not necessarily for every sequence or grouping.", COLORS.paleGold),
  spacer(),
  callout("RQ4 / H4", "At the same total transmitted bitrate, when is protection better than source quality? We expect unprotected higher-quality coding to win at zero loss, with a crossover toward protected coding as losses become more frequent or more bursty.", COLORS.paleBlue),
  spacer(120),
  paragraph("These hypotheses define the claims we are willing to test. We are not assuming that RVQ stages decay geometrically, that concealment always improves quality, or that unequal protection must win. The intended contribution is a controlled answer explaining where the hypotheses hold, where they fail and why."),

  sectionHeading("3. Data", true),
  subheading("3.1 Sequence selection and split"),
  paragraph("We use exact CIF variants from the public Xiph video collection. These sequences are small enough for repeated classical-codec experiments but still provide varied faces, camera motion, background motion and texture. The split is made by sequence before blocks are sampled, preventing the same scene from appearing in training and evaluation."),
  splitTable,
  caption("Table 1. Sequence-disjoint data roles."),
  paragraph("Football is the primary stress sequence because its frame-to-frame luma change is substantially larger than the training clips. Foreman provides a second held-out sequence with meaningful motion. We use those observations to describe the data, not to select codebooks or protection policies."),

  subheading("3.2 What a YUV420 frame contains"),
  paragraph("The source files are 8-bit YUV420 video, using YUV as the common shorthand for digital YCbCr. Each frame contains a full-resolution Y plane carrying luma, or brightness structure, and two chroma planes, Cb and Cr, carrying color differences. For a 352x288 CIF frame, Y has 352x288 samples while Cb and Cr each have 176x144 samples. The lower chroma resolution reflects the fact that visual perception is generally more sensitive to brightness structure than to fine color detail."),
  paragraph("Our primary luma representation uses non-overlapping 8x8 Y blocks. Because YUV420 halves the chroma resolution horizontally and vertically, the same spatial region corresponds to one 4x4 Cb block and one 4x4 Cr block. Luma-only development is useful for debugging and the main PSNR-Y metric, but any reconstruction described as complete color video will explicitly encode all three planes rather than copying reference chroma."),

  subheading("3.3 Data pipeline and preprocessing"),
  paragraph("Downloaded files remain immutable in data/raw. A committed manifest records the exact filename, source URL, dimensions, rational frame rate, chroma format, bit depth, frame count and SHA-256 hash. The audit reads the Y4M header, counts frames rather than assuming a default duration, checks the expected metadata and produces preview frames. We preserve native timing and use the same canonical decoded references for every codec comparison."),
  paragraph("For training, frames are converted into deterministic plane and block arrays with sequence and frame identifiers. Luma blocks are shifted by 128 so that their values are centered around zero; the decoder adds 128 after reconstruction. Smoke tests use 4,096 balanced training blocks, followed by approximately 30,000 blocks for initial full training. Sampling remains balanced across the training sequences so that one clip does not dominate the codebook simply because it contributes more similar blocks."),
  paragraph("The data audit currently covers all six declared files and 1,760 total frames. Simple exploratory statistics show a useful motion range: Akiyo has a temporal luma mean absolute difference of about 0.70, Hall Monitor about 2.65, Foreman about 8.28 and Football about 16.82. These numbers are descriptive indicators rather than final quality measurements."),

  sectionHeading("4. Proposed Methodology"),
  paragraph("The proposed system follows the same end-to-end story as the original draft: start from a source video, produce a compact representation, transmit it through a lossy channel and reconstruct it at the receiver. The refined pipeline below separates the representation, compression and resilience decisions so that each can be tested independently."),
  flowDiagram,
  caption("Figure 1. Proposed video compression and transmission pipeline."),

  subheading("4.1 Identity and single-stage VQ baselines"),
  paragraph("We begin with an identity harness that splits a frame into blocks and puts it back together without quantization. This must reproduce the input exactly and catches alignment, plane-order and clipping mistakes before compression is introduced. The first compression anchor is single-stage VQ on level-shifted 8x8 luma blocks. Codebooks are trained with a transparent Lloyd/LBG-style assignment and centroid update procedure, using three deterministic initializations and retaining the model with the lowest training distortion. Empty clusters, convergence and selected seeds are recorded."),
  paragraph("For each block, the encoder searches for the nearest codeword using squared Euclidean distance and sends the codeword index. The first rate values are theoretical index rates, but claims will only use actual serialized bytes after entropy coding and all overhead are available. We test multiple codebook sizes to expose the basic rate-quality and computation trade-off."),

  subheading("4.2 Intra-frame multi-stage RVQ"),
  paragraph("Intra RVQ starts from a current-frame block. Stage 1 chooses the codeword that best approximates the level-shifted pixels. The encoder subtracts that approximation, passes the remaining error to Stage 2, and repeats for the chosen number of stages. The decoder adds the selected stage codewords and restores the level shift. Each refinement codebook reserves a zero codeword, allowing a stage to leave the residual unchanged if none of its learned corrections help. We verify that residual squared error does not increase before final rounding and clipping."),
  paragraph("We will measure each stage's contribution rather than assuming a fixed decay pattern. Because the representation is progressive, the stream is organized so that each stage can be identified and packetized separately. This also lets the evaluator reconstruct after Stage 1, after Stages 1-2 and so on, producing stage-ablation curves and a direct measure of usable prefixes after packet loss."),

  subheading("4.3 Entropy coding and a real stream"),
  paragraph("Raw indices are not yet a realistic compressed stream. We therefore fit canonical Huffman tables on training indices only and serialize the stage streams. All possible symbols remain representable even if a particular symbol is rare or absent during table fitting. The decoder must reproduce indices bit exactly and reject truncated payloads. Byte accounting separates index payload, entropy tables, codebooks, headers and padding so that theoretical index rates are not mistaken for transmitted rates."),

  subheading("4.4 Predictive inter RVQ"),
  paragraph("Inter coding uses temporal similarity before RVQ. For each current block, the encoder searches a plus-or-minus 16-pixel window in the previous reconstructed reference and chooses an integer-pixel match by sum of absolute differences. The current block minus that prediction becomes the signal given to the inter residual codebooks. Motion vectors are transmitted with the base-layer information because the residual cannot be interpreted without the prediction."),
  paragraph("A critical closed-loop rule is that the encoder uses its own reconstructed reference, not the untouched original frame. The decoder has only reconstructed frames, so using the same references keeps the two sides synchronized. We begin with GOP length eight: an intra frame resets the prediction chain, followed by predictive frames. Separate intra and inter codebooks are preferred because pixels and prediction errors have different distributions."),

  subheading("4.5 Color reconstruction"),
  paragraph("After the luma path is stable, the same explicit coding contract is extended to Cb and Cr using their corresponding 4x4 blocks. Quality and rate are reported by plane as well as through the total stream. Copying chroma from the reference would produce an attractive preview but would not constitute complete video compression, so it is excluded from final color results."),

  subheading("4.6 Packetization, protection and loss"),
  paragraph("Entropy-coded data are divided into independently interpretable packets with no more than 1,200 payload bytes. Packet headers identify the frame, plane, RVQ stage, block range, payload length and forward-error-correction group. Packet order, boundaries, headers, padding and buffering remain fixed in paired protection comparisons."),
  paragraph("Systematic Reed-Solomon erasure coding produces parity packets. The ordinary source packets are still transmitted directly, and the parity packets provide enough independent information to recover a limited number of erased packets from a group. Protection packets are not privileged: they pass through the same channel and can be lost. If too many source and parity packets disappear, recovery fails explicitly rather than silently substituting data."),
  paragraph("For four RVQ stages, equal protection distributes a fixed parity budget in proportion to stage packet counts. Stage-aware UEP applies weights 8:4:2:1 before deterministic largest-remainder allocation. Both policies transmit exactly the same total bytes. A second experiment holds total rate fixed but allows the unprotected codec to spend the parity budget on a higher-quality source representation; this addresses whether protection is useful at all, not merely how a chosen protection budget should be distributed."),
  paragraph("We simulate independent erasures at 0, 1, 3 and 5 percent and a two-state Gilbert burst process. Burst length and one-frame buffering are explicit variables. If a refinement stage is missing, the decoder uses the longest available consecutive prefix. If base information is missing, it copies the co-located block from the previous decoded frame, or uses a neutral value when no reference exists. Concealment remains fixed across policies so it cannot explain a protection difference."),

  subheading("4.7 Constrained RVQ as secondary work"),
  paragraph("The main study uses ordinary distortion-trained RVQ followed by entropy coding. Entropy-constrained RVQ is conceptually different because estimated code length influences assignments and codebook training. It may improve the rate-quality trade-off, but it also adds optimization and synchronization complexity. We keep it as a secondary extension only after the ordinary codec, rate accounting and protection study are complete."),

  sectionHeading("5. Experiment Plan"),
  paragraph("The experiments are staged rather than run as one large Cartesian product. Each stage has an acceptance gate, and later experiments depend on the earlier gate being correct. This keeps implementation failures from being confused with research results."),
  experimentTable,
  caption("Table 2. Staged experiments and the questions they answer."),

  subheading("5.1 Correctness and baseline studies"),
  paragraph("The first experiments establish exact identity reconstruction, metric sanity on synthetic errors, nearest-codeword agreement with brute force, deterministic ties, zero-residual and constant-block behavior, entropy round trips, and zero-loss equivalence between packetized and unpacketized decoding. FEC tests recover within supported erasure capacity and fail clearly beyond it. These checks are prerequisites, not headline results."),
  paragraph("Baseline rate-quality studies then vary VQ codebook size and RVQ stage count. The initial matrix uses VQ K={16,64,256,1024} and RVQ K=256 with L={1,2,4,6}; a smaller K ablation at L=4 tests codebook sensitivity. The main luma baseline uses 8x8 blocks. If time permits, a rate-matched 4x4 luma ablation tests whether improved local adaptation justifies its larger index overhead."),

  subheading("5.2 Intra/inter and stage-importance studies"),
  paragraph("The intra/inter comparison holds block representation, entropy accounting and operating point selection as closely matched as possible. We expect inter prediction to help low- and moderate-motion sequences more than Football. Controlled isolated losses measure how corruption propagates through predictive references and how an intra refresh resets the trajectory."),
  paragraph("Stage importance is evaluated in two ways. First, no-loss stage ablations reconstruct each available prefix and measure the incremental quality per stage. Second, controlled packet losses remove selected stage packets while leaving others unchanged. We report useful prefix recovery rather than only the number of packets recovered, because a late refinement packet may be unusable if an earlier dependency is absent."),

  subheading("5.3 Main resilience and budget studies"),
  paragraph("The central resilience experiment fixes an L=4, K=256 source stream and compares equal protection with 8:4:2:1 UEP using the same parity bytes. Loss traces are paired by channel seed so the two policies experience the same erasures. Ten seeds are used for each nonzero loss setting; deterministic zero-loss configurations run once."),
  paragraph("The budget study then compares protected lower-source-rate streams with unprotected higher-source-rate streams at the same total transmitted bpp. Parity budgets of 10, 20 and 30 percent reveal the crossover between nominal source quality and resilience. Burst lengths of 2, 5 and 10 packets test whether conclusions change as losses become more concentrated. Validation sequences select settings; Foreman and Football are evaluated only after the configuration is frozen."),

  sectionHeading("6. Metrics and Interpretation"),
  paragraph("No single score captures compression quality, communication cost and recovery behavior, so the evaluation uses a small set of complementary measures. The primary claim will be made with pooled sequence luma PSNR at a declared total transmitted rate. Other metrics explain why a policy succeeds or fails."),
  metricTable,
  caption("Table 3. Metric families and their interpretation."),
  paragraph("Sequence PSNR-Y is computed by pooling squared luma error across the sequence before applying the logarithm. Mean frame PSNR is retained under a different label. Robustness results report the mean across paired channel seeds and a 95 percent bootstrap interval over those seeds; this interval describes channel variability, not generalization to all possible videos. Recovery after an isolated loss is declared only after three consecutive frames return within 1 dB of the no-loss trajectory; cases that never recover within the clip are reported as censored."),
  paragraph("BD-rate is used only when each sequence has at least four distinct monotone operating points and a shared quality interval. We will show the underlying rate-quality curves, state the interpolation method and report 'not estimable' rather than extrapolating. Lost packets still count as transmitted bits, as do headers, padding, codebooks, entropy tables, motion information and parity."),

  sectionHeading("7. Current Feasibility, Scope and Risks"),
  paragraph("The data and implementation groundwork indicates that the study is feasible. All six sequences have been downloaded and audited; the block/Y4M path, VQ/RVQ training, Huffman coding, packet structures, loss models, motion prediction, metrics and systematic erasure recovery have deterministic tests. Early block-level validation shows improving reconstruction with larger codebooks and an additional residual stage, but these values use sampled blocks and theoretical index rates. They are engineering evidence, not final codec results."),
  paragraph("The committed scope is non-neural intra and inter RVQ, explicit Y/Cb/Cr coding, real entropy-coded streams, packet loss, Reed-Solomon equal and unequal protection, and fixed temporal concealment. Wyner-Ziv or hash coding, LDPC, arithmetic coding, Kalman concealment and network emulation are deferred. Entropy-constrained RVQ is secondary. If time slips, we remove optional sensitivity studies before compromising codec correctness, equal-byte comparisons or held-out evaluation."),
  paragraph("Important risks include insufficient training diversity, high-dimensional codebook cost, visible block boundaries, motion-search runtime, small FEC groups, burst alignment with packet order and limited content generalization from two test sequences. We address these with sequence-disjoint splits, restart and convergence logs, runtime measurements, explicit group accounting, paired traces, per-sequence reporting and restrained claims."),

  sectionHeading("8. Team Plan and Deliverables"),
  paragraph("Adrine leads VQ/RVQ training, codebooks, encoder correctness and stage diagnostics. Ramsey leads the data pipeline, decoder, motion prediction, concealment and metrics. Sylvia leads entropy serialization, packetization, channel simulation, FEC and experiment orchestration. Interface changes receive a teammate review, and reviews rotate so that integration knowledge is shared."),
  paragraph("The November 14 midpoint report will contain the expanded literature review, measured-byte baselines, complete methodology and initial results. The following weeks integrate inter and color coding, execute the main protection study and then freeze settings for held-out evaluation. The final report and ten-minute video are due December 3, with recording planned before the final day."),

  sectionHeading("9. Expected Contribution"),
  paragraph("The expected contribution is not a new RVQ or error-correcting code. It is a careful, reproducible codec study that connects progressive source representation to stage importance under loss. A successful project will establish a correct baseline, a fair total-rate comparison and a defensible explanation of where stage-aware protection helps, where it does not and how motion, burst structure and parity budget change the answer. A negative UEP result remains a useful research outcome if the experiment makes the failure mode clear."),

  sectionHeading("Selected Literature Grounding"),
  paragraph("Linde, Y., Buzo, A., and Gray, R. M. (1980). An Algorithm for Vector Quantizer Design. IEEE Transactions on Communications, 28(1), 84-95."),
  paragraph("Barnes, C. F., Rizvi, S. A., and Nasrabadi, N. M. (1996). Advances in Residual Vector Quantization: A Review. IEEE Transactions on Image Processing, 5(2), 226-262."),
  paragraph("Ihidoussene, D., Lecuire, V., and Lepage, F. (2002). An Unequal Error Protection Using Reed-Solomon Codes for Real-Time MPEG Video Stream. High Speed Networks and Multimedia Communications."),
  paragraph("Yajnik, M., Moon, S., Kurose, J., and Towsley, D. (1999). Measurement and Modelling of the Temporal Dependence in Packet Loss. IEEE INFOCOM."),
  paragraph("Wang, Y., and Zhu, Q.-F. (1998). Error Control and Concealment for Video Communication: A Review. Proceedings of the IEEE, 86(5), 974-997."),
  paragraph("Wang, Z., Bovik, A. C., Sheikh, H. R., and Simoncelli, E. P. (2004). Image Quality Assessment: From Error Visibility to Structural Similarity. IEEE Transactions on Image Processing, 13(4), 600-612."),
];

const doc = new Document({
  styles: {
    default: {
      document: { run: { font: "Aptos", size: 22, color: COLORS.text } },
    },
  },
  sections: [
    {
      properties: {
        page: {
          size: { width: 12240, height: 15840 },
          margin: { top: 1080, right: margin, bottom: 1080, left: margin },
        },
      },
      footers: {
        default: new Footer({
          children: [
            new Paragraph({
              alignment: AlignmentType.CENTER,
              spacing: { before: 60, after: 0 },
              children: [
                text("RVQ Video Compression Proposal Draft  |  ", { size: 17, color: COLORS.muted }),
                new TextRun({ children: [PageNumber.CURRENT], font: "Aptos", size: 17, color: COLORS.muted }),
              ],
            }),
          ],
        }),
      },
      children,
    },
  ],
});

fs.mkdirSync(path.dirname(outputPath), { recursive: true });
Packer.toBuffer(doc).then((buffer) => {
  fs.writeFileSync(outputPath, buffer);
  process.stdout.write(`${outputPath}\n`);
});
