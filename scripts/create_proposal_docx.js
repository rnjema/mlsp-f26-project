const fs = require("fs");
const path = require("path");
const {
  AlignmentType,
  BorderStyle,
  Document,
  HeadingLevel,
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
  "rvq_video_compression_proposal_draft.docx",
);

const COLORS = {
  navy: "183B56",
  blue: "2E6F95",
  pale: "EAF3F8",
  paleAlt: "F5F8FA",
  rule: "8EA6B5",
  text: "17232D",
  muted: "53636F",
  white: "FFFFFF",
};

const pageWidth = 12240;
const margin = 720;
const contentWidth = pageWidth - 2 * margin;

function run(text, options = {}) {
  return new TextRun({
    text,
    font: "Aptos",
    size: 19,
    color: COLORS.text,
    ...options,
  });
}

function body(children, options = {}) {
  return new Paragraph({
    children: Array.isArray(children) ? children : [run(children)],
    alignment: AlignmentType.JUSTIFIED,
    spacing: { after: 34, line: 224 },
    ...options,
  });
}

function heading(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_2,
    children: [run(text, { bold: true, size: 20, color: COLORS.navy, smallCaps: true })],
    spacing: { before: 54, after: 20, line: 220 },
    border: {
      bottom: { style: BorderStyle.SINGLE, size: 5, color: COLORS.rule, space: 1 },
    },
  });
}

function compactQuestion(number, text) {
  return new Paragraph({
    children: [
      run(`Q${number}. `, { bold: true, color: COLORS.blue }),
      run(text),
    ],
    indent: { left: 190, hanging: 190 },
    spacing: { after: 18, line: 216 },
  });
}

const pipelineLabels = [
  "Xiph\nYUV420",
  "Intra pixels /\ninter residuals",
  "Multi-stage\nRVQ",
  "Huffman +\npackets",
  "Equal / UEP\nparity",
  "IID / burst\nloss",
  "Decode +\nevaluate",
];

const pipelineWidths = [1250, 1800, 1400, 1450, 1500, 1250, 1150];
const pipeline = new Table({
  width: { size: contentWidth, type: WidthType.DXA },
  columnWidths: pipelineWidths,
  layout: TableLayoutType.FIXED,
  rows: [
    new TableRow({
      children: pipelineLabels.map((label, index) =>
        new TableCell({
          width: { size: pipelineWidths[index], type: WidthType.DXA },
          shading: {
            type: ShadingType.CLEAR,
            fill: index % 2 === 0 ? COLORS.pale : COLORS.paleAlt,
          },
          margins: { top: 50, bottom: 45, left: 35, right: 35 },
          borders: {
            top: { style: BorderStyle.SINGLE, size: 5, color: COLORS.rule },
            bottom: { style: BorderStyle.SINGLE, size: 5, color: COLORS.rule },
            left: { style: BorderStyle.SINGLE, size: 5, color: COLORS.rule },
            right: { style: BorderStyle.SINGLE, size: 5, color: COLORS.rule },
          },
          children: label.split("\n").map(
            (line) =>
              new Paragraph({
                alignment: AlignmentType.CENTER,
                spacing: { after: 0, line: 180 },
                children: [run(line, { bold: true, size: 14, color: COLORS.navy })],
              }),
          ),
        }),
      ),
    }),
  ],
});

function resultCell(text, width, options = {}) {
  return new TableCell({
    width: { size: width, type: WidthType.DXA },
    shading: options.header
      ? { type: ShadingType.CLEAR, fill: COLORS.navy, color: COLORS.white }
      : { type: ShadingType.CLEAR, fill: options.alt ? COLORS.paleAlt : COLORS.white },
    margins: { top: 25, bottom: 25, left: 45, right: 45 },
    borders: {
      top: { style: BorderStyle.SINGLE, size: 4, color: COLORS.rule },
      bottom: { style: BorderStyle.SINGLE, size: 4, color: COLORS.rule },
      left: { style: BorderStyle.SINGLE, size: 4, color: COLORS.rule },
      right: { style: BorderStyle.SINGLE, size: 4, color: COLORS.rule },
    },
    children: [
      new Paragraph({
        alignment: options.left ? AlignmentType.LEFT : AlignmentType.CENTER,
        spacing: { after: 0, line: 190 },
        children: [
          run(text, {
            bold: options.header || options.bold,
            size: 15,
            color: options.header ? COLORS.white : COLORS.text,
          }),
        ],
      }),
    ],
  });
}

const resultWidths = [2600, 1100, 1900, 2200];
const resultRows = [
  ["Model", "K", "Index bpp*", "PSNR-Y (dB)"],
  ["VQ, one stage", "16", "0.0625", "19.65"],
  ["VQ, one stage", "64", "0.0938", "20.95"],
  ["VQ, one stage", "256", "0.1250", "22.15"],
  ["RVQ, two stages", "64", "0.1875", "22.82"],
];

const resultsTable = new Table({
  width: { size: resultWidths.reduce((a, b) => a + b, 0), type: WidthType.DXA },
  columnWidths: resultWidths,
  layout: TableLayoutType.FIXED,
  alignment: AlignmentType.CENTER,
  rows: resultRows.map(
    (cells, rowIndex) =>
      new TableRow({
        children: cells.map((cell, colIndex) =>
          resultCell(cell, resultWidths[colIndex], {
            header: rowIndex === 0,
            alt: rowIndex > 0 && rowIndex % 2 === 0,
            left: colIndex === 0,
          }),
        ),
      }),
  ),
});

const doc = new Document({
  styles: {
    default: {
      document: { run: { font: "Aptos", size: 19, color: COLORS.text } },
    },
    paragraphStyles: [
      {
        id: "TitleCompact",
        name: "Title Compact",
        basedOn: "Normal",
        next: "Normal",
        run: { font: "Aptos Display", size: 33, bold: true, color: COLORS.navy },
        paragraph: { alignment: AlignmentType.CENTER, spacing: { after: 35, line: 300 } },
      },
    ],
  },
  sections: [
    {
      properties: {
        page: {
          size: { width: 12240, height: 15840 },
          margin: { top: 500, right: margin, bottom: 500, left: margin },
        },
      },
      children: [
        new Paragraph({
          style: "TitleCompact",
          children: [run("Robust Multi-Stage RVQ Video Compression over Lossy Packet Networks", { size: 33, bold: true, color: COLORS.navy })],
        }),
        new Paragraph({
          alignment: AlignmentType.CENTER,
          spacing: { after: 6, line: 200 },
          children: [run("Adrine Uwera  |  Ramsey Njema  |  Sylvia Kipkemoi", { bold: true, size: 18 })],
        }),
        new Paragraph({
          alignment: AlignmentType.CENTER,
          spacing: { after: 42, line: 180 },
          children: [run("Carnegie Mellon University - 11-755 Machine Learning for Signal Processing", { size: 15, color: COLORS.muted })],
        }),

        heading("Abstract"),
        body([
          run("Video compression removes redundancy, while reliable transmission deliberately adds redundancy to survive loss. We propose a reproducible, non-neural YUV420 codec to study this tension using multi-stage residual vector quantization (RVQ). Our central question is whether, under the same total transmitted bitrate, earlier RVQ stages should receive more protection because later refinements depend on them. We frame three testable hypotheses about progressive refinement, protection allocation, and the source-quality versus resilience trade-off."),
        ]),
        body([
          run("Keywords: ", { bold: true, color: COLORS.blue }),
          run("video compression, vector quantization, RVQ, packet loss, unequal error protection", { italic: true }),
        ], { spacing: { after: 24, line: 208 } }),

        heading("Problem and Motivation"),
        body("Our understanding is that the problem has two coupled parts. First, vector quantization compresses a video block by replacing its pixels with a learned codebook index; RVQ then adds successive corrections to the error left by earlier stages. Second, an unreliable network may remove either source or protection packets, so the value of a later refinement depends on whether the earlier stages survived. Intra/inter coding determines whether RVQ receives frame pixels or motion-prediction residuals; it is separate from the RVQ refinement stages. The goal is therefore not simply the smallest source stream, but the best expected reconstruction for a fixed transmitted-bit budget."),

        heading("Leading Questions and Hypotheses"),
        compactQuestion(1, "Progressive value: each RVQ stage should reduce residual error, but gains should diminish; losing an early stage should be more damaging than losing a later refinement."),
        compactQuestion(2, "Protection allocation: for one source stream and parity budget, stage-aware unequal protection should improve expected quality over equal protection, especially during burst loss, although it may fail for some content or packet groupings."),
        compactQuestion(3, "Budget trade-off: at zero loss, source quality should dominate; as loss increases, protection should become worthwhile at a crossover that depends on motion and error propagation."),

        heading("Proposed Study"),
        body("We will build the system in an order that isolates what each component contributes: identity reconstruction, single-stage VQ, intra RVQ, real entropy-coded streams, reconstructed-reference inter RVQ, and finally protected transmission. YUV420 frames are divided into 8x8 luma blocks and the matching 4x4 Cb and Cr blocks. Intra RVQ encodes level-shifted pixels, while inter RVQ encodes motion-compensated residuals using separate codebooks for the two signal distributions."),
        pipeline,
        new Paragraph({
          alignment: AlignmentType.CENTER,
          spacing: { before: 12, after: 22, line: 170 },
          children: [run("Figure 1. Proposed end-to-end pipeline.", { italic: true, size: 14, color: COLORS.muted })],
        }),
        body("Canonical Huffman streams are packetized by frame, plane, and stage. Systematic Reed-Solomon parity compares no protection, equal protection, and stage-aware protection with weights 8:4:2:1. Source and parity packets pass through the same independent or burst-loss channel, so protection packets can also be lost. Equal and unequal policies use the same source stream and total transmitted bytes; a second rate-matched comparison trades parity against additional source quality. The decoder uses the longest available RVQ prefix and fixed temporal-copy concealment after base-layer loss."),

        heading("Data and Evaluation Plan"),
        body("We use public Xiph CIF sequences with a sequence-level split: Akiyo, News, and Mother & Daughter train the codec; Hall Monitor supports configuration choices; Foreman and Football remain frozen tests. The 1,760 audited 352x288 YUV420 frames span low- to high-motion content. Primary evidence will be pooled sequence PSNR-Y versus total transmitted bpp, counting headers, padding, parity, and lost packets. SSIM-Y, chroma quality, usable RVQ stages, recovery time, runtime, memory, and per-sequence rate-distortion curves provide supporting evidence. Ten paired channel seeds allow direct equal-versus-UEP comparisons."),
        body("Current block experiments and correctness tests establish that the data and codec pipeline are feasible; they are not presented as final evidence for the hypotheses. The November 14 midpoint will supply the complete literature synthesis, measured-byte baselines, and initial packet-loss results."),

        heading("Scope and Work Plan"),
        body("The committed scope is a correct non-neural intra/inter RVQ codec, real serialized rates, and a controlled equal-budget protection study. Entropy-constrained RVQ and broader concealment methods remain optional. Adrine leads quantization and encoder diagnostics; Ramsey leads data, reconstruction, motion, concealment, and metrics; Sylvia leads entropy coding, packetization, channel/FEC, and experiment orchestration. The midpoint report is due November 14; held-out evaluation, uncertainty analysis, failure cases, the final report, and video conclude by December 3. A negative or content-dependent protection result remains useful if it explains where the hypothesis fails."),
        new Paragraph({
          spacing: { before: 16, after: 0, line: 170 },
          border: { top: { style: BorderStyle.SINGLE, size: 4, color: COLORS.rule, space: 2 } },
          children: [
            run("Selected grounding: ", { bold: true, size: 13, color: COLORS.navy }),
            run("Linde, Buzo & Gray (1980); Barnes, Rizvi & Nasrabadi (1996); Ihidoussene, Lecuire & Lepage (2002).", { size: 13, color: COLORS.muted }),
          ],
        }),
      ],
    },
  ],
});

fs.mkdirSync(path.dirname(outputPath), { recursive: true });
Packer.toBuffer(doc).then((buffer) => {
  fs.writeFileSync(outputPath, buffer);
  process.stdout.write(`${outputPath}\n`);
});
