# Methodology and metric definitions

Training uses Akiyo, News, and Mother & Daughter CIF. Hall Monitor CIF is sequence-disjoint validation. Foreman CIF and `football_cif.y4m` are untouched final tests. SD/4:2:2 Football variants are later generalization tests.

Primary data are 8-bit YUV420 at native resolution and rational frame rate. Luma uses 8×8 blocks shifted by 128. Full-color experiments separately code Y and 4×4 Cb/Cr; reference chroma is never copied into a claimed full-color reconstruction.

Single-stage VQ uses Lloyd/GLA with squared Euclidean distance. Greedy RVQ trains each stage on the preceding residual. Three starts, seeds 0–2, are selected by training distortion. Empty clusters use the currently worst represented vector. Refinement stages reserve an exact zero codeword, preventing increased pre-rounding per-vector squared error relative to skipping a stage. This does not guarantee improved rounded PSNR at equal total bitrate.

Canonical Huffman tables are learned on training indices and include the full alphabet. Empirical entropy is a diagnostic lower bound. Codebooks and tables are reliable bootstrap data counted once per sequence. Inter prediction uses integer-pixel SAD, a ±16 window, GOP 8, and the reconstructed encoder reference.

For the four-stage main experiment, parity is 20% of source packets. Equal weights are 1:1:1:1 and UEP weights are 8:4:2:1. A deterministic largest-remainder rule ensures identical totals. Systematic RS works over GF(256), so a source block has at most 255 total shards.

IID loss uses 0%, 1%, 3%, and 5%. The two-state erasure process uses stationary initialization, zero loss in the good state, full loss in the bad state, `p_BG=1/b`, and `p_GB=p/(b(1-p))`. Mean burst five is primary; two and ten are sensitivity values.

Pooled luma PSNR applies `10 log10(255²/MSE)` after pooling pixel errors. Mean per-frame PSNR is separately labeled. Mean frame SSIM-Y and chroma metrics are secondary.

Transmitted bpp is `8 × total transmitted bytes / (frames × width × height)`; kbps uses declared duration. Payload, codebooks, tables, motion, headers, padding, and parity count. Erased packets remain transmitted bits.

Robustness uses channel seeds 0–9 and paired differences with a 95% bootstrap interval over seeds. Recovery is the first offset with three consecutive frames within 1 dB of the no-loss trajectory; missing recovery is censored.

BD-rate is per sequence in log-rate space with PCHIP, four or more strictly monotone points, and their shared quality interval only. Unsupported cases are “not estimable”; no extrapolation is allowed.
