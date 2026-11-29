# Robust RVQ Video Compression

Non-neural video codec for 11-755 (MLSP). Raw CIF video (YUV 4:2:0) is coded
with stage-wise residual vector quantization (RVQ). It is entropy coded into
real packets, sent over a simulated lossy network, and decoded with error
concealment. Built with numpy, scikit-learn, scikit-image, matplotlib and
Pillow (for the MJPEG comparison) only.

Two codecs live here:

| | Mid-term codec (`vq.py`, `bitstream.py`) | Final codec (`codec.py`) |
|---|---|---|
| Content | luma only | Y + Cb + Cr |
| Prediction | intra only | intra + inter (block motion compensation, GOP 30) |
| Stages per block | fixed L | chosen per block by rate–distortion (0..8 luma, 0..4 chroma) |
| Entropy coding | Huffman per stage | Huffman: modes with skip runs, motion-vector differences, indices per stage |
| Transport | file of (frame, stage) segments | MTU-sized packets in 3 layers, parity, loss channel, concealment |

The single-stage VQ (L = 1) of the mid-term codec is the **baseline**. The
final codec is compared with it, with Motion-JPEG (libjpeg), and with its own
ablations.

## Setup

```bash
python -m pip install -r requirements.txt
python -m vcrvq.data       # download the 6 CIF sequences into data/ (~270 MB), log frame counts
python -m pytest tests -q  # unit tests (no network needed)
```

| Split | Sequences | Frames |
|---|---|---|
| train | akiyo, news, mother_daughter | 300 each |
| validation | hall_monitor | 300 |
| test | foreman, football | 300, 260 |

Every file is checked to be 352×288 4:2:0 when it is parsed.

## Run

```bash
python main.py                  # everything (about 1.5 h the first time, mostly training)
python main.py train            # mid-term: intra luma VQ/RVQ codebooks + Huffman tables
python main.py validate         # mid-term: VQ + RVQ sweeps on hall_monitor, select RVQ K
python main.py test             # mid-term: frozen configs on foreman + football
python main.py ablate-block     # 4x4 vs 8x8 luma blocks (intra RVQ)
python main.py final-train      # final codec: 4 codebook sets per K, Huffman tables per lambda
python main.py final-rd         # final codec RD on val + test, ablations, MJPEG
python main.py final-loss       # packet loss x concealment x parity on test
python main.py demo             # live: encode -> lossy UDP wire -> decode side by side
python main.py report           # all plots + results/summary.md + results/final_summary.md
python main.py all --max-frames 10 --repeats 1 --trials 1   # quick smoke run
python main.py --help           # all options
```

Trained models are cached in `models/` (Huffman tables in `models/tables/`), and
motion fields in `cache/`. The `final-*` stages run in parallel worker processes
(`--workers`).

### Protocol

| Stage | What runs | Where |
|---|---|---|
| (1) Identity round trip | block → vector → block is exact on each sequence | every split |
| (2) VQ baseline | L=1, K ∈ {16, 64, 256, 1024} | validation, then test |
| (3) RVQ | K ∈ {16, 64, 256}, L = 1…6; the K with the lowest BD-rate vs K=256 on validation is selected (K=64) | validation |
| (4) Serialized rates | every configuration is written, read back, decoded and checked | all |
| (5) Final codec RD | λ ∈ {6 … 1600}, GOP 30, K=64; every stream is decoded from its packets and checked bit-exact | validation + test |
| (6) Ablations | GOP 1/10/30/300, max stages 1/2/4/8, fixed vs RD depth, K ∈ {16, 64, 256}, 4×4 vs 8×8 blocks | test |
| (7) Comparison | Motion-JPEG at 7 quality levels | validation + test |
| (8) Packet loss | 0–5 % loss, Bernoulli and Gilbert–Elliott (mean burst 4), 4 concealment methods, 3 parity schemes, 8 trials each | test |

## The final codec (`codec.py`)

**Blocks.** Each 8×8 luma block has a co-located pair of 4×4 chroma blocks
(Cb and Cr, 32 values). Four RVQ codebook sets are trained on the train split
with K=64: luma intra (8 stages), luma inter residual (8), chroma intra (4) and
chroma inter residual (4). Codebooks are stored as int8 with one scale per
stage (80 KB in total), and every stage is rounded before the next stage is
trained.

**Motion.** Full-search block matching (±15 pel, integer) on the original
frames. The cost is SAD + λ_mv · min(|mv|, |mv − median mv|). Chroma uses mv/2
with bilinear half-pel interpolation. Prediction is closed loop, from the
decoder's reconstruction.

**Mode decision.** For every block the encoder evaluates intra and inter at
every depth, using the trained Huffman code lengths as the rate. It picks the
type, the luma depth d ∈ 0..8 and the chroma depth c ∈ 0..4 that minimise
SSE + λ · bits. Inter blocks with d = c = 0 and a predicted vector are *skip*
blocks.

**Entropy coding.** Each slice (one block row) codes its block modes as
Huffman symbols, with runs of skip blocks as one symbol. Motion vectors are
coded as differences from the left neighbour. Indices use one Huffman table per
(stage, intra/inter, luma/chroma). The tables are fitted per λ on the training
clips, alternating with the RD decisions (2 passes).

**Packets.** Consecutive slices form a group (≤ 12 rows, ≤ 1200-byte packets).
Each group sends one packet per layer:

| layer | contents |
|---|---|
| 0 | modes, motion vectors, RVQ stage 1 (Y and C) |
| 1 | RVQ stages 2–3 |
| 2 | RVQ stages 4–8 |

A packet has a 5-byte header (frame, layer, first slice, number of slices).
Because RVQ is embedded, a lost layer 1 or 2 packet only removes refinement
stages from that group. A lost layer 0 packet loses the group, which is then
concealed.

**Loss and protection (`network.py`).** XOR parity packets protect blocks of G
data packets of one layer, and any single loss in a block is recovered.
*Equal* protection uses G=6 on every layer. *Unequal* protection spends the
same overhead on layer 0 only. The channels are Bernoulli and Gilbert–Elliott
(two-state, all packets lost in the bad state).

**Concealment.** Blocks of a lost group are motion-compensated from the
previous decoded frame with no residual, using one of these vectors:

| method | vector |
|---|---|
| `copy` | zero vector (copy the co-located block) |
| `spatial` | mean of the vectors of the nearest received blocks above and below |
| `kalman` | per-block Kalman filter (random walk) tracking past vectors |
| `hybrid` | spatial if a neighbour was received, else Kalman |

Concealed frames become references, so errors propagate until the next I frame.

## Live demo (`demo` stage)

The same packets, parity scheme, channels and concealment as the experiments,
but over a real UDP socket with a live view:

```
python main.py demo --seq foreman --loss 5 --channel-model gilbert --conceal hybrid
```

The stage encodes `--demo-frames` of a clip, then a sender thread ships the
packets as UDP datagrams through `proxy.py` — a seeded userspace loss dropper
with the same Bernoulli / Gilbert–Elliott models as `network.py` — to a
receiver that decodes each frame as the next one starts arriving
(`codec.StreamDecoder`) and renders a 3-up view: original, decoded (lost
groups tinted red), and the amplified error, with per-frame PSNR and a running
lost-block count. `--headless out.gif` records the playback instead of opening
a window; `--fec equal` shows the XOR parity rescuing single losses live;
`--no-proxy` lets you interpose your own wire (e.g. `tc netem loss gemodel ...`
or a manually started `proxy.py`). The demo stream uses a short GOP
(`--gop`, default 10) so each I frame visibly heals the picture after a burst.

Wire format: one packet per datagram, preceded by a 2-byte sequence number;
parity datagrams (`0xFFFF`) carry the member sequence numbers and the XOR
payload; a manifest datagram (`0xFFFE`) maps every sequence number to its
frame; the sender closes with an end datagram (`0xFFFD`).

## Outputs (`results/`)

| File | Contents |
|---|---|
| `validation.csv`, `test.csv`, `summary.md` | mid-term intra luma results |
| `ablation_block.csv`, `ablation_block.png` | 4×4 vs 8×8 blocks |
| `final_rd.csv` | final codec + variants + MJPEG: rates, PSNR-Y/U/V/YUV, SSIM-Y, speed, mode statistics |
| `final_loss.csv` | one row per (sequence, channel, loss, concealment, parity, trial) |
| `final_rd_psnr.png`, `final_rd_ssim.png`, `final_rd_psnr_yuv.png`, `final_rd_kbps.png` | test RD curves |
| `final_val_rd_psnr.png` | validation RD curves |
| `final_ablations.png` | GOP, stage and K ablations |
| `final_loss_conceal.png`, `final_loss_fec.png`, `final_loss_gop.png` | robustness |
| `final_example_frames.png` | decoded frames: no loss, MJPEG, 5 % loss with two concealment methods |
| `final_summary.md` | all final tables, BD-rates, loss tables |

## Metrics

- **Rate.** `bpp` = 8 × (stream + codebooks + Huffman tables) bytes / luma
  pixels, with the frozen model counted once per sequence. For the final codec
  the stream is all packets (headers included) plus a 24-byte sequence header,
  and it covers Y, Cb and Cr. `kbps` is the stream alone at the sequence frame
  rate. The mid-term rates are luma only.
- **Quality.** PSNR per plane from the MSE pooled over all frames, and
  PSNR-YUV = (6·Y + U + V)/8. SSIM-Y is the mean per-frame SSIM (Gaussian σ=1.5).
  Loss runs compute SSIM on every 5th frame.
- **BD-rate / BD-PSNR.** Bjøntegaard (VCEG-M33): a cubic fit over the shared range.
- **Complexity.** Single-threaded encode/decode frames per second (the motion
  search is cached and excluded from the final codec's encode time), plus the
  analytic operation counts of the mid-term codec.

## Modules

All code lives in the `vcrvq/` package (Cookiecutter-Data-Science style, as on
`main`); `main.py` at the root is a thin wrapper around `vcrvq/cli.py`.

| File | Role |
|---|---|
| `vcrvq/cli.py` | entry point: all stages |
| `vcrvq/data.py` | download, y4m parsing, 4:2:0 / CIF check, splits |
| `vcrvq/blocks.py` | blocks ↔ vectors (−128 shift), chroma 4×4 [Cb\|Cr] vectors |
| `vcrvq/vq.py` | nearest-codeword search, k-means + Lloyd, `RVQCodec` (optional int8 codebooks) |
| `vcrvq/huffman.py` | canonical Huffman (≤16-bit codes, lookup decoder), `pack_codes`, `BitReader` |
| `vcrvq/bitstream.py` | mid-term container (header + one segment per frame and stage) |
| `vcrvq/motion.py` | full-search motion estimation, motion-compensated prediction (Y + half-pel C) |
| `vcrvq/codec.py` | final codec: training, RD mode decision, packets, parsing, decoding, concealment |
| `vcrvq/network.py` | XOR parity, Bernoulli / Gilbert–Elliott channels, recovery |
| `vcrvq/proxy.py` | userspace UDP loss dropper (live demo wire) |
| `vcrvq/demo.py` | live demo: wire format, sender/receiver, side-by-side viewer |
| `vcrvq/baselines.py` | Motion-JPEG via Pillow |
| `vcrvq/experiments.py` | final-stage workers: model/table caching, RD and loss runs |
| `vcrvq/metrics.py` | PSNR, SSIM, BD-rate, BD-PSNR |
| `vcrvq/plots.py`, `vcrvq/report_final.py` | figures and summaries |
| `report/main.tex` | final report (IEEE format), figures in `report/figures/` |
