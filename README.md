# Robust RVQ Video Compression

Non-neural video codec for 11-755 (MLSP). 8×8 luma blocks are coded with
single-stage VQ (baseline) or stage-wise residual VQ (RVQ). The codeword
indices are canonical-Huffman coded into a real bitstream. Built with numpy,
scikit-learn, scikit-image and matplotlib only.

**Mid-term scope:** intra-frame luma coding, protocol stages (1)–(4) of the
proposal. Inter coding, packetization/loss and parity get added to `main.py`
as new stages for the final.

## Setup

```bash
python -m pip install -r requirements.txt
python data.py            # download the 6 CIF sequences into data/ (~270 MB), log frame counts
python -m pytest tests -q # unit tests (no network needed)
```

| Split | Sequences | Frames |
|---|---|---|
| train | akiyo, news, mother_daughter | 300 each |
| validation | hall_monitor | 300 |
| test | foreman, football | 300, 260 |

Every file is checked to be 352×288 4:2:0 when it is parsed.

## Run

```bash
python main.py                  # everything: train -> validate -> test -> report
python main.py train            # fit codebooks + Huffman tables (train split only), cached in models/
python main.py validate         # VQ + RVQ sweeps on hall_monitor, select RVQ K
python main.py test             # frozen configs, evaluated once on foreman + football
python main.py report           # plots + results/summary.md from the CSVs (no re-encoding)
python main.py all --max-frames 10 --repeats 1   # quick smoke run
python main.py --help           # all options
```

A full run takes about 30–40 minutes the first time (mostly training) and less
with cached models.

### Protocol

| Stage | What runs | Where |
|---|---|---|
| (1) Identity round trip | Checks block → vector → block is exact on each sequence. | every split |
| (2) VQ baseline | L=1, K ∈ {16, 64, 256, 1024} | validation, then test |
| (3) RVQ | K ∈ {16, 64, 256}, L = 1…6 (covers K=256 × L ∈ {1,2,4,6} and L=4 × K ∈ {16,64,256}) | validation |
| Selection | The RVQ K with the lowest BD-rate vs K=256 on validation (shared PSNR range). Written to `results/selection.json`. | validation |
| (4) Serialized rates | Every configuration is written to a real file, read back, decoded, and checked. | all |
| Test | VQ baseline + the selected RVQ K (L=1…6), evaluated once. | test |

Because RVQ is trained stage by stage, the L-stage model is exactly the first
L stages of the 6-stage model, so every L comes from one model per K.

### Outputs (`results/`)

| File | Contents |
|---|---|
| `validation.csv`, `test.csv` | One row per (sequence, method, K, L): rates, quality, complexity |
| `selection.json` | Selection rule, BD-rates per K, chosen K |
| `{val,test}_rd_psnr.png`, `{val,test}_rd_ssim.png` | PSNR-Y / SSIM-Y vs bpp (model counted) |
| `{val,test}_rd_psnr_stream_only.png` | Same, with stream-only bpp |
| `{val,test}_throughput.png` | Encode/decode FPS per configuration |
| `summary.md` | Tables ready for the report, plus BD-rate/BD-PSNR of RVQ vs VQ on test |
| `run_log.txt` | Log of the last full run |

## Metrics

- **Rate.** `bpp` = 8 × (stream file size + codebooks + Huffman tables) /
  (frames × 352 × 288). The frozen model is counted once per sequence, as the
  proposal specifies. `bpp_stream` is the file alone, and includes the header
  and per-segment length fields. `kbps` uses the sequence frame rate.
  **All rates are luma only for now**, because chroma is not coded yet.
- **Quality.** PSNR-Y from the MSE pooled over all pixels and frames. SSIM-Y is
  the mean of per-frame SSIM (Gaussian σ=1.5, Wang et al. 2004).
- **BD-rate / BD-PSNR.** Bjøntegaard (VCEG-M33): a cubic fit integrated over the
  shared quality (or log-rate) range.
- **Complexity:**
  - Throughput (`enc_fps`, `dec_fps`): single-threaded via threadpoolctl, the
    median of `--repeats` runs, file I/O excluded. The breakdown is in
    `quantize/huff_enc/huff_dec/reconstruct_ms_per_frame`.
  - Arithmetic per 8×8 block (multiply-add = 2):
    - Encode: Σ over stages of 2·K·D + 2K + D.
    - Decode: L·D.
  - Memory: `codebook_kb` = L·K·D float32 values. Huffman tables are K bytes
    per stage.

## Modules

| File | Role |
|---|---|
| `main.py` | Entry point: stages `train`, `validate`, `test`, `report`. Add new stages here. |
| `data.py` | Download (skips existing files), y4m parsing, 4:2:0 / CIF check, splits |
| `blocks.py` | 8×8 blocks ↔ 64-dim vectors with the −128 shift (+128, round, clip on the way back) |
| `vq.py` | Batched nearest-codeword search, MiniBatchKMeans + Lloyd refinement, `RVQCodec` |
| `huffman.py` | Canonical Huffman per stage (+1 smoothing, ≤16-bit codes, lookup-table decoder) |
| `bitstream.py` | Container: header, then one byte-aligned, length-prefixed segment per (frame, stage) |
| `metrics.py` | PSNR-Y, SSIM-Y, BD-rate, BD-PSNR |
| `plots.py` | Rate–distortion and throughput figures |

### Shared interface (for inter coding and packetization)

```python
from vq import RVQCodec
codec = RVQCodec.load("models/rvq_k256_l6.npz")
indices = codec.encode(frames)        # (T, 288, 352) uint8 -> int32 (L, T*1584)
frames  = codec.decode(indices[:2])   # any stage prefix decodes
x_hat   = codec.reconstruct(indices)  # vector domain (n_blocks, 64), still shifted by -128
```

- **Inter coding:** quantize motion-compensated residual vectors with
  `codec.quantize(...)` (using codebooks trained on residuals) and add the
  prediction back after `codec.reconstruct(...)`.
- **Packetization:** `bitstream.encode_segments` returns `segments[frame][stage]`
  as independent byte strings, and `decode_segments` inverts it. To decode a
  prefix of stages, pass the surviving segments and `tables[:l]`.

## Not done yet (final)

Chroma (4×4 Cb/Cr blocks), inter prediction and motion-vector coding,
MTU-capped packetization, the loss channel (independent + Gilbert),
concealment, Reed–Solomon parity (equal vs stage-weighted), and the 4×4-luma
ablation.
