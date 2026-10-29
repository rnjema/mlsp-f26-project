# RVQ video compression over lossy packet networks

This repository is the Fall 2026 CMU 11-755 Machine Learning for Signal Processing Project 2. It implements a non-neural video codec and asks:

> At equal transmitted bitrate, does allocating more error protection to earlier RVQ stages improve reconstruction under independent and burst packet loss?

The work is baseline-first. We establish single-stage vector quantization, intra-frame residual vector quantization, a real entropy-coded byte stream, and predictive inter coding before comparing equal and stage-aware error protection. The committed extension is stage-aware unequal error protection; entropy-constrained RVQ is secondary work, and Wyner-Ziv, LDPC, arithmetic coding, Kalman concealment, and network emulation are deferred.

## Architecture

```mermaid
flowchart LR
    M[Committed dataset manifest] --> D[Immutable Y4M data]
    D --> B[Y/Cb/Cr block extraction]
    B --> P{Codec mode}
    P -->|Intra| R[Greedy RVQ stages]
    P -->|Inter| ME[Reconstructed-reference motion prediction]
    ME --> R
    R --> H[Canonical Huffman stage streams]
    H --> PK[Stage-separable packets]
    PK --> F{Protection policy}
    F -->|Equal| E[Equal RS parity budget]
    F -->|UEP| U[Stage weights 8:4:2:1]
    E --> C[IID or Gilbert erasure channel]
    U --> C
    C --> X[RS recovery and prefix decode]
    X --> EC[Temporal-copy concealment]
    EC --> Y[Reconstructed YUV]
    Y --> Q[PSNR, SSIM, rate, recovery, runtime]
    Q --> RR[Immutable run directory]
    RR --> A[Aggregate results registry]
```

## Quick start

Create the environment either with conda (declared in `environment.yml`) or with uv
(no conda required):

```powershell
# Option A: conda
conda env update --name mslp_f26_p2_vcrvq --file environment.yml --prune
conda activate mslp_f26_p2_vcrvq

# Option B: uv
uv venv --python 3.12
```

Then, in either environment:

```powershell
python -m pip install -e ".[dev,preview]"   # drop ,preview if you skip notebook video playback
python -m vcrvq.experiment smoke
python -m pytest -q
```

Download and audit the exact Xiph variants declared in `configs/datasets.yaml`:

```powershell
python -m vcrvq.dataset download
python -m vcrvq.dataset audit
```

The audit records dimensions, rational frame rate, chroma format, frame count, SHA-256, source URL, and split. It also writes one luma preview per sequence to `reports/figures/data_previews/`. Raw files remain under the ignored `data/raw/` directory.

## Protocol at a glance

| Role | Sequences | Use |
|---|---|---|
| Train | Akiyo, News, Mother & Daughter (CIF) | Codebooks and entropy tables |
| Validation | Hall Monitor (CIF) | Configuration and runtime selection |
| Test | Foreman CIF, Football CIF | Frozen final evaluation |

Headline rate is total transmitted bits per luma pixel, including serialized payload, headers, padding, model/table bootstrap bytes, motion data, and parity. Lost packets count as transmitted. Quality is pooled luma PSNR, supplemented by mean frame PSNR/SSIM and per-frame traces.

Working dates are team-confirmed because the source documents disagree: proposal October 31, midterm November 10, and final report/video December 3, 2026.

## Repository map

```text
configs/                 committed data and experiment definitions
data/                    ignored raw/interim/processed media
docs/docs/               runbook, methodology, interfaces, proposal summary
models/                  generated model artifacts
references/              annotated review and BibTeX
reports/                 result schema, immutable runs, and figures
tests/                   unit and integration acceptance checks
vcrvq/                   codec, transport, channel, metrics, and data code
```

Start with [the experiment runbook](docs/docs/runbook.md). Every report claim must resolve to a committed configuration and an immutable run directory.
