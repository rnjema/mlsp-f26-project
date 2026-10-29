# Getting started

## Prerequisites

- Python 3.12
- Project dependencies declared in `environment.yml` and `pyproject.toml`
- Git
- FFmpeg before reference-video conversion or FFmpeg metric cross-checks
- About 300 MB for the six selected CIF Y4M sequences plus generated streams

```powershell
conda env update --name mslp_f26_p2_vcrvq --file environment.yml --prune
conda activate mslp_f26_p2_vcrvq
python -m pip install -e ".[dev]"
python -m pytest -q
python -m vcrvq.experiment smoke
```

The smoke run generates a small moving clip, checks exact block round trips, trains a two-stage RVQ, entropy-codes every stage, verifies equal parity budgets and zero-loss FEC recovery, and writes immutable metadata under `reports/runs/`.

## Data

```powershell
python -m vcrvq.dataset download
python -m vcrvq.dataset audit
```

Downloads use `.partial` files and never overwrite complete clips unless `--overwrite` is supplied. The audit rejects width, height, frame-count, chroma, or declared-hash mismatches.

After the first successful audit, copy its SHA-256 values from `reports/data_audit.json` into `configs/datasets.yaml`. Future audits then enforce file identity as well as metadata.

## Common failures

| Symptom | Check |
|---|---|
| Download fails | Retry; complete files are skipped and partial files are cleaned. |
| Frame count differs | Confirm the manifest filename; Football variants have different lengths and formats. |
| Unsupported chroma | Use declared CIF files or convert explicitly to 8-bit YUV420 without scaling. |
| Training is slow | Start with 4,096 blocks and small codebooks; log the final sampling choice. |
| Huffman decoder fails | Preserve independent packets and the exact bootstrap table. |
| Protection totals differ | Use deterministic largest-remainder allocation. |
| BD-rate fails | Require four monotone points and a common quality interval. |
