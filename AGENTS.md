# AGENTS.md

Guidance for AI agents (and contributors) working in this repository. The full
contracts live in [README.md](README.md), [CONTRIBUTING.md](CONTRIBUTING.md), and
[docs/docs/runbook.md](docs/docs/runbook.md); this file is the fast orientation.
When guidance here and CONTRIBUTING disagree, CONTRIBUTING wins — fix this file in
the same commit.

## What this project is

Fall 2026 CMU 11-755 MLSP Project 2: a **non-neural video codec** built on residual
vector quantization (RVQ), transmitted as entropy-coded, Reed–Solomon-protected
packets over an erasure channel. The frozen research question:

> At equal transmitted bitrate, does allocating more error protection to earlier
> RVQ stages improve reconstruction under independent and burst packet loss?

Work is **baseline-first**: single-stage VQ → intra RVQ → entropy coding →
predictive inter coding → equal vs. stage-aware (8:4:2:1) unequal error
protection. Do not skip ahead, and do not pull deferred scope (Wyner-Ziv, LDPC,
arithmetic coding, Kalman concealment, network emulation, ECVQ) into committed work.

## Environment and commands

Two fully supported setups — pick the one the user already has (`.venv/` +
`uv.lock` indicate uv; a conda env named `mslp_f26_p2_vcrvq` indicates conda):

```powershell
# uv
uv venv --python 3.12
python -m pip install -e ".[dev,preview]"

# conda (Makefile `make requirements` wraps this)
conda env update --name mslp_f26_p2_vcrvq --file environment.yml --prune
```

Then:

```powershell
python -m pytest -q                  # unit + integration acceptance checks
python -m vcrvq.experiment           # deterministic end-to-end smoke run
make format && make lint             # black (line length 99) + flake8 + isort
python -m vcrvq.dataset download     # fetch manifest Y4M files
python -m vcrvq.dataset audit        # verify SHA-256/dimensions, write previews
python -m vcrvq.eda                  # exploratory data analysis
python -m vcrvq.baseline             # block-sample baseline exploration
python -m vcrvq.baseline sweep       # full-video measured-byte RD sweep (validation by default)
```

Console scripts from `pyproject.toml`: `vcrvq-data`, `vcrvq-smoke`, `vcrvq-eda`,
`vcrvq-baseline`. The `preview` extra (OpenCV, mediapy, imageio-ffmpeg) is only
needed for notebook video playback; the codec core and tests must run without it.

## Repository layout

| Path | Contents |
|---|---|
| `vcrvq/` | codec package: `blocks`, `quantization` (VQ/RVQ), `entropy` (canonical Huffman), `stream` (measured-byte container), `transport` (packetize + RS), `channel` (IID/burst loss), `metrics`, `motion`, `io` (Y4M), `features` |
| `vcrvq/experiment.py` | versioned experiment entry points + deterministic smoke run; writes immutable run dirs under `reports/runs/` |
| `vcrvq/dataset.py` | manifest-driven Y4M download/audit CLI |
| `vcrvq/eda.py`, `vcrvq/baseline.py` | EDA and baseline RD evidence entry points |
| `vcrvq/modeling/` | train/predict stubs for model artifacts |
| `configs/datasets.yaml` | committed data manifest: URLs, SHA-256, splits — never hand-edit raw data, re-download + re-audit instead |
| `configs/experiments/` | committed experiment definitions (`smoke`, `baseline_rd`, `uep_main`) |
| `tests/` | acceptance checks mirroring the runbook's non-negotiable checks |
| `docs/docs/` | runbook (staged plan P0–R6), methodology, interfaces, proposal summary |
| `reports/` | `results.csv` append-only registry, immutable `runs/`, `figures/` |
| `notebooks/` | exploratory only; must run top-to-bottom, never the sole home of pipeline logic |

## Hard rules

1. **Evidence-backed claims.** Every report number resolves to a committed config
   and an immutable run directory under `reports/runs/`. Never edit runs in place;
   a corrected run is a new directory plus a `supersedes` note in
   `reports/results.csv` (append-only — rows are never rewritten).
2. **Split discipline.** Train/validation/test sequences are fixed in
   `configs/datasets.yaml`. Codebooks and entropy tables from train only;
   validation selects configurations; the test split (Foreman, Football) is touched
   exactly once for the frozen evaluation — never tune on it.
3. **Data immutability.** `data/raw/` is git-ignored and never hand-edited.
4. **Definition of done** (from CONTRIBUTING): `pytest -q` passes (run it);
   `python -m vcrvq.experiment` passes if you touched codec/transport/channel;
   `make lint` passes if you touched `vcrvq/`; docs updated in the same commit;
   new pipeline behavior has a test.
5. **Commits.** Conventional Commits, one line: `<type>(<scope>): <imperative subject, <=72 chars>`.
   Allowed types: `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `build`,
   `chore`, `revert`. Scopes: `codec`, `io`, `data`, `entropy`, `transport`,
   `channel`, `metrics`, `motion`, `model`, `experiment`, `reports`, `notebook`,
   `docs`, `tests`, `build`. Stage files explicitly (`git add <paths>`), never
   `git add -A`; never mix types in one commit.
6. **Versions** are annotated SemVer tags (`v<major>.<minor>.<patch>`) on `main`
   only, at runbook gates: `v0.1.0` proposal, `v0.2.0` midterm, `v1.0.0` final.
   Tags are immutable.

## Code conventions

- Python 3.12, numpy-first, type hints, short docstrings. Match the module you edit.
- `make format` (black, line length 99) then `make lint` (flake8 ignores
  E731,E266,E501,C901,W503 + isort black profile + black check) before committing.
- Keep `vcrvq/` importable without the `preview` stack: import OpenCV/mediapy
  lazily inside functions with a helpful `ImportError`, as `vcrvq.io.read_rgb_frames`
  does.
- Determinism matters: seeded randomness, recorded git commit + dirty flag in run
  metadata. Tests assert exact round-trips (identity MSE 0, infinite PSNR,
  SSIM 1) and rejection of malformed inputs — preserve these properties.
