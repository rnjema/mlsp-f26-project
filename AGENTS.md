# AGENTS.md

Guidance for AI agents (and contributors) working in this repository. The full
contracts live in [README.md](README.md) and [CONTRIBUTING.md](CONTRIBUTING.md);
this file is the fast orientation. When guidance here and CONTRIBUTING disagree,
CONTRIBUTING wins — fix this file in the same commit.

## What this project is

Fall 2026 CMU 11-755 MLSP Project 2: a **non-neural video codec** that codes CIF
video (YUV 4:2:0) with stage-wise residual vector quantization (RVQ), entropy
codes it into MTU-sized layered packets, sends it over a simulated lossy
network, and decodes with error concealment. The frozen evaluation: rate–distortion
against VQ/MJPEG baselines and ablations, plus robustness under Bernoulli and
Gilbert–Elliott packet loss with equal and unequal XOR parity protection.

## Environment and commands

```bash
python -m pip install -r requirements.txt   # numpy, scikit-learn, scikit-image, matplotlib, pytest (+ Pillow)
python -m vcrvq.data                        # download the 6 CIF sequences into data/ (~270 MB)
python -m pytest tests -q                   # 37 tests, no network needed
python main.py --help                       # all pipeline stages and options
python main.py demo --seq foreman --loss 5 --channel-model gilbert --fec equal
```

The project virtualenv is a pip-less `uv` venv (`.venv/`); install with
`uv pip install -r requirements.txt --python .venv/bin/python`. Pipeline stages
run with `python main.py <stage>`; trained codebooks cache in `models/`, motion
fields in `cache/` (git-ignored), and results are written to `results/`.

## Repository layout

| Path | Contents |
|---|---|
| `vcrvq/` | the codec package: `cli` (entry point), `codec` (training, RD mode decision, packets, decode, concealment), `vq`, `blocks`, `huffman`, `bitstream`, `motion`, `network` (parity + channels), `experiments`, `demo` + `proxy` (live lossy-wire demo), `data`, `metrics`, `baselines`, `plots`, `report_final` |
| `tests/` | pytest suite; mirror every behavior change with a test |
| `data/` | y4m sequences; splits are fixed in `vcrvq/data.py` |
| `models/`, `results/` | trained codebooks/tables and all experiment outputs |
| `report/` | IEEE-format final report and its figures |
| `archive/midterm/` | proposal-phase modules/tests/lockfile, kept for lineage only — not importable, not collected |
| `docs/`, `notebooks/`, `references/`, `configs/`, `reports/` | project artifacts from the proposal phase (historical) |

## Hard rules

1. **Split discipline.** Train/validation/test sequences are fixed in
   `vcrvq/data.py`. Codebooks and Huffman tables come from the train split
   only; validation selects configurations; the test split (foreman, football)
   is touched exactly once for the frozen evaluation.
2. **Definition of done** (from CONTRIBUTING): `python -m pytest tests -q`
   passes (run it); if you touched the wire format or demo, a headless
   `python main.py demo --demo-frames 12 --headless /tmp/demo.gif` runs clean;
   README/CONTRIBUTING updates land in the same commit as the change.
3. **Determinism.** Seeded randomness everywhere (channel drops, training,
   demo proxy); tests assert exact round-trips — preserve these properties.
4. **Commits.** Conventional Commits, one logical change per commit, staged
   by explicit path (never `git add -A`). Types: `feat`, `fix`, `docs`,
   `test`, `refactor`, `perf`, `build`, `chore`, `revert`; scopes follow the
   module (`codec`, `demo`, `network`, ...).

## Code conventions

- Python 3.12+, numpy-first; match the style of the module you edit.
- Keep dependencies to `requirements.txt`; no new packages without updating it
  and the README.
- The codec core and tests must run headless; matplotlib only inside viewer
  code (use the `Agg` backend for `--headless` output).
