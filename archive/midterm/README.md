# Midterm-era archive

The complete proposal/midterm-phase tree, kept for lineage audit and
reference. Nothing here is part of the live package: these modules are not
importable from the final `vcrvq/` package, and the tests are not collected
by pytest.

Contents (taken verbatim from the pre-merge `main` tip `73e5adf`):

- `vcrvq/` — the midterm package: `quantization` (VQ/RVQ), `entropy`
  (canonical Huffman), `stream` (measured-byte container), `transport`
  (packetize + Reed–Solomon), `channel` (IID/burst loss), `dataset` (manifest
  Y4M download/audit), `io`, `experiment` (versioned runs under
  `reports/runs/`), `eda`, `baseline`, `features`, `config`, `modeling/`
- `tests/` — the midterm acceptance tests
- `docs/` — mkdocs site incl. the runbook (staged plan P0–R6), methodology,
  interfaces, and proposal summary
- `configs/` — committed data manifest and experiment definitions
  (`smoke`, `baseline_rd`, `uep_main`)
- `notebooks/` — EDA notebook; `references/` — literature review + BibTeX
- `reports/` — midterm results registry and EDA figures
- `pyproject.toml`, `setup.cfg`, `environment.yml`, `Makefile`, `uv.lock` —
  the midterm packaging (console scripts `vcrvq-data`, `vcrvq-smoke`, ...)

The midterm *versions of files that still exist in the final repo*
(`vcrvq/blocks.py`, `huffman.py`, `metrics.py`, `motion.py`, `plots.py`, the
old README/AGENTS/CONTRIBUTING) were superseded by the final line rather than
deleted; retrieve them from history, e.g. `git show 73e5adf:vcrvq/blocks.py`.

The final codec lives in `vcrvq/` — see the root README and CONTRIBUTING.
