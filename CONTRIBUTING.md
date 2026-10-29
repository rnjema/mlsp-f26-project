# Contributing to vcrvq

This guide is the contract between collaborators on the RVQ-over-lossy-networks
project. It exists so that any commit, tag, or report claim can be traced back to a
committed configuration and an immutable run directory. When this guide and the
[runbook](docs/docs/runbook.md) disagree, fix this guide in the same commit.

## 1. Principles

1. **Baseline-first.** Single-stage VQ, then intra RVQ, then entropy coding, then
   inter prediction, *then* protection policies. Do not skip ahead.
2. **Evidence-backed claims.** Every number in a report must resolve to a committed
   config and an immutable run directory under `reports/runs/`. Runs are never edited
   in place; a corrected run is a new run directory plus a registry note.
3. **Split discipline.** Train/validation/test sequences are fixed in
   `configs/datasets.yaml`. Codebooks and entropy tables come from the train split
   only; validation selects configurations; the test split is touched exactly once
   for the frozen evaluation.
4. **Data is immutable.** `data/raw/` is git-ignored and never hand-edited. If a file
   is suspect, re-download (`python -m vcrvq.dataset download`) and re-audit
   (`python -m vcrvq.dataset audit`).
5. **Notebooks are exploratory.** Analysis notebooks live in `notebooks/`, must run
   top-to-bottom without errors, and must not be the sole home of any pipeline logic —
   reusable code belongs in `vcrvq/`.

## 2. Getting set up

Use **either** conda or uv — both are fully supported, pick one:

```powershell
# Option A: conda (declared in environment.yml)
conda env update --name mslp_f26_p2_vcrvq --file environment.yml --prune
conda activate mslp_f26_p2_vcrvq

# Option B: uv (no conda required)
uv venv --python 3.12
```

Then, in either environment:

```powershell
python -m pip install -e ".[dev,preview]"
python -m vcrvq.dataset download
python -m vcrvq.dataset audit
```

The `preview` extra (OpenCV, mediapy, imageio-ffmpeg) is needed only for notebook
video previews; the codec core and tests do not require it. Note that `make
requirements` in the Makefile is a thin wrapper around the conda path; uv users
manage the venv with uv instead.

## 3. Definition of done

Before asking for review, all of the following must hold:

- `python -m pytest -q` passes (run it, don't assume it).
- `python -m vcrvq.experiment smoke` passes if you touched codec, transport, or
  channel code.
- `make lint` passes if you touched `vcrvq/` (run `make format` first).
- Docs that describe the changed behavior are updated in the same commit —
  especially `docs/docs/interfaces.md` and the runbook stage you are working on.
- New pipeline behavior has a test in `tests/`; exploratory notebook findings carry a
  takeaway cell stating the conclusion and its evidence.

## 4. Workflow

### Branches and reviews

- `main` must always pass tests and the smoke run. Commit to it directly only for
  small, self-contained changes (docs, tests, single-module fixes).
- Anything that crosses module interfaces goes on a short-lived branch
  `feat/<scope>-<slug>` (e.g. `feat/transport-packetization`) and merges through one
  rotating review, per the ownership table in the runbook (P2).
- Every non-trivial piece of work is an issue or a runbook task stating **inputs,
  outputs, acceptance checks, owner, reviewer**.
- Keep notebooks exploratory and figures under `reports/figures/`; large media stays
  out of git (see `.gitignore`).

### Commits: Conventional Commits with tags

Every commit message is one line of the form:

```
<type>(<scope>): <imperative subject, <=72 chars>
```

Optionally followed by a body explaining *why*, and a footer referencing the runbook
stage, e.g. `Runbook: P1`.

Allowed types:

| Type | Use for |
|---|---|
| `feat` | new pipeline capability (encoder stage, channel model, metric, CLI) |
| `fix` | behavior corrections, including numerical/coding bugs |
| `docs` | prose: README, runbook, methodology, CONTRIBUTING, references |
| `test` | new or changed tests, test fixtures |
| `refactor` | no behavior change |
| `perf` | faster without changing outputs (say which run proves it) |
| `build` | dependencies, packaging, `environment.yml`, `pyproject.toml` |
| `chore` | gitignore, formatting, tooling |
| `revert` | reverts a previous commit |

Repo scopes: `codec`, `io`, `data`, `entropy`, `transport`, `channel`, `metrics`,
`motion`, `model`, `experiment`, `reports`, `notebook`, `docs`, `tests`, `build`.

Good examples (from real history):

```
feat(data): manifest-driven download, audit, and balanced block sampling
fix(io): normalize 420 chroma variants so header-less Y4M files parse
test(entropy): round-trip Huffman payloads against reference byte counts
docs: add contributing guide with conventional commits and semver tags
```

Rules:

- One logical change per commit; stage files explicitly (`git add <paths>`), never
  `git add -A`. A commit should be reviewable on its own diff.
- Never mix type changes (no `feat` + `docs` in one commit; the docs that *describe*
  the feature are part of the `feat`).
- Subject in imperative mood, no trailing period, no "added" / "fixed X bug".
- WIP commits stay local; history that lands on `main` is clean. Do not rewrite
  pushed history without team agreement.

## 5. Versioning: SemVer tags

Versions are **annotated git tags** following [SemVer](https://semver.org/):
`v<major>.<minor>.<patch>`.

```powershell
git tag -a v0.2.0 -m "P1 baseline: VQ/RVQ evidence on train split"
git push origin main --tags
```

Policy for this project:

- **Patch** (`v0.1.0` → `v0.1.1`): fixes, test additions, docs, refactors — anything
  that changes no interface and no result.
- **Minor** (`v0.1.x` → `v0.2.0`): a completed runbook stage gate (P0 → P1 → P2) or
  a new committed capability (e.g. entropy-coded byte stream, inter mode).
- **Major** (`v0.x` → `v1.0.0`): the frozen final evaluation for the course
  deliverable. Until then the major stays `0`, signalling that interfaces may still
  change.

Milestone mapping (team-confirmed dates live in the runbook): tag `v0.1.0` at the
proposal gate, `v0.2.0` at the midterm gate, and `v1.0.0` at the final report/video.

Tag rules:

- Only tag commits on `main` that pass the full Definition of Done.
- Tags are immutable. A broken tag is not deleted and re-created; cut the next
  patch/minor version instead.
- Tag messages name the gate and point at the run directory or report that proves it.

## 6. Reporting and results

- `reports/results.csv` is the append-only aggregate registry; runs add rows, they
  never rewrite them.
- New result figures go to `reports/figures/<topic>/` and are produced by committed
  code (notebook or `vcrvq/`), not by hand.
- If a result looks wrong, re-run under a new run directory and supersede the old row
  in the registry with a `supersedes` note — never edit the old run.

## 7. Code style

- Match the module you are editing; `vcrvq/` uses type hints, short docstrings, and
  numpy-first idioms.
- `make format` (black, line length 99) then `make lint` (flake8 + isort + black
  check) before committing code changes.
- Keep `vcrvq/` importable without the `preview` stack: heavy/optional dependencies
  (OpenCV, mediapy) are imported lazily inside functions with a helpful
  `ImportError`, as `vcrvq.io.read_rgb_frames` does.

## 8. Where things go

| Change | Location |
|---|---|
| Codec / transport / channel code | `vcrvq/` + `tests/` |
| Data manifest or splits | `configs/datasets.yaml` + re-audit JSON |
| Pipeline experiment definitions | `configs/experiments/` |
| Exploratory analysis | `notebooks/` + `reports/figures/<topic>/` |
| Methodology and interfaces | `docs/docs/` |
| Result schema / registry | `reports/README.md`, `reports/results.csv` |

When in doubt: small commits, explicit staging, green tests, tag the gates.
