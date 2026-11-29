# Staged experiment runbook

## Frozen question and dates

**Question:** At equal transmitted bitrate, does allocating more error protection to earlier RVQ stages improve reconstruction under independent and burst packet loss?

The latest course announcement sets the one-page proposal for **October 31**, the midpoint report for **November 14**, and the final report/video for **December 3, 2026**. The midpoint must include the literature review, baselines, methodology, and initial results. These dates replace the conflicting dates in earlier blueprints and course PDFs.

Committed scope: non-neural luma-first/full-color VQ and RVQ, canonical Huffman streams, intra and predictive inter modes, packet erasures, temporal-copy concealment, and equal-budget equal/unequal protection. ECVQ is secondary. Wyner-Ziv, LDPC, arithmetic coding, Kalman concealment, and network emulation are deferred.

## System flow

```mermaid
flowchart TD
    A[Manifest and immutable Y4M] --> B[Audit: metadata, frames, SHA-256, preview]
    B --> C[Sequence-disjoint block sampler]
    C --> D[VQ / greedy RVQ training]
    D --> E[Intra or reconstructed-reference inter encoding]
    E --> F[Canonical Huffman stage payloads]
    F --> G[Stage-separable packets]
    G --> H[Equal or 8:4:2:1 RS allocation]
    H --> I[IID / two-state erasures]
    I --> J[RS recovery and contiguous-prefix decode]
    J --> K[Temporal-copy concealment]
    K --> L[PSNR, SSIM, rate, recovery, runtime]
    L --> M[Immutable run + aggregate registry]
```

## P0 — proposal foundation, Oct 29–30, initial owner

Run:

```powershell
python -m pytest -q
python -m vcrvq.experiment
python -m vcrvq.dataset download
python -m vcrvq.dataset audit
```

Outputs: working environment, exact manifest, audit and previews, literature synthesis, frozen metrics, sequence-disjoint split, smoke metadata.

Gate: all unit tests pass; six files pass the audit; the smoke run reports exact identity, entropy round trip, equal parity totals, and zero-loss FEC recovery. Put audited hashes into the committed manifest.

## P1 — first baseline evidence, Oct 30–31, initial owner

Train VQ with `K={16,64,256}` on a balanced 4,096-block sample. Run RVQ with `L={1,2}`, initially `K=64` if `K=256` exceeds the time budget. Record sampling, three restarts, convergence traces, codebook bytes, encode/decode time, and reconstruction previews.

Gate: fast assignment matches brute force on 1,000 sampled blocks; refinement residual MSE does not increase before rounding; validation results are labeled as theoretical index rate until Huffman serialization is included. Proposal claims cite only produced evidence.

## P2 — team handoff, Nov 1, all members

Demonstrate the smoke run together. Assign permanent ownership:

| Owner | Primary responsibility | Reviewer |
|---|---|---|
| Member A | VQ/RVQ, codebooks, encoder, stage diagnostics | Member B |
| Member B | Data, metrics, decoder, motion, concealment | Member C |
| Member C | Entropy, packetization, channel/FEC, experiment runner | Member A |

Every issue states inputs, outputs, acceptance checks, owner, and reviewer. Keep notebooks exploratory. Merge small interface changes after one rotating review. Hold two integration sessions weekly and exchange daily completed/blocker/next-handoff updates.

## R1 — intra codec and evaluation, Nov 1–6

Member A serializes VQ/RVQ models and training provenance. Member B validates exact frame/block/color reconstruction and metric alignment. Member C finalizes canonical Huffman packet payloads and immutable run output.

Gate: independent decoding uses only stream/bootstrap data; all alphabet symbols are encodable; truncated streams fail explicitly; validation RD curves use measured bytes; 0%-loss packetization is bit-exact relative to the entropy-decoded stream. Measured-byte RD curves are produced on main by `python -m vcrvq.baseline sweep`. The midterm-checkpoint validation/test evidence is registered in `reports/results.csv` (run id `20261112-midterm-checkpoint-6ffd011`, adopted from the parallel branch implementation); the frozen final evaluation must re-run on the consolidated `vcrvq` pipeline rather than cite those rows.

## R2 — midpoint integration, Nov 7–13

Implement stage packetization, IID loss, temporal copy, and preliminary stage-removal/error-sensitivity plots. Freeze the checkpoint on Nov 13.

Gate: channel traces are deterministic; empirical IID rate is within sampling uncertainty; equal-budget allocation totals match exactly; failure states appear in logs. The Nov 14 report contains the literature review, working intra pipeline, baseline RD evidence, methodology, initial results, and honest risks.

## R3 — inter and color, Nov 15–18

Member B leads integer-pixel SAD motion search, ±16 pixels, GOP 8, and full-color plane handling. Member A quantizes motion-compensated residuals. Member C counts motion data and protects it with base-stage data.

Gate: the encoder uses its reconstructed reference; zero-loss encoder/decoder prediction agrees; Y, Cb, and Cr are coded; uniform RS protection provides the operating resilience baseline.

## R4 — main UEP study, Nov 19–24

Freeze one validation-selected four-stage source stream. Compare equal weights 1:1:1:1 with UEP weights 8:4:2:1 at 20% parity. Hold source stream, total parity packets, headers, padding, packet order, FEC grouping, concealment, and one-frame delay fixed.

Run IID and mean-burst-5 channels at 0%, 1%, 3%, and 5%. Run 0% once; use seeds 0–9 elsewhere. Do not tune policies on Foreman or Football.

Gate: paired transmitted bytes match; test fixtures demonstrate RS recovery through its parity capacity and failure beyond it; per-sequence paired quality differences and 95% channel-seed bootstrap intervals are produced. A negative UEP result is retained.

## R5/R6 — frozen testing and report, Nov 25–Dec 3

Run Foreman and Football once with frozen settings, then parity fractions 10%/30% and burst lengths 2/10 for sensitivity. Generate per-sequence RD, quality-versus-loss, drift/recovery traces, stage contributions, runtime, and failure examples.

Audit each written claim against a run directory and configuration. Finish figures and prose by Nov 30; record the video Dec 1–2 after one timed dry run.

## Experiment priority

1. VQ `K={16,64,256,1024}` and RVQ `L={1,2,4,6}`, `K=256`.
2. Four-stage RVQ with `K={16,64,256}`.
3. Matched intra/inter comparison.
4. Main equal/UEP resilience experiment.
5. Parity and burst sensitivity.
6. ECVQ only after headline evidence is complete.

## Non-negotiable acceptance checks

- Identity block/Y4M paths give MSE 0, infinite PSNR, and SSIM 1.
- Metric inputs reject shape or alignment mismatches.
- Nearest-neighbor search matches brute force, including deterministic ties.
- Constant, zero-residual, empty-cluster, and zero-codeword cases pass.
- Huffman round trips support symbols unseen in training counts and reject truncation.
- RS recovers up to its supported erasures and fails beyond them.
- 0%-loss packetized output equals unpacketized decoded output.
- Equal/UEP paired runs transmit the same bytes.
- BD-rate retrieves known synthetic offsets and rejects unsupported curves.
- Repeated deterministic runs reproduce expected artifacts and metrics.

Do not use fixed PSNR targets, assumed geometric residual decay, guaranteed concealment ordering, guaranteed UEP gains, or “drift-free” claims as acceptance criteria.
