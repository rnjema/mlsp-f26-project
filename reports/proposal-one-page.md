# Robust RVQ video compression under packet loss

**Team:** Ramsey Ith Njema; [Member B]; [Member C]  
**Course:** CMU 11-755, Fall 2026 · **Proposal due:** October 31, 2026

## Question and contribution

We will build a reproducible, non-neural YUV420 video codec and test one focused
hypothesis: **at the same transmitted bitrate, does allocating more error
protection to earlier residual-vector-quantization (RVQ) stages improve
reconstruction under independent and burst packet loss?** The contribution is a
controlled application of established VQ, progressive coding, and unequal error
protection—not a claim that stage-aware protection is new. A negative or
content-dependent result is valid if rate matching and uncertainty are sound.

## Data selection and initial exploration

We use exact CIF Y4M variants from the public Xiph collection, split by sequence
before any block sampling. Akiyo, News, and Mother & Daughter train codebooks and
entropy tables; Hall Monitor selects configurations; Foreman and Football remain
held out for final evaluation. All six files are downloaded and pass committed
SHA-256, dimensions, frame rate, chroma, and frame-count checks (1,760 frames;
352×288; 8-bit YUV420). Development is luma-first, but every final color result
will code Y, Cb, and Cr rather than copying reference chroma.

| Split | Sequences | Temporal luma MAE (frame-to-frame) |
|---|---|---:|
| Train | Akiyo / News / Mother & Daughter | 0.70 / 1.79 / 1.90 |
| Validation | Hall Monitor | 2.65 |
| Held-out test | Foreman / Football | 8.28 / 16.82 |

This spread gives low-motion training material, a moderate validation clip, and
two deliberately harder motion tests. Football is the primary stress sequence;
its high temporal variation is observed for characterization only and will not
be used to select models or protection policies.

## Method and experiment design

The staged path is **audited frames → 8×8 luma blocks → single-stage VQ → greedy
RVQ → canonical Huffman streams → stage-separable packets → equal/unequal
Reed–Solomon protection → IID or Gilbert burst loss → prefix decoding and
temporal concealment → quality/rate/recovery evaluation**. The full block diagram
is [Figure 1: proposed experimental flow](figures/project-plan.html); its
[editable source](figures/project-plan.dataflow.json) is also committed.

The baseline ladder is identity, VQ (`K={16,64,256,1024}`), intra RVQ
(`K=256`, `L={1,2,4,6}`), entropy-coded RVQ, then reconstructed-reference inter
prediction. For the main `L=4` study, both protection policies use the same source
stream, packet order, headers, padding, 1,200-byte limit, buffering, concealment,
and total parity bytes. Equal protection follows stage packet counts; UEP applies
weights `8:4:2:1`. We pair ten channel seeds at 0%, 1%, 3%, and 5% loss and test
IID plus a two-state burst model.

## Metrics and proposal-stage evidence

Primary quality is sequence PSNR-Y from pooled MSE. Secondary outputs are mean
frame SSIM-Y, per-frame traces, chroma quality, transmitted bpp/kbps (including
lost packets, headers, models, padding, motion, and parity), usable RVQ prefix,
recovery time, runtime, memory, and per-sequence BD-rate only on shared quality
intervals. Paired 95% bootstrap intervals over channel seeds quantify channel
variability, not generalization to all content.

On 4,096 balanced training blocks and 4,096 Hall Monitor validation blocks, the
first real-data sweep obtained **19.65, 20.95, and 22.15 dB** sample PSNR-Y for VQ
`K={16,64,256}`. A two-stage `K=64` RVQ obtained **22.82 dB**. These figures use
theoretical index rates (0.0625–0.1875 bpp) and sampled blocks, so they establish
pipeline sanity and progressive refinement—not final video RD performance. The
`K=16` run reached its 25-iteration cap and is flagged non-converged. Twenty-one
automated correctness tests pass, including exact identity, entropy round trips,
zero-loss packet equivalence, FEC capacity, deterministic channel traces, Y4M
I/O, motion prediction, and end-to-end smoke execution.

## Work plan

Member A owns VQ/RVQ and encoder diagnostics; Member B owns data, decoder,
motion, concealment, and metrics; Member C owns entropy, packetization, channel,
FEC, and experiment orchestration. All review interfaces in rotation. The
midpoint report on **November 14** will contain the literature review, baselines,
methodology, and initial results; the final report and 10-minute video are due
**December 3, 2026**. If time slips, we cut ECVQ and sensitivities before the
correct baseline, equal-byte UEP comparison, or held-out evaluation.

**Literature basis:** Linde–Buzo–Gray quantizer design, Barnes et al. on RVQ,
Wang and Zhu on error control/concealment, Wang et al. on SSIM, and
dependency-aware/streaming UEP work summarized in
[`references/literature-review.md`](../references/literature-review.md).
