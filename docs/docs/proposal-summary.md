# Proposal-ready summary

## Robust residual vector quantization over lossy packet networks

Streaming video must trade compression efficiency against graceful degradation when packets are lost. We will build a complete non-neural YUV420 codec using vector quantization and multistage residual vector quantization, entropy-coded stage streams, predictive inter coding, packet erasures, forward error correction, and temporal concealment. Our research question is: **at equal transmitted bitrate, does allocating more protection to earlier RVQ stages improve reconstruction under independent and burst packet loss?**

The experiment uses sequence-disjoint public Xiph data. Akiyo, News, and Mother & Daughter CIF train codebooks and Huffman tables. Hall Monitor CIF is validation. Foreman and Football CIF are held-out tests. Data are audited for exact filename, dimensions, rational frame rate, chroma format, frame count, and SHA-256. Development is luma-first; final color claims require separately coded Y, Cb, and Cr.

The reference anchor is single-stage VQ on level-shifted, non-overlapping 8×8 luma blocks, trained with an explainable Lloyd/GLA implementation. The operating baseline is greedy RVQ with real canonical Huffman streams, integer-pixel reconstructed-reference motion prediction, systematic Reed–Solomon parity, IID loss, and co-located temporal concealment. Refinement stages include a zero codeword so a stage can be skipped without increasing pre-rounding vector error.

The extension treats RVQ output as a progressive layer hierarchy. At a fixed source stream and 20% total parity budget, equal protection allocates parity proportional to stage packet counts; stage-aware protection weights stages 8:4:2:1. Both policies use identical packet size, ordering, headers, padding, FEC grouping, buffering, concealment, and transmitted bytes. We test Bernoulli and two-state burst erasures at 0%, 1%, 3%, and 5% over ten paired seeds. The burst model is a controlled stress test rather than a universal Internet model.

The primary measure is sequence luma PSNR from pooled MSE. We also report mean frame PSNR/SSIM, per-frame traces, total transmitted bpp/kbps, byte categories, recovery time, encode/decode time, and peak memory. RD comparisons use per-sequence BD-rate only with at least four monotone points and a common quality interval. Paired confidence intervals describe channel-seed variability, not generalization to all video.

Member A owns quantization and stage diagnostics, Member B owns data, reconstruction, motion and metrics, and Member C owns entropy, transport, channels, FEC and experiment orchestration. Interfaces and acceptance checks are shared and rotate through peer review. The latest course announcement sets the one-page proposal for October 31, the midpoint report for November 14, and the final report/video for December 3, 2026. The midpoint must include the literature review, baselines, methodology, and initial results.

The contribution is a controlled application of established VQ, progressive coding, and unequal protection principles to an RVQ codec. We do not assume that unequal protection will win. A negative or content-dependent result is useful if the implementation, rate matching, and uncertainty analysis establish where the approach fails.

Current preliminary evidence includes both engineering and real-video checks. All six declared Xiph files pass exact SHA-256, metadata, and frame-count audits. The 1,760-frame corpus spans temporal luma MAE from 0.70 (Akiyo) to 16.82 (Football), supporting the choice of Football as a motion-heavy held-out stress case. On 4,096 balanced training blocks and 4,096 Hall Monitor validation blocks, the initial VQ sweep gives 19.65, 20.95, and 22.15 dB sample PSNR-Y for `K={16,64,256}`; a two-stage `K=64` RVQ gives 22.82 dB. These are theoretical-index-rate, sampled-block exploration results, not final entropy-coded video RD claims. The repository also passes 21 deterministic tests spanning identity metrics, VQ/RVQ, Huffman, packetization, Reed–Solomon recovery, channel models, Y4M I/O, motion prediction, and the synthetic end-to-end smoke path.

The complete visual experiment flow is committed as the standalone, exportable
`reports/figures/project-plan.html`, with its editable data-flow source beside it.
