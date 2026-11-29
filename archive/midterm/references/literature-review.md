# Annotated literature review

This is a targeted, reproducibility-oriented review, not an exhaustive systematic review. Consensus and SciSpace were the primary discovery tools. Evidence levels distinguish indexed abstracts from tool-retrieved method summaries; implementation standards and dataset metadata use official sources.

## Quantizer design

### Linde, Buzo, and Gray (1980), “An Algorithm for Vector Quantizer Design”

- Evidence: indexed abstract and bibliographic record; full text not reviewed here.
- Method: iterative vector-quantizer design from a distribution or long training sequence, supporting general distortion measures and block lengths.
- Assumptions/limits: iterative descent reaches a local solution and depends on initialization/training support; the abstract does not prescribe this project's empty-cluster policy.
- Project consequence: implement transparent assignment/centroid iterations, three starts, convergence logs, deterministic ties, and explicit empty-cluster reseeding.

### Barnes, Rizvi, and Nasrabadi (1996), “Advances in residual vector quantization: a review”

- Evidence: indexed abstract.
- Method: surveys fixed/variable-rate, predictive, finite-state, jointly optimized, and progressive RVQ designs.
- Assumptions/limits: the review covers designs broader than our greedy baseline; their guarantees cannot be transferred automatically.
- Project consequence: call our model greedy sequential RVQ, log stage contributions empirically, and avoid assumed geometric decay.

### Chou, Lookabaugh, and Gray (1989), “Entropy-Constrained Vector Quantization”

- Evidence: indexed abstract.
- Method: Lagrangian iterative descent minimizes distortion subject to entropy/rate, estimating cluster probabilities as part of design.
- Assumptions/limits: reported gains concern specific sources/rates and locally optimal designs.
- Project consequence: distinguish post-hoc Huffman coding from rate-aware ECVQ; keep ECVQ secondary until baseline evidence is complete.

### Kossentini, Smith, and Barnes (1993), “Entropy-constrained residual vector quantization”

- Evidence: indexed abstract.
- Method: variable-rate RVQ exploits source entropy and targets lower memory/search cost than unconstrained large VQ.
- Assumptions/limits: conference abstract results do not establish video gains for our data.
- Project consequence: report codebook bytes, training/search time, and RD outcomes; do not promise improvement.

### Kossentini, Chung, and Smith (1996), “Conditional entropy-constrained residual VQ with application to image coding”

- Evidence: indexed abstract.
- Method: conditions entropy models on neighboring vector information and supports progressive transmission.
- Assumptions/limits: image-coding context models introduce dependencies and synchronization requirements.
- Project consequence: reserve conditional coding as future work and note packet-loss synchronization risk.

## Unequal protection and loss

### Ihidoussene, Lecuire, and Lepage (2002), “An unequal error protection using Reed-Solomon codes for real-time MPEG video stream”

- Evidence: indexed abstract plus SciSpace method extraction.
- Method: frame-importance-dependent Reed–Solomon erasure redundancy with processing latency and bandwidth/PSNR tradeoffs.
- Assumptions/limits: MPEG frame types differ from RVQ stages, and implementation timing depends on platform.
- Project consequence: match total parity, packetization, and buffering; report runtime as well as quality.

### Bouabdallah and Lacan (2006), “Dependency-aware unequal erasure protection codes”

- Evidence: indexed abstract plus SciSpace method extraction.
- Method: incorporates packet dependencies into the erasure-code generator rather than coding independent importance classes.
- Assumptions/limits: its dependency-aware construction is more sophisticated than our independent per-stage groups.
- Project consequence: measure useful contiguous RVQ prefixes and describe our simpler FEC honestly.

### Haghifam, Badr, and Khisti (2018), “Streaming Codes with Unequal Error Protection against Burst Losses”

- Evidence: indexed abstract plus SciSpace method extraction.
- Method: symbol- and packet-level UEP with deadline/burst recovery guarantees and Gilbert-channel simulation.
- Assumptions/limits: theory applies to defined streaming-code constructions, not arbitrary frame-level RS.
- Project consequence: expose burst length and delay, but do not claim their guarantees.

### Yajnik, Moon, Kurose, and Towsley (1999), “Measurement and Modelling of the Temporal Dependence in Packet Loss”

- Evidence: indexed abstract with quantitative trace summary.
- Method: compares Bernoulli, two-state Markov, and higher-order models on measured loss traces.
- Finding/limit: several traces require higher-order dependence; a two-state model is not universally adequate.
- Project consequence: use IID and two-state erasures as controlled stress tests and state their limits.

### Wang and Zhu (1998), “Error Control and Concealment for Video Communication: A Review”

- Evidence: indexed abstract.
- Method: organizes source-side redundancy, decoder postprocessing, and interactive concealment.
- Assumptions/limits: broad review; it does not validate our specific temporal-copy policy.
- Project consequence: hold concealment fixed during FEC comparison and separate encoder protection from decoder concealment.

## Quality and comparison

### Wang, Bovik, Sheikh, and Simoncelli (2004), “Image Quality Assessment: From Error Visibility to Structural Similarity”

- Evidence: indexed abstract.
- Method: structural-information degradation complements pixel-error measures and is compared with subjective ratings on JPEG/JPEG2000 images.
- Assumptions/limits: frame SSIM does not capture all temporal video perception.
- Project consequence: report SSIM next to PSNR without treating it as a complete perceptual metric.

### Herglotz et al. (2024 volume; 2023 online), “The Bjøntegaard Bible” and Barman, Martini, and Reznik (2024), BD tutorial

- Evidence: indexed abstracts; bibliographic year discrepancy recorded explicitly.
- Method: analyze BD interpolation error, metric transformations, support points, and failure cases.
- Assumptions/limits: BD summarizes only a shared curve interval and can hide per-sequence differences.
- Project consequence: use per-sequence log-rate PCHIP, at least four points, common intervals, curve plots, and no extrapolation.

## Research gap and claim boundary

The papers support progressive representations and importance-based protection, but they do not establish that a fixed 8:4:2:1 allocation must outperform equal protection for greedy RVQ on these sequences. The study contributes a controlled codec implementation, equal-budget experiment, and diagnosis of content/loss regimes. It does not claim invention of UEP or RVQ.
