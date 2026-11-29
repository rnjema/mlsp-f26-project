# Repository interfaces

The dataset contract maps `configs/datasets.yaml` and immutable `data/raw` files to deterministic `YUVFrame` iteration, balanced block samples, an audit, and previews. Array order is frame-major; blocks are raster-ordered. Y is full resolution, while Cb/Cr are half width and height.

An `RVQModel` owns ordered codebooks, level shift, and training traces. Generated models must record training-manifest and resolved-config hashes, seeds, convergence, and codebook dimensions. Refinement stages reserve codeword zero.

The encoder maps canonical frames plus model/config to a serialized stream and byte-account breakdown. An inter encoder predicts from its reconstructed reference. It does not use the original prior frame after reconstruction.

The measured-byte stream container (`vcrvq/stream.py`) packs per-stage Huffman payloads into byte-aligned, self-delimiting (frame, stage) segments under a versioned header, with a CRC32 over the canonical code lengths. A packetizer can map segments directly to packets, and table drift is caught at decode.

Each stage has a canonical Huffman table learned from training indices, including all symbols. Packets are independently entropy-decodable, with at most 1,200 payload bytes. Headers identify frame, plane, stage, covered interval, FEC group, shard index, and source-shard count.

The channel returns erased positions plus a trace and depends only on its config/seed. The decoder performs FEC recovery, accepts a contiguous stage prefix, and temporally copies a co-located block when base information is missing; the first frame uses neutral values.

The evaluator maps aligned references, reconstructions, and accounting to per-frame metrics and one run summary. BD-rate and BD-quality integrate monotone PCHIP fits over shared rate/quality ranges. `vcrvq-baseline sweep` runs the full-video measured-byte protocol (identity check, VQ/RVQ sweep, BD-based selection) and writes an immutable run directory under `reports/runs/`. Workers write new immutable directories under `reports/runs`; only aggregation updates `reports/results.csv`. Provenance includes config/model hashes, Git state, dependencies, hardware/thread data, dataset/split, codec/channel seeds, timing, and every byte category.
