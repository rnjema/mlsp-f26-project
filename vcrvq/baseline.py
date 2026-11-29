"""Small, reproducible real-data baseline exploration for proposal evidence."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import typer
import yaml

from vcrvq.blocks import extract_blocks, level_shift, merge_blocks, undo_level_shift
from vcrvq.config import PROJ_ROOT, RAW_DATA_DIR, REPORTS_DIR
from vcrvq.dataset import balanced_luma_blocks, load_manifest
from vcrvq.entropy import HuffmanTable
from vcrvq.io import iter_y4m, read_info
from vcrvq.metrics import bd_rate, global_ssim, psnr
from vcrvq.quantization import RVQModel, fit_best_vq, nearest_codewords
from vcrvq.stream import pack, read_stream, write_stream

app = typer.Typer(no_args_is_help=True)

SWEEP_COLUMNS = [
    "sequence", "split", "method", "K", "L", "frames", "stream_bytes", "model_bytes",
    "bpp", "bpp_stream", "kbps", "psnr_y", "ssim_y", "enc_fps", "dec_fps",
    "quantize_ms_per_frame", "huff_enc_ms_per_frame", "huff_dec_ms_per_frame",
    "reconstruct_ms_per_frame", "enc_ops_per_block", "dec_ops_per_block", "codebook_kb",
]


def _psnr(reference: np.ndarray, reconstruction: np.ndarray) -> float:
    error = float(np.mean((reference.astype(np.float64) - reconstruction.astype(np.float64)) ** 2))
    return math.inf if error == 0 else 10 * math.log10(255 * 255 / error)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _git_state() -> tuple[str, bool]:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJ_ROOT, check=True, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=PROJ_ROOT, check=True, capture_output=True, text=True).stdout.strip())
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return "unavailable", True


@app.command()
def explore(
    manifest: Path = PROJ_ROOT / "configs" / "datasets.yaml",
    data_dir: Path = RAW_DATA_DIR,
    output: Path = REPORTS_DIR / "exploration_baseline.csv",
    train_blocks: int = 4096,
    validation_blocks: int = 4096,
    max_iterations: int = 25,
) -> None:
    train = balanced_luma_blocks(manifest, data_dir, "train", train_blocks, seed=0)
    validation = balanced_luma_blocks(manifest, data_dir, "validation", validation_blocks, seed=1)
    rows: list[dict[str, object]] = []
    for size in (16, 64, 256):
        started = time.perf_counter()
        codebook, best, traces = fit_best_vq(train, size, seeds=(0, 1, 2), max_iterations=max_iterations, relative_tolerance=1e-4)
        indices, _ = nearest_codewords(validation, codebook)
        rows.append({
            "model": "VQ", "stages": 1, "codebook_size": size,
            "theoretical_index_bpp": math.log2(size) / 64,
            "validation_sample_psnr_y_db": _psnr(validation, codebook[indices]),
            "train_mse": best.distortions[-1], "selected_seed": best.seed,
            "converged": best.converged, "iterations": len(best.distortions),
            "restarts": len(traces), "train_seconds": time.perf_counter() - started,
        })
        typer.echo(f"VQ K={size}: {rows[-1]['validation_sample_psnr_y_db']:.3f} dB")
    started = time.perf_counter()
    model = RVQModel.fit(train, stages=2, codebook_size=64, seeds=(0, 1, 2), max_iterations=max_iterations, relative_tolerance=1e-4)
    indices, _ = model.encode(validation)
    rows.append({
        "model": "RVQ", "stages": 2, "codebook_size": 64,
        "theoretical_index_bpp": 2 * math.log2(64) / 64,
        "validation_sample_psnr_y_db": _psnr(validation, model.decode(indices)),
        "train_mse": model.traces[-1].distortions[-1],
        "selected_seed": "/".join(str(trace.seed) for trace in model.traces),
        "converged": all(trace.converged for trace in model.traces),
        "iterations": "/".join(str(len(trace.distortions)) for trace in model.traces),
        "restarts": 3, "train_seconds": time.perf_counter() - started,
    })
    typer.echo(f"RVQ L=2 K=64: {rows[-1]['validation_sample_psnr_y_db']:.3f} dB")
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _load_tables(path: Path, stages: int) -> list[HuffmanTable]:
    with np.load(path, allow_pickle=False) as data:
        return [HuffmanTable.deserialize(bytes(data[f"table_{stage}"])) for stage in range(stages)]


def _save_tables(path: Path, tables: list[HuffmanTable]) -> None:
    arrays = {
        f"table_{stage}": np.frombuffer(table.serialize(), dtype=np.uint8)
        for stage, table in enumerate(tables)
    }
    np.savez_compressed(path, **arrays)


def _fit_model(
    train_vectors: np.ndarray,
    codebook_size: int,
    stages: int,
    seed: int,
    max_iterations: int,
    models_dir: Path,
    retrain: bool,
) -> tuple[RVQModel, list[HuffmanTable]]:
    """Train or load a cached model; per-stage Huffman tables fit on encoded train indices."""
    models_dir.mkdir(parents=True, exist_ok=True)
    tag = f"rvq_k{codebook_size}_l{stages}"
    model_path, tables_path = models_dir / f"{tag}.npz", models_dir / f"{tag}_huffman.npz"
    if model_path.exists() and tables_path.exists() and not retrain:
        model = RVQModel.load(model_path)
        if [len(book) for book in model.codebooks] != [codebook_size] * stages:
            raise ValueError(f"cached model {model_path} has unexpected codebook sizes")
        return model, _load_tables(tables_path, stages)
    model = RVQModel.fit(
        train_vectors,
        stages=stages,
        codebook_size=codebook_size,
        seeds=(seed, seed + 1, seed + 2),
        max_iterations=max_iterations,
    )
    train_indices, _ = model.encode(train_vectors)
    tables = [
        HuffmanTable.from_counts(np.bincount(train_indices[stage], minlength=codebook_size))
        for stage in range(stages)
    ]
    model.save(model_path)
    _save_tables(tables_path, tables)
    return model, tables


def _strict_curve(points: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """Sort by rate and keep strictly quality-increasing points for BD integration."""
    kept: list[tuple[float, float]] = []
    for rate, quality in sorted(points):
        if not kept or quality > kept[-1][1]:
            kept.append((rate, quality))
    if len(kept) < 4:
        raise ValueError("curve needs at least four strictly monotone points")
    return (
        np.array([rate for rate, _ in kept], dtype=float),
        np.array([quality for _, quality in kept], dtype=float),
    )


def _evaluate_sequence(
    name: str,
    split: str,
    path: Path,
    model: RVQModel,
    tables: list[HuffmanTable],
    stages: int,
    method: str,
    codebook_size: int,
    block_size: int,
    stream_dir: Path,
    max_frames: int | None,
    repeats: int,
    keep_streams: bool,
    model_bytes: int,
    codebook_bytes: int,
) -> dict[str, object]:
    """Measured-byte evaluation of one configuration on one sequence."""
    prefix = RVQModel(model.codebooks[:stages], model.traces[:stages], model.level_shift)
    info = read_info(path)
    blocks_per_frame = (info.height // block_size) * (info.width // block_size)
    quantize_times: list[float] = []
    index_frames: list[np.ndarray] = []
    original: list[np.ndarray] = []
    for _ in range(max(1, repeats)):
        index_frames = []
        original = []
        started = time.perf_counter()
        for frame in iter_y4m(path, limit=max_frames):
            raw = extract_blocks(frame.y, block_size)
            if not np.array_equal(merge_blocks(raw, info.height, info.width, block_size), frame.y):
                raise AssertionError(f"{name}: block round trip is not exact")
            index_frames.append(prefix.encode(level_shift(raw))[0])
            original.append(frame.y)
        quantize_times.append(time.perf_counter() - started)
    indices = np.concatenate(index_frames, axis=1)
    original_stack = np.stack(original)
    n_frames = len(original)

    pack_times: list[float] = []
    unpack_times: list[float] = []
    reconstruct_times: list[float] = []
    stream_path = stream_dir / f"{name}_{method.lower()}_k{codebook_size}_l{stages}.rvqv"
    stream_bytes, recon = 0, original_stack
    for _ in range(max(1, repeats)):
        started = time.perf_counter()
        pack(indices, tables[:stages], info.height, info.width, block_size)
        pack_times.append(time.perf_counter() - started)
        stream_bytes = write_stream(stream_path, indices, tables[:stages], info.height, info.width, block_size)
        started = time.perf_counter()
        from_file, _ = read_stream(stream_path, tables[:stages])
        unpack_times.append(time.perf_counter() - started)
        if not np.array_equal(from_file, indices):
            raise AssertionError(f"{name} {method} K={codebook_size} L={stages}: stream round trip failed")
        started = time.perf_counter()
        blocks = undo_level_shift(prefix.decode(indices))
        recon = np.stack([
            merge_blocks(
                blocks[i * blocks_per_frame : (i + 1) * blocks_per_frame],
                info.height, info.width, block_size,
            )
            for i in range(n_frames)
        ])
        reconstruct_times.append(time.perf_counter() - started)
    if not keep_streams:
        stream_path.unlink()

    quantize = float(np.median(quantize_times))
    huff_enc = float(np.median(pack_times))
    huff_dec = float(np.median(unpack_times))
    reconstruct = float(np.median(reconstruct_times))
    total_bits = 8 * (stream_bytes + model_bytes)
    pixel_count = n_frames * info.height * info.width
    return {
        "sequence": name, "split": split, "method": method, "K": codebook_size, "L": stages,
        "frames": n_frames, "stream_bytes": stream_bytes, "model_bytes": model_bytes,
        "bpp": total_bits / pixel_count, "bpp_stream": 8 * stream_bytes / pixel_count,
        "kbps": total_bits * float(info.fps) / n_frames / 1000,
        "psnr_y": psnr(original_stack, recon), "ssim_y": global_ssim(original_stack, recon),
        "enc_fps": n_frames / (quantize + huff_enc), "dec_fps": n_frames / (huff_dec + reconstruct),
        "quantize_ms_per_frame": 1000 * quantize / n_frames,
        "huff_enc_ms_per_frame": 1000 * huff_enc / n_frames,
        "huff_dec_ms_per_frame": 1000 * huff_dec / n_frames,
        "reconstruct_ms_per_frame": 1000 * reconstruct / n_frames,
        "enc_ops_per_block": stages * codebook_size * 128,
        "dec_ops_per_block": stages * 64,
        "codebook_kb": codebook_bytes / 1024,
    }


def _select_rvq_k(
    rows: list[dict[str, object]], ref_k: int, rvq_ks: tuple[int, ...], rvq_stages: int
) -> dict[str, object]:
    def curve(k: int) -> tuple[np.ndarray, np.ndarray]:
        return _strict_curve([(float(r["bpp"]), float(r["psnr_y"])) for r in rows if r["method"] == "RVQ" and r["K"] == k])

    try:
        anchor_rate, anchor_quality = curve(ref_k)
    except ValueError:
        anchor_rate = anchor_quality = None
    bd: dict[str, float | None] = {}
    for k in rvq_ks:
        try:
            if anchor_rate is None or anchor_quality is None:
                raise ValueError("anchor curve is not strictly monotone")
            rate, quality = curve(k)
            bd[str(k)] = float(bd_rate(anchor_rate, anchor_quality, rate, quality))
        except ValueError:
            bd[str(k)] = None
    available = {k: value for k, value in bd.items() if value is not None}
    return {
        "criterion": f"lowest BD-rate (PSNR-Y, bpp incl. model) vs RVQ K={ref_k} on validation",
        "validation": sorted({str(r["sequence"]) for r in rows}),
        "bd_rate_percent": bd,
        "rvq_k": int(min(available, key=available.get)) if available else int(rvq_ks[0]),
        "rvq_stages": rvq_stages,
        "notes": "Curves filtered to strictly increasing quality before BD integration; null when fewer than four monotone points remain.",
    }


def run_sweep(
    manifest: Path,
    data_dir: Path,
    output_root: Path,
    models_dir: Path,
    vq_ks: tuple[int, ...],
    rvq_ks: tuple[int, ...],
    rvq_stages: int,
    rvq_ref_k: int,
    train_blocks: int,
    max_frames: int | None,
    repeats: int,
    seed: int,
    block_size: int,
    max_iterations: int,
    include_test: bool,
    keep_streams: bool,
    retrain: bool,
    config_id: str = "intra-rd-sweep",
) -> Path:
    sequences = load_manifest(manifest)["sequences"]
    config = {
        "id": config_id,
        "seed": seed,
        "codec": {
            "block_size": block_size,
            "vq_ks": list(vq_ks),
            "rvq_ks": list(rvq_ks),
            "rvq_stages": rvq_stages,
            "rvq_ref_k": rvq_ref_k,
            "max_iterations": max_iterations,
        },
        "data": {
            "manifest": str(manifest),
            "data_dir": str(data_dir),
            "train_blocks": train_blocks,
            "max_frames": max_frames,
        },
        "timing": {"repeats": repeats},
    }
    resolved = yaml.safe_dump(config, sort_keys=True).encode()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{timestamp}-{config_id}-{_sha256_bytes(resolved)[:8]}"
    destination = output_root / run_id
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "config.yaml").write_bytes(resolved)

    train_vectors = balanced_luma_blocks(manifest, data_dir, "train", train_blocks, seed=seed, block_size=block_size)
    specs = {(k, 1) for k in vq_ks} | {(k, rvq_stages) for k in rvq_ks} | {(rvq_ref_k, rvq_stages)}
    models: dict[tuple[int, int], tuple[RVQModel, list[HuffmanTable]]] = {}
    for codebook_size, stages in sorted(specs):
        models[(codebook_size, stages)] = _fit_model(
            train_vectors, codebook_size, stages, seed, max_iterations, models_dir, retrain
        )
        typer.echo(f"model ready: K={codebook_size} L={stages}")

    configs = [("VQ", k, 1, *models[(k, 1)]) for k in vq_ks]
    configs += [
        ("RVQ", k, stage_count, *models[(k, rvq_stages)])
        for k in rvq_ks
        for stage_count in range(1, rvq_stages + 1)
    ]

    stream_dir = destination / "streams"
    stream_dir.mkdir()
    split_rows: dict[str, list[dict[str, object]]] = {}
    for split in ["validation"] + (["test"] if include_test else []):
        rows: list[dict[str, object]] = []
        for spec in sequences:
            if str(spec["role"]) != split:
                continue
            name, path = str(spec["id"]), data_dir / str(spec["filename"])
            for method, codebook_size, stage_count, model, tables in configs:
                books = model.codebooks[:stage_count]
                stage_tables = tables[:stage_count]
                codebook_bytes = sum(book.nbytes for book in books)
                model_bytes = codebook_bytes + sum(len(table.serialize()) for table in stage_tables)
                row = _evaluate_sequence(
                    name=name,
                    split="val" if split == "validation" else "test",
                    path=path,
                    model=model,
                    tables=tables,
                    stages=stage_count,
                    method=method,
                    codebook_size=codebook_size,
                    block_size=block_size,
                    stream_dir=stream_dir,
                    max_frames=max_frames,
                    repeats=repeats,
                    keep_streams=keep_streams,
                    model_bytes=model_bytes,
                    codebook_bytes=codebook_bytes,
                )
                rows.append(row)
                typer.echo(
                    f"{name} {method} K={codebook_size} L={stage_count}: "
                    f"{row['bpp']:.4f} bpp, {row['psnr_y']:.2f} dB"
                )
        split_rows[split] = rows
        if rows:
            with (destination / f"{split}.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=SWEEP_COLUMNS)
                writer.writeheader()
                writer.writerows(rows)

    selection = None
    if split_rows.get("validation"):
        selection = _select_rvq_k(split_rows["validation"], rvq_ref_k, rvq_ks, rvq_stages)
        (destination / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")

    commit, dirty = _git_state()
    metadata = {
        "run_id": run_id,
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "git_dirty": dirty,
        "config_sha256": _sha256_bytes(resolved),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "result": {
            "validation_rows": len(split_rows.get("validation", [])),
            "test_rows": len(split_rows.get("test", [])),
            "selection": selection,
        },
        "notes": [
            "Training data is a balanced block sample of the train split (balanced_luma_blocks), not full-frame stride sampling.",
            "Rates count the frozen codebooks and Huffman tables once per sequence (bpp) plus stream-only bpp.",
            "Timing is wall-clock median over repeats and includes stream file I/O and Huffman table serialization.",
            "SSIM is the pooled global estimator (vcrvq.metrics.global_ssim).",
        ],
    }
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return destination


def _parse_ks(raw: str) -> tuple[int, ...]:
    return tuple(int(token) for token in raw.split(",") if token.strip())


@app.command()
def sweep(
    manifest: Path = PROJ_ROOT / "configs" / "datasets.yaml",
    data_dir: Path = RAW_DATA_DIR,
    output_root: Path = REPORTS_DIR / "runs",
    models_dir: Path = PROJ_ROOT / "models",
    vq_ks: str = "16,64,256,1024",
    rvq_ks: str = "16,64,256",
    rvq_stages: int = 6,
    rvq_ref_k: int = 256,
    train_blocks: int = 65536,
    max_frames: int | None = None,
    repeats: int = 1,
    seed: int = 0,
    block_size: int = 8,
    max_iterations: int = 25,
    include_test: bool = False,
    keep_streams: bool = False,
    retrain: bool = False,
) -> None:
    """Full-video measured-byte RD sweep; writes an immutable run directory.

    Validates on the validation split by default. The test split is evaluated
    only with --include-test and must then stay frozen per configs/datasets.yaml.
    """
    destination = run_sweep(
        manifest=manifest,
        data_dir=data_dir,
        output_root=output_root,
        models_dir=models_dir,
        vq_ks=_parse_ks(vq_ks),
        rvq_ks=_parse_ks(rvq_ks),
        rvq_stages=rvq_stages,
        rvq_ref_k=rvq_ref_k,
        train_blocks=train_blocks,
        max_frames=max_frames,
        repeats=repeats,
        seed=seed,
        block_size=block_size,
        max_iterations=max_iterations,
        include_test=include_test,
        keep_streams=keep_streams,
        retrain=retrain,
    )
    typer.echo(f"wrote run directory: {destination}")


if __name__ == "__main__":
    app()
