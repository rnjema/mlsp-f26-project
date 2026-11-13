"""Small, reproducible real-data baseline exploration for proposal evidence."""

from __future__ import annotations

import csv
import math
from pathlib import Path
import time

import numpy as np
import typer

from vcrvq.config import PROJ_ROOT, RAW_DATA_DIR, REPORTS_DIR
from vcrvq.dataset import balanced_luma_blocks
from vcrvq.quantization import RVQModel, fit_best_vq, nearest_codewords

app = typer.Typer(no_args_is_help=True)


def _psnr(reference: np.ndarray, reconstruction: np.ndarray) -> float:
    error = float(np.mean((reference.astype(np.float64) - reconstruction.astype(np.float64)) ** 2))
    return math.inf if error == 0 else 10 * math.log10(255 * 255 / error)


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


if __name__ == "__main__":
    app()
