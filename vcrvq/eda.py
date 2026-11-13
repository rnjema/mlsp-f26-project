"""Streaming exploratory statistics for the declared video corpus."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import typer

from vcrvq.config import PROJ_ROOT, RAW_DATA_DIR, REPORTS_DIR
from vcrvq.dataset import load_manifest
from vcrvq.io import iter_y4m, read_info

app = typer.Typer(no_args_is_help=True)


def sequence_statistics(path: Path) -> dict[str, float | int | str]:
    info = read_info(path)
    pixel_count = 0
    total = total_square = 0.0
    horizontal_total = vertical_total = temporal_total = 0.0
    horizontal_count = vertical_count = temporal_count = 0
    frames = 0
    previous: np.ndarray | None = None
    histogram = np.zeros(32, dtype=np.int64)
    for frame in iter_y4m(path):
        y = frame.y.astype(np.float64)
        frames += 1
        pixel_count += y.size
        total += float(y.sum())
        total_square += float(np.sum(y * y))
        horizontal_total += float(np.abs(np.diff(y, axis=1)).sum())
        horizontal_count += y.shape[0] * (y.shape[1] - 1)
        vertical_total += float(np.abs(np.diff(y, axis=0)).sum())
        vertical_count += (y.shape[0] - 1) * y.shape[1]
        histogram += np.bincount((frame.y // 8).reshape(-1), minlength=32)
        if previous is not None:
            temporal_total += float(np.abs(y - previous).sum())
            temporal_count += y.size
        previous = y
    mean = total / pixel_count
    variance = max(total_square / pixel_count - mean * mean, 0.0)
    return {
        "frames": frames, "width": info.width, "height": info.height,
        "fps": float(info.fps), "duration_seconds": frames / float(info.fps),
        "luma_mean": mean, "luma_std": variance**0.5,
        "spatial_gradient_mae": (horizontal_total + vertical_total) / (horizontal_count + vertical_count),
        "temporal_frame_mae": temporal_total / max(temporal_count, 1),
        "histogram_32": histogram.tolist(),
    }


@app.command()
def summarize(
    manifest: Path = PROJ_ROOT / "configs" / "datasets.yaml",
    data_dir: Path = RAW_DATA_DIR,
    csv_output: Path = REPORTS_DIR / "eda_summary.csv",
    json_output: Path = REPORTS_DIR / "eda_summary.json",
) -> None:
    rows = []
    for spec in load_manifest(manifest)["sequences"]:
        statistics = sequence_statistics(data_dir / str(spec["filename"]))
        row = {"id": spec["id"], "role": spec["role"], **statistics}
        rows.append(row)
        typer.echo(
            f"{spec['id']}: mean={statistics['luma_mean']:.2f}, "
            f"spatial={statistics['spatial_gradient_mae']:.2f}, temporal={statistics['temporal_frame_mae']:.2f}"
        )
    json_output.write_text(json.dumps({"manifest": str(manifest), "sequences": rows}, indent=2), encoding="utf-8")
    fields = ["id", "role", "frames", "width", "height", "fps", "duration_seconds", "luma_mean", "luma_std", "spatial_gradient_mae", "temporal_frame_mae"]
    with csv_output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in rows)


if __name__ == "__main__":
    app()
