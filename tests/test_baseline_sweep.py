import csv
import json
from pathlib import Path

import numpy as np

from vcrvq.baseline import run_sweep
from vcrvq.io import YUVFrame, write_y4m


def _write_sequence(path: Path, frames: int, height: int = 48, width: int = 64, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    yuv = [
        YUVFrame(
            y=rng.integers(0, 256, (height, width), dtype=np.uint8),
            cb=rng.integers(0, 256, (height // 2, width // 2), dtype=np.uint8),
            cr=rng.integers(0, 256, (height // 2, width // 2), dtype=np.uint8),
        )
        for _ in range(frames)
    ]
    write_y4m(path, yuv)


def _write_manifest(path: Path, data_dir: Path, frames: int) -> None:
    sequence = (
        "  - id: {id}\n    role: {role}\n    filename: {id}.y4m\n"
        "    url: https://example.invalid/{id}.y4m\n"
        "    width: 64\n    height: 48\n    frames: {frames}\n    sha256: null\n"
    )
    path.write_text(
        "version: 1\nsource: test\ncanonical_format: yuv420p8\nsequences:\n"
        + sequence.format(id="train_a", role="train", frames=frames)
        + sequence.format(id="val_a", role="validation", frames=frames)
    )


def test_run_sweep_writes_immutable_run_directory(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_sequence(data_dir / "train_a.y4m", frames=3, seed=0)
    _write_sequence(data_dir / "val_a.y4m", frames=3, seed=1)
    manifest = tmp_path / "datasets.yaml"
    _write_manifest(manifest, data_dir, frames=3)

    run_dir = run_sweep(
        manifest=manifest,
        data_dir=data_dir,
        output_root=tmp_path / "runs",
        models_dir=tmp_path / "models",
        vq_ks=(16,),
        rvq_ks=(16,),
        rvq_stages=2,
        rvq_ref_k=16,
        train_blocks=48,
        max_frames=2,
        repeats=1,
        seed=0,
        block_size=8,
        max_iterations=5,
        include_test=False,
        keep_streams=False,
        retrain=False,
    )

    assert (run_dir / "config.yaml").exists()
    assert (run_dir / "metadata.json").exists()
    assert not (run_dir / "test.csv").exists()

    rows = list(csv.DictReader((run_dir / "validation.csv").open(encoding="utf-8")))
    assert [(row["method"], row["K"], row["L"]) for row in rows] == [
        ("VQ", "16", "1"),
        ("RVQ", "16", "1"),
        ("RVQ", "16", "2"),
    ]
    for row in rows:
        assert row["split"] == "val"
        assert int(row["frames"]) == 2
        assert int(row["stream_bytes"]) > 0
        assert np.isfinite(float(row["psnr_y"]))
        assert float(row["bpp"]) > float(row["bpp_stream"])
    rvq_rows = [row for row in rows if row["method"] == "RVQ"]
    assert float(rvq_rows[1]["psnr_y"]) > float(rvq_rows[0]["psnr_y"])

    selection = json.loads((run_dir / "selection.json").read_text(encoding="utf-8"))
    assert selection["rvq_k"] == 16
    assert selection["rvq_stages"] == 2

    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["result"]["validation_rows"] == 3
    assert metadata["result"]["test_rows"] == 0
