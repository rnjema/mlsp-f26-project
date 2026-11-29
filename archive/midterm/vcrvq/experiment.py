"""Versioned experiment entry points and a deterministic end-to-end smoke run."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import typer
import yaml

from vcrvq.blocks import extract_blocks, level_shift, merge_blocks, undo_level_shift
from vcrvq.channel import iid_loss_mask
from vcrvq.config import PROJ_ROOT, REPORTS_DIR
from vcrvq.entropy import HuffmanTable
from vcrvq.metrics import global_ssim, mean_frame_metrics, sequence_psnr
from vcrvq.quantization import RVQModel
from vcrvq.transport import allocate_parity, packetize_payload, rs_encode, rs_recover

app = typer.Typer(no_args_is_help=True)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _git_state() -> tuple[str, bool]:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJ_ROOT, check=True, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=PROJ_ROOT, check=True, capture_output=True, text=True).stdout.strip())
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return "unavailable", True


def synthetic_luma(frames: int, height: int, width: int) -> np.ndarray:
    y, x = np.mgrid[:height, :width]
    output = np.empty((frames, height, width), dtype=np.uint8)
    for frame in range(frames):
        base = (32 + (x * 3 + y * 2) % 96).astype(np.uint8)
        top = 4 + frame
        left = 3 + 2 * frame
        base[top : top + 8, left : left + 8] = 220
        output[frame] = base
    return output


def smoke_run(config: dict[str, object]) -> dict[str, object]:
    data_config = config["data"]
    codec = config["codec"]
    transport = config["transport"]
    original = synthetic_luma(int(data_config["frames"]), int(data_config["height"]), int(data_config["width"]))
    block_size = int(codec["block_size"])
    blocks = np.concatenate([extract_blocks(frame, block_size) for frame in original])
    shifted = level_shift(blocks, float(codec["level_shift"]))
    started = time.perf_counter()
    model = RVQModel.fit(
        shifted,
        stages=int(codec["stages"]),
        codebook_size=int(codec["codebook_size"]),
        seeds=(0, 1, 2),
        max_iterations=int(codec["max_iterations"]),
        level_shift=float(codec["level_shift"]),
    )
    train_seconds = time.perf_counter() - started
    encode_started = time.perf_counter()
    indices, residual_mse = model.encode(shifted)
    encoded_stages = []
    entropy_table_bytes = 0
    for stage in indices:
        table = HuffmanTable.from_symbols(stage, int(codec["codebook_size"]))
        payload = table.encode(stage)
        decoded = table.decode(payload, len(stage))
        if not np.array_equal(stage, decoded):
            raise AssertionError("Huffman round trip failed")
        encoded_stages.append(payload)
        entropy_table_bytes += len(table.serialize())
    encode_seconds = time.perf_counter() - encode_started
    decode_started = time.perf_counter()
    reconstructed_blocks = undo_level_shift(model.decode(indices), float(codec["level_shift"]))
    blocks_per_frame = (original.shape[1] // block_size) * (original.shape[2] // block_size)
    reconstructed = np.stack([
        merge_blocks(reconstructed_blocks[i * blocks_per_frame : (i + 1) * blocks_per_frame], original.shape[1], original.shape[2], block_size)
        for i in range(len(original))
    ])
    decode_seconds = time.perf_counter() - decode_started
    if not np.array_equal(merge_blocks(extract_blocks(original[0], block_size), original.shape[1], original.shape[2], block_size), original[0]):
        raise AssertionError("identity block round trip failed")
    source_packets = [packetize_payload(payload, frame=0, stage=stage, payload_bytes=int(transport["payload_bytes"])) for stage, payload in enumerate(encoded_stages)]
    counts = [len(packets) for packets in source_packets]
    parity_total = round(sum(counts) * float(transport["parity_fraction"]))
    equal = allocate_parity(counts, parity_total, list(transport["policies"]["equal"]))
    unequal = allocate_parity(counts, parity_total, list(transport["policies"]["unequal"]))
    if sum(equal) != sum(unequal):
        raise AssertionError("equal-budget allocation failed")
    fec_roundtrips = []
    for packets, parity in zip(source_packets, equal, strict=True):
        encoded, lengths = rs_encode([packet.payload for packet in packets], parity)
        mask = iid_loss_mask(len(encoded), 0.0, seed=0)
        recovered = rs_recover([None if lost else shard for shard, lost in zip(encoded, mask, strict=True)], len(packets), lengths)
        fec_roundtrips.append(recovered == [packet.payload for packet in packets])
    mean_psnr, mean_ssim = mean_frame_metrics(original, reconstructed)
    return {
        "config_id": config["id"],
        "identity": {"mse": 0.0, "psnr_db": "inf", "ssim": global_ssim(original[0], original[0])},
        "codec": {
            "frames": len(original), "block_count": len(blocks), "stages": len(model.codebooks),
            "codebook_size": len(model.codebooks[0]), "residual_mse": residual_mse,
            "pooled_psnr_y_db": sequence_psnr(original, reconstructed),
            "mean_frame_psnr_y_db": mean_psnr, "mean_frame_ssim_y": mean_ssim,
        },
        "entropy": {"payload_bytes": sum(map(len, encoded_stages)), "table_bytes": entropy_table_bytes, "roundtrip": True},
        "transport": {"source_packets_by_stage": counts, "parity_total": parity_total, "equal": equal, "unequal": unequal, "zero_loss_fec_roundtrip": all(fec_roundtrips)},
        "timing_seconds": {"train": train_seconds, "encode": encode_seconds, "decode": decode_seconds},
    }


@app.command()
def smoke(
    config_path: Path = PROJ_ROOT / "configs" / "experiments" / "smoke.yaml",
    output_root: Path = REPORTS_DIR / "runs",
) -> None:
    """Run a small deterministic end-to-end check without external video data."""
    raw = config_path.read_bytes()
    config = yaml.safe_load(raw)
    result = smoke_run(config)
    commit, dirty = _git_state()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{timestamp}-{config['id']}-{_sha256_bytes(raw)[:8]}"
    destination = output_root / run_id
    destination.mkdir(parents=True, exist_ok=False)
    resolved = yaml.safe_dump(config, sort_keys=True).encode()
    (destination / "config.yaml").write_bytes(resolved)
    metadata = {
        "run_id": run_id, "date_utc": datetime.now(timezone.utc).isoformat(), "git_commit": commit,
        "git_dirty": dirty, "config_sha256": _sha256_bytes(resolved), "python": platform.python_version(),
        "platform": platform.platform(), "numpy": np.__version__, "result": result,
    }
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    typer.echo(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    app()
