"""Dataset download, verification, audit, previews, and balanced block sampling."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np
import typer
import yaml

from vcrvq.blocks import extract_blocks, level_shift
from vcrvq.config import PROJ_ROOT, RAW_DATA_DIR, REPORTS_DIR
from vcrvq.io import count_frames, iter_y4m

app = typer.Typer(no_args_is_help=True)


def load_manifest(path: Path) -> dict[str, object]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if payload.get("version") != 1 or not payload.get("sequences"):
        raise ValueError("unsupported or empty dataset manifest")
    return payload


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_sequence(spec: dict[str, object], path: Path) -> dict[str, object]:
    info, frames = count_frames(path)
    expected_hash = spec.get("sha256")
    actual_hash = sha256_file(path)
    checks = {
        "width": info.width == int(spec["width"]),
        "height": info.height == int(spec["height"]),
        "frames": frames == int(spec["frames"]),
        "sha256": expected_hash in (None, actual_hash),
        "chroma": info.chroma.startswith("420"),
    }
    return {
        "id": spec["id"], "role": spec["role"], "path": str(path), "url": spec["url"],
        "width": info.width, "height": info.height, "frames": frames,
        "fps_numerator": info.fps.numerator, "fps_denominator": info.fps.denominator,
        "chroma": info.chroma, "bit_depth": 8, "sha256": actual_hash,
        "selected_frame_interval": [0, frames], "checks": checks, "passed": all(checks.values()),
    }


@app.command()
def download(
    manifest: Path = PROJ_ROOT / "configs" / "datasets.yaml",
    output_dir: Path = RAW_DATA_DIR,
    overwrite: bool = False,
) -> None:
    """Download the exact Xiph variants declared in the committed manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for spec in load_manifest(manifest)["sequences"]:
        destination = output_dir / str(spec["filename"])
        if destination.exists() and not overwrite:
            typer.echo(f"exists: {destination}")
            continue
        temporary = destination.with_suffix(destination.suffix + ".partial")
        typer.echo(f"downloading {spec['url']} -> {destination}")
        try:
            urllib.request.urlretrieve(str(spec["url"]), temporary)
            temporary.replace(destination)
        finally:
            if temporary.exists():
                temporary.unlink()


@app.command()
def audit(
    manifest: Path = PROJ_ROOT / "configs" / "datasets.yaml",
    data_dir: Path = RAW_DATA_DIR,
    output: Path = REPORTS_DIR / "data_audit.json",
) -> None:
    """Verify metadata, count frames, hash files, and emit preview PGM images."""
    reports = []
    preview_dir = REPORTS_DIR / "figures" / "data_previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    for spec in load_manifest(manifest)["sequences"]:
        path = data_dir / str(spec["filename"])
        if not path.exists():
            raise FileNotFoundError(path)
        result = audit_sequence(spec, path)
        reports.append(result)
        first = next(iter_y4m(path, limit=1)).y
        preview = preview_dir / f"{spec['id']}.pgm"
        preview.write_bytes(f"P5\n{first.shape[1]} {first.shape[0]}\n255\n".encode("ascii") + first.tobytes())
        typer.echo(f"{spec['id']}: {'PASS' if result['passed'] else 'FAIL'}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"manifest": str(manifest), "sequences": reports}, indent=2), encoding="utf-8")
    if not all(row["passed"] for row in reports):
        raise typer.Exit(code=1)


def balanced_luma_blocks(
    manifest: Path,
    data_dir: Path,
    role: str,
    total_blocks: int,
    seed: int,
    block_size: int = 8,
) -> np.ndarray:
    specs = [spec for spec in load_manifest(manifest)["sequences"] if spec["role"] == role]
    if not specs:
        raise ValueError(f"no sequences with role {role}")
    per_sequence = total_blocks // len(specs)
    extras = total_blocks % len(specs)
    rng = np.random.default_rng(seed)
    output = []
    for index, spec in enumerate(specs):
        candidates = []
        for frame in iter_y4m(data_dir / str(spec["filename"])):
            candidates.append(extract_blocks(frame.y, block_size))
        all_blocks = np.concatenate(candidates)
        count = per_sequence + int(index < extras)
        chosen = rng.choice(len(all_blocks), count, replace=len(all_blocks) < count)
        output.append(all_blocks[chosen])
    return level_shift(np.concatenate(output))


if __name__ == "__main__":
    app()
