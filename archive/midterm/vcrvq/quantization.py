"""Explainable Lloyd/GLA vector quantization and greedy residual VQ."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


def nearest_codewords(vectors: np.ndarray, codebook: np.ndarray, chunk_size: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    vectors = np.asarray(vectors, dtype=np.float64)
    codebook = np.asarray(codebook, dtype=np.float64)
    if vectors.ndim != 2 or codebook.ndim != 2 or vectors.shape[1] != codebook.shape[1]:
        raise ValueError("vectors and codebook must be 2-D with matching feature dimensions")
    indices = np.empty(len(vectors), dtype=np.int32)
    distances = np.empty(len(vectors), dtype=np.float64)
    c_norm = np.sum(codebook * codebook, axis=1)
    for start in range(0, len(vectors), chunk_size):
        part = vectors[start : start + chunk_size]
        squared = np.sum(part * part, axis=1)[:, None] + c_norm[None, :] - 2 * part @ codebook.T
        squared = np.maximum(squared, 0.0)
        chosen = np.argmin(squared, axis=1)
        indices[start : start + len(part)] = chosen
        distances[start : start + len(part)] = squared[np.arange(len(part)), chosen]
    return indices, distances


@dataclass(frozen=True)
class TrainingTrace:
    seed: int
    distortions: tuple[float, ...]
    converged: bool
    empty_cluster_reseeds: int


def _initial_codebook(vectors: np.ndarray, size: int, rng: np.random.Generator, reserve_zero: bool) -> np.ndarray:
    if size < 1 or size > len(vectors) + int(reserve_zero):
        raise ValueError("codebook size is incompatible with the training set")
    codebook = np.empty((size, vectors.shape[1]), dtype=np.float64)
    start = 0
    if reserve_zero:
        codebook[0] = 0.0
        start = 1
    if start == size:
        return codebook
    first = int(rng.integers(len(vectors)))
    codebook[start] = vectors[first]
    closest = np.sum((vectors - codebook[start]) ** 2, axis=1)
    for position in range(start + 1, size):
        total = float(closest.sum())
        chosen = int(rng.integers(len(vectors))) if total <= 0 else int(rng.choice(len(vectors), p=closest / total))
        codebook[position] = vectors[chosen]
        closest = np.minimum(closest, np.sum((vectors - codebook[position]) ** 2, axis=1))
    return codebook


def lbg_fit(
    vectors: np.ndarray,
    size: int,
    seed: int = 0,
    max_iterations: int = 100,
    relative_tolerance: float = 1e-4,
    reserve_zero: bool = False,
) -> tuple[np.ndarray, TrainingTrace]:
    x = np.asarray(vectors, dtype=np.float64)
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("training vectors must be a finite, non-empty 2-D array")
    rng = np.random.default_rng(seed)
    codebook = _initial_codebook(x, size, rng, reserve_zero)
    distortions: list[float] = []
    reseeds = 0
    converged = False
    for _ in range(max_iterations):
        assignments, distance = nearest_codewords(x, codebook)
        distortion = float(np.mean(distance))
        distortions.append(distortion)
        updated = codebook.copy()
        first_trainable = 1 if reserve_zero else 0
        for cluster in range(first_trainable, size):
            members = x[assignments == cluster]
            if len(members):
                updated[cluster] = members.mean(axis=0)
            else:
                replacement = int(np.argmax(distance))
                updated[cluster] = x[replacement]
                distance[replacement] = -1
                reseeds += 1
        if reserve_zero:
            updated[0] = 0.0
        codebook = updated
        if len(distortions) > 1:
            denominator = max(abs(distortions[-2]), np.finfo(float).eps)
            if abs(distortions[-2] - distortions[-1]) / denominator <= relative_tolerance:
                converged = True
                break
    return codebook.astype(np.float32), TrainingTrace(seed, tuple(distortions), converged, reseeds)


def fit_best_vq(
    vectors: np.ndarray,
    size: int,
    seeds: tuple[int, ...] = (0, 1, 2),
    **kwargs: object,
) -> tuple[np.ndarray, TrainingTrace, tuple[TrainingTrace, ...]]:
    candidates = [lbg_fit(vectors, size, seed=seed, **kwargs) for seed in seeds]
    best = min(candidates, key=lambda item: item[1].distortions[-1])
    return best[0], best[1], tuple(item[1] for item in candidates)


@dataclass
class RVQModel:
    codebooks: list[np.ndarray]
    traces: list[TrainingTrace]
    level_shift: float = 128.0

    @classmethod
    def fit(
        cls,
        vectors: np.ndarray,
        stages: int,
        codebook_size: int,
        seeds: tuple[int, ...] = (0, 1, 2),
        max_iterations: int = 100,
        relative_tolerance: float = 1e-4,
        level_shift: float = 128.0,
    ) -> "RVQModel":
        residual = np.asarray(vectors, dtype=np.float64).copy()
        books: list[np.ndarray] = []
        traces: list[TrainingTrace] = []
        for stage in range(stages):
            book, trace, _ = fit_best_vq(
                residual,
                codebook_size,
                seeds=seeds,
                max_iterations=max_iterations,
                relative_tolerance=relative_tolerance,
                reserve_zero=stage > 0,
            )
            indices, _ = nearest_codewords(residual, book)
            before = np.sum(residual * residual, axis=1)
            candidate = residual - book[indices]
            after = np.sum(candidate * candidate, axis=1)
            if stage > 0 and np.any(after > before + 1e-7):
                raise AssertionError("zero-codeword refinement must not increase vector squared error")
            residual = candidate
            books.append(book)
            traces.append(trace)
        return cls(books, traces, level_shift)

    def encode(self, vectors: np.ndarray) -> tuple[np.ndarray, list[float]]:
        residual = np.asarray(vectors, dtype=np.float64).copy()
        encoded = np.empty((len(self.codebooks), len(residual)), dtype=np.int32)
        residual_mse: list[float] = []
        for stage, codebook in enumerate(self.codebooks):
            encoded[stage], _ = nearest_codewords(residual, codebook)
            residual -= codebook[encoded[stage]]
            residual_mse.append(float(np.mean(residual * residual)))
        return encoded, residual_mse

    def decode(self, indices: np.ndarray, stages: int | None = None) -> np.ndarray:
        count = len(self.codebooks) if stages is None else stages
        if indices.ndim != 2 or indices.shape[0] < count or not 0 <= count <= len(self.codebooks):
            raise ValueError("indices do not match requested stages")
        result = np.zeros((indices.shape[1], self.codebooks[0].shape[1]), dtype=np.float64)
        for stage in range(count):
            if np.any(indices[stage] < 0) or np.any(indices[stage] >= len(self.codebooks[stage])):
                raise ValueError("codeword index out of range")
            result += self.codebooks[stage][indices[stage]]
        return result.astype(np.float32)

    def save(self, path: Path, metadata: dict[str, object] | None = None) -> None:
        arrays = {f"codebook_{i}": book for i, book in enumerate(self.codebooks)}
        payload = {"level_shift": self.level_shift, "stages": len(self.codebooks), **(metadata or {})}
        np.savez_compressed(path, metadata=json.dumps(payload, sort_keys=True), **arrays)

    @classmethod
    def load(cls, path: Path) -> "RVQModel":
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"]))
            books = [data[f"codebook_{i}"].copy() for i in range(metadata["stages"])]
        return cls(books, [], float(metadata["level_shift"]))
