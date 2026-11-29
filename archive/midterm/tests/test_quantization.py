from pathlib import Path

import numpy as np

from vcrvq.quantization import RVQModel, lbg_fit, nearest_codewords


def test_nearest_codewords_tie_uses_lowest_index() -> None:
    vectors = np.array([[0.0, 0.0], [2.0, 0.0]])
    codebook = np.array([[-1.0, 0.0], [1.0, 0.0]])
    indices, distances = nearest_codewords(vectors, codebook, chunk_size=1)
    assert indices.tolist() == [0, 1]
    assert distances.tolist() == [1.0, 1.0]


def test_lbg_handles_constant_vectors_and_empty_clusters() -> None:
    vectors = np.ones((20, 4), dtype=float)
    codebook, trace = lbg_fit(vectors, 4, seed=0, max_iterations=5)
    assert codebook.shape == (4, 4)
    assert np.isfinite(codebook).all()
    assert trace.empty_cluster_reseeds > 0


def test_rvq_zero_codeword_prevents_refinement_regression(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    vectors = rng.normal(size=(64, 4)).astype(np.float32)
    model = RVQModel.fit(vectors, stages=3, codebook_size=4, seeds=(0,), max_iterations=10)
    indices, residual_mse = model.encode(vectors)
    assert np.all(np.diff(residual_mse) <= 1e-7)
    reconstruction = model.decode(indices)
    assert reconstruction.shape == vectors.shape
    path = tmp_path / "model.npz"
    model.save(path, {"training_manifest_sha256": "test"})
    loaded = RVQModel.load(path)
    assert np.allclose(loaded.decode(indices), reconstruction)
