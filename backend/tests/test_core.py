from pathlib import Path

import numpy as np

from backend.data.prepare_data import generate_synthetic, prepare, load_n_baiot
from backend.encryption.ckks import CKKSModule
from backend.federated.fedavg import fed_avg
from backend.models.ids_model import IDSModel


def test_synthetic_data_shape():
    x, y = generate_synthetic(n_samples=300)
    assert x.shape[0] == y.shape[0]
    assert x.shape[1] == 30


def test_data_preparation(tmp_path: Path):
    metadata = prepare(tmp_path, partition_mode="iid", seed=7)
    assert metadata["num_classes"] == 4
    assert len(metadata["client_distributions"]) == 3


def test_plaintext_fedavg(tmp_path: Path):
    model = IDSModel(input_dim=30, num_classes=4)
    partners = [IDSModel(30, 4) for _ in range(3)]
    aggregate, duration = fed_avg(model, partners, [10, 20, 30])
    assert aggregate is not model
    assert duration >= 0


def test_ckks_vector_round_trip():
    ckks = CKKSModule(poly_modulus_degree=8192)
    values = [1.25, -2.5, 3.75]
    encrypted, timing = ckks.encrypt(values)
    decrypted, _ = ckks.decrypt(encrypted)
    assert timing["ciphertext_bytes"] > 0
    assert np.max(np.abs(np.asarray(decrypted) - np.asarray(values))) < 1e-3


def test_ckks_model_chunk_shape():
    ckks = CKKSModule(poly_modulus_degree=16384)
    vector_size = 12484
    chunk_size = 16384
    chunks = [
        np.arange(chunk_size, dtype=np.float32)[:vector_size][start:start + chunk_size]
        for start in range(0, vector_size, chunk_size)
    ]
    assert len(chunks) == 1
    assert len(chunks[0]) == vector_size
    encrypted, _ = ckks.encrypt(chunks[0].tolist())
    decrypted, _ = ckks.decrypt(encrypted)
    assert len(decrypted) >= vector_size


def test_n_baiot_loader(tmp_path: Path):
    benign = np.random.default_rng(42).normal(size=(8, 115))
    mirai = np.random.default_rng(43).normal(size=(8, 115))
    np.savetxt(tmp_path / "1.benign.csv", benign, delimiter=",")
    np.savetxt(tmp_path / "2.mirai_udp.csv", mirai, delimiter=",")

    x, y, mapping = load_n_baiot(tmp_path)
    assert x.shape == (16, 115)
    assert set(y.tolist()) == set(range(len(mapping)))
    assert "benign" in mapping
