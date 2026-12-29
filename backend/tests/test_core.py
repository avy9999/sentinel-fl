from pathlib import Path

import numpy as np

import pytest

from backend.data.prepare_data import generate_synthetic, prepare, load_n_baiot
from backend.encryption.ckks import CKKSModule
from backend.experiments.run_experiment import run_experiment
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


def test_plaintext_fedavg():
    model = IDSModel(input_dim=30, num_classes=4)
    partners = [IDSModel(30, 4) for _ in range(3)]
    aggregate, duration = fed_avg(model, partners, [10, 20, 30])
    assert aggregate is not model
    assert duration >= 0


def test_ckks_vector_round_trip():
    ckks = CKKSModule(poly_modulus_degree=8192)
    assert ckks.slot_count == 4096
    values = [1.25, -2.5, 3.75]
    encrypted, timing = ckks.encrypt(values)
    decrypted, _ = ckks.decrypt(encrypted)
    assert timing["ciphertext_bytes"] > 0
    assert np.max(np.abs(np.asarray(decrypted[: len(values)]) - np.asarray(values))) < 1e-3


def test_ckks_rejects_oversized_vector():
    ckks = CKKSModule(poly_modulus_degree=8192)
    with pytest.raises(ValueError, match="slot capacity"):
        ckks.encrypt([0.0] * (ckks.slot_count + 1))


def test_ckks_model_chunk_shape():
    ckks = CKKSModule(poly_modulus_degree=16384)
    vector_size = 12484
    chunk_size = ckks.slot_count
    assert chunk_size == 8192
    raw = np.arange(vector_size, dtype=np.float32) * 1e-4
    chunks = [raw[start:start + chunk_size] for start in range(0, vector_size, chunk_size)]
    assert len(chunks) == 2
    assert all(len(chunk) <= chunk_size for chunk in chunks)
    recovered = []
    for chunk in chunks:
        encrypted, _ = ckks.encrypt(chunk.tolist())
        decrypted, _ = ckks.decrypt(encrypted)
        recovered.extend(decrypted[: len(chunk)])
    assert len(recovered) == vector_size
    assert np.max(np.abs(np.asarray(recovered) - raw)) < 1e-3


def test_ckks_server_context_has_no_secret_key():
    import tenseal as ts

    ckks = CKKSModule(poly_modulus_degree=8192)
    assert ckks.server_context.is_public()
    a = np.array([1.0, -2.0, 3.5], dtype=np.float32)
    b = np.array([0.5, 4.0, -1.5], dtype=np.float32)
    _, meta_a = ckks.encrypt((a * 0.4).tolist())
    _, meta_b = ckks.encrypt((b * 0.6).tolist())
    agg_blob, agg_sec = ckks.server_aggregate_serialized(
        [meta_a["serialized"], meta_b["serialized"]]
    )
    assert agg_sec >= 0
    server_ct = ts.ckks_vector_from(ckks.server_context, agg_blob)
    with pytest.raises(ValueError):
        server_ct.decrypt()
    decrypted, _ = ckks.decrypt_serialized(agg_blob)
    expected = a * 0.4 + b * 0.6
    assert np.max(np.abs(np.asarray(decrypted[:3]) - expected)) < 1e-3


def test_run_experiment_plaintext_summary():
    result = run_experiment(partition_mode="iid", rounds=2, encrypted=False, seed=7)
    assert result["mode"] == "plaintext"
    assert result["summary"]["total_plaintext_bytes"] > 0
    assert result["summary"]["total_ciphertext_bytes"] == 0
    assert len(result["test_metrics"]["per_f1"]) == result["metadata"]["num_classes"]
    assert any(e["event_type"] == "plaintext_update_sent" for e in result["events"])


def test_n_baiot_loader(tmp_path: Path):
    benign = np.random.default_rng(42).normal(size=(8, 115))
    mirai = np.random.default_rng(43).normal(size=(8, 115))
    np.savetxt(tmp_path / "1.benign.csv", benign, delimiter=",")
    np.savetxt(tmp_path / "2.mirai_udp.csv", mirai, delimiter=",")

    x, y, mapping = load_n_baiot(tmp_path)
    assert x.shape == (16, 115)
    assert set(y.tolist()) == set(range(len(mapping)))
    assert "benign" in mapping
