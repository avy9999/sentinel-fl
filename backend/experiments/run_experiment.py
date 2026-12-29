from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

import numpy as np
import torch

from backend.data.prepare_data import prepare
from backend.encryption.ckks import CKKSModule
from backend.federated.fedavg import fed_avg
from backend.models.ids_model import IDSModel
from backend.models.train import evaluate_model, set_seed, train_local

CLIENT_NAMES = ["Hospital", "Bank", "Manufacturing"]


class ExperimentEventBus:
    def __init__(self) -> None:
        self.events: list[dict] = []

    def publish(self, event_type: str, **fields: object) -> dict:
        event = {
            "event_type": event_type,
            "timestamp": time.time(),
            "run_id": fields.pop("run_id", None),
            **fields,
        }
        self.events.append(event)
        return event


def flatten_model(model: torch.nn.Module) -> np.ndarray:
    return np.concatenate([
        value.detach().cpu().numpy().reshape(-1)
        for value in model.state_dict().values()
    ])


def load_flat_model(model: torch.nn.Module, values: np.ndarray) -> None:
    offset = 0
    with torch.no_grad():
        for key, value in model.state_dict().items():
            size = value.numel()
            model.state_dict()[key].copy_(
                torch.as_tensor(values[offset:offset + size], dtype=value.dtype).view_as(value)
            )
            offset += size


def run_experiment(
    partition_mode: str = "iid",
    rounds: int = 3,
    local_epochs: int = 1,
    seed: int = 42,
    encrypted: bool = False,
    source_csv: Path | None = None,
) -> dict:
    set_seed(seed)
    run_id = str(uuid.uuid4())[:8]
    bus = ExperimentEventBus()
    data_dir = Path(__file__).parents[1] / "data"
    metadata = prepare(data_dir, source_csv, partition_mode, seed)
    processed = data_dir / "processed"
    partitions = data_dir / "partitions"

    x_val = np.load(processed / "x_val.npy")
    y_val = np.load(processed / "y_val.npy")
    x_test = np.load(processed / "x_test.npy")
    y_test = np.load(processed / "y_test.npy")
    input_dim = metadata["num_features"]
    num_classes = metadata["num_classes"]
    global_model = IDSModel(input_dim, num_classes)
    ckks = CKKSModule() if encrypted else None

    bus.publish("experiment_started", run_id=run_id, mode="ckks" if encrypted else "plaintext",
                round=0, status="running")
    rounds_log = []
    encrypted_bytes = 0

    for round_number in range(1, rounds + 1):
        client_models = []
        sample_counts = []
        for client_id, name in enumerate(CLIENT_NAMES):
            slug = name.lower()
            x = np.load(partitions / f"{slug}_x.npy")
            y = np.load(partitions / f"{slug}_y.npy")
            sample_counts.append(len(y))
            bus.publish("client_training_started", run_id=run_id, client=name,
                        round=round_number, status="running")
            client_model, timing = train_local(
                global_model, x, y, epochs=local_epochs, seed=seed + round_number + client_id
            )
            client_models.append(client_model)
            bus.publish("client_training_completed", run_id=run_id, client=name,
                        round=round_number, duration_seconds=timing["local_training_seconds"])
            bus.publish("client_update_created", run_id=run_id, client=name,
                        round=round_number, plaintext_bytes=int(flatten_model(client_model).nbytes))

            if encrypted:
                weight = len(y) / sum(sample_counts)
                weighted_values = flatten_model(client_model) * weight
                chunks = [
                    weighted_values[index:index + 16384]
                    for index in range(0, len(weighted_values), 16384)
                ]
                for chunk in chunks:
                    _, encryption_timing = ckks.encrypt(chunk)
                    encrypted_bytes += encryption_timing["ciphertext_bytes"]
                bus.publish("client_update_encrypted", run_id=run_id, client=name,
                            round=round_number, ciphertext_bytes=encryption_timing["ciphertext_bytes"])

        bus.publish("aggregation_started", run_id=run_id, round=round_number)
        if encrypted:
            flattened = []
            ciphertext_sizes = []
            ckks = CKKSModule()
            vector_size = len(flatten_model(client_models[0]))
            total_weights = sum(sample_counts)
            for start in range(0, vector_size, 16384):
                ciphertexts = []
                for client_model, count in zip(client_models, sample_counts):
                    values = flatten_model(client_model)[start:start + 16384] * (count / total_weights)
                    ciphertext, timing = ckks.encrypt(values)
                    ciphertexts.append(ciphertext)
                    ciphertext_sizes.append(timing["ciphertext_bytes"])
                aggregate_ciphertext, aggregation_seconds = ckks.aggregate(ciphertexts)
                decrypted_chunk, decryption_seconds = ckks.decrypt(aggregate_ciphertext)
                flattened.extend(decrypted_chunk)
            approximated = np.asarray(flattened[:vector_size], dtype=np.float32)
            plaintext_flat = np.zeros(vector_size, dtype=np.float32)
            total = sum(sample_counts)
            for client_model, count in zip(client_models, sample_counts):
                plaintext_flat += flatten_model(client_model) * (count / total)
            max_error = float(np.max(np.abs(plaintext_flat - approximated)))
            load_flat_model(global_model, approximated)
            aggregation_seconds = aggregation_seconds
            decryption_seconds = decryption_seconds
            bus.publish("encrypted_update_received", run_id=run_id, round=round_number)
            bus.publish("aggregation_completed", run_id=run_id, round=round_number,
                        ckks_max_error=max_error)
        else:
            global_model, aggregation_seconds = fed_avg(global_model, client_models, sample_counts)
            max_error = 0.0
            bus.publish("aggregation_completed", run_id=run_id, round=round_number)

        global_metrics = evaluate_model(global_model, x_val, y_val)
        round_record = {
            "round": round_number,
            "participating_clients": CLIENT_NAMES,
            "samples_per_client": sample_counts,
            "aggregation_seconds": aggregation_seconds,
            "macro_f1": global_metrics["macro_f1"],
            "accuracy": global_metrics["accuracy"],
            "encrypted_payload_bytes": sum(ciphertext_sizes) if encrypted else 0,
            "ckks_max_error": max_error,
        }
        rounds_log.append(round_record)
        bus.publish("global_model_distributed", run_id=run_id, round=round_number)
        bus.publish("round_completed", run_id=run_id, round=round_number,
                    macro_f1=global_metrics["macro_f1"])

    test_metrics = evaluate_model(global_model, x_test, y_test)
    bus.publish("experiment_completed", run_id=run_id, status="completed",
                round=rounds, accuracy=test_metrics["accuracy"], macro_f1=test_metrics["macro_f1"])

    results_dir = Path(__file__).parents[2] / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "run_id": run_id,
        "mode": "ckks" if encrypted else "plaintext",
        "partition_mode": partition_mode,
        "seed": seed,
        "rounds": rounds_log,
        "test_metrics": test_metrics,
        "metadata": metadata,
        "events": bus.events,
    }
    (results_dir / f"{run_id}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    checkpoint = results_dir / f"{run_id}.pt"
    torch.save(global_model.state_dict(), checkpoint)
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--encrypted", action="store_true")
    parser.add_argument("--partition", choices=["iid", "noniid"], default="iid")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    result = run_experiment(args.partition, args.rounds, encrypted=args.encrypted)
    print(json.dumps({
        "run_id": result["run_id"],
        "mode": result["mode"],
        "test_metrics": result["test_metrics"],
        "rounds": result["rounds"],
    }, indent=2))
