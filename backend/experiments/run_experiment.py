from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from backend.data.prepare_data import prepare
from backend.encryption.ckks import CKKSModule
from backend.federated.fedavg import fed_avg
from backend.models.ids_model import IDSModel
from backend.models.train import evaluate_model, set_seed, train_local

CLIENT_NAMES = ["Hospital", "Bank", "Manufacturing"]
EventCallback = Callable[[dict], None]


class ExperimentEventBus:
    def __init__(self, on_event: EventCallback | None = None) -> None:
        self.events: list[dict] = []
        self.on_event = on_event

    def publish(self, event_type: str, **fields: object) -> dict:
        event = {
            "event_type": event_type,
            "timestamp": time.time(),
            "run_id": fields.pop("run_id", None),
            **fields,
        }
        self.events.append(event)
        if self.on_event is not None:
            self.on_event(event)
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
    dataset: str = "auto",
    poly_modulus_degree: int = 16384,
    on_event: EventCallback | None = None,
) -> dict:
    set_seed(seed)
    run_id = str(uuid.uuid4())[:8]
    created_at = time.time()
    experiment_started = time.perf_counter()
    bus = ExperimentEventBus(on_event=on_event)

    data_dir = Path(__file__).parents[1] / "data"
    metadata = prepare(data_dir, source_csv, partition_mode, seed, dataset=dataset)
    processed = data_dir / "processed"
    partitions = data_dir / "partitions"

    x_val = np.load(processed / "x_val.npy")
    y_val = np.load(processed / "y_val.npy")
    x_test = np.load(processed / "x_test.npy")
    y_test = np.load(processed / "y_test.npy")
    input_dim = metadata["num_features"]
    num_classes = metadata["num_classes"]
    global_model = IDSModel(input_dim, num_classes)

    # Create a single keypair per experiment; server uses ckks.server_context
    # (stripped of the secret key) for homomorphic aggregation.
    ckks = CKKSModule(poly_modulus_degree=poly_modulus_degree) if encrypted else None
    chunk_size = ckks.slot_count if ckks is not None else 0
    parameter_count = int(len(flatten_model(global_model)))
    mode = "ckks" if encrypted else "plaintext"

    bus.publish(
        "experiment_started",
        run_id=run_id,
        mode=mode,
        partition_mode=partition_mode,
        round=0,
        status="running",
        parameter_count=parameter_count,
    )

    rounds_log: list[dict] = []
    total_encrypt_seconds = 0.0
    total_aggregation_seconds = 0.0
    total_decrypt_seconds = 0.0
    total_ciphertext_bytes = 0
    total_plaintext_bytes = 0
    max_ckks_error_overall = 0.0

    for round_number in range(1, rounds + 1):
        round_started = time.perf_counter()
        client_models: list[torch.nn.Module] = []
        client_flats: list[np.ndarray] = []
        sample_counts: list[int] = []
        round_plaintext_bytes = 0

        # Step 1: Local training at each organization (no raw data leaves the client).
        for client_id, name in enumerate(CLIENT_NAMES):
            slug = name.lower()
            x = np.load(partitions / f"{slug}_x.npy")
            y = np.load(partitions / f"{slug}_y.npy")
            sample_counts.append(len(y))
            bus.publish(
                "client_training_started",
                run_id=run_id,
                mode=mode,
                client=name,
                round=round_number,
                status="running",
            )
            client_model, timing = train_local(
                global_model, x, y, epochs=local_epochs, seed=seed + round_number * 10 + client_id
            )
            flat_update = flatten_model(client_model)
            update_bytes = int(flat_update.nbytes)
            round_plaintext_bytes += update_bytes
            client_models.append(client_model)
            client_flats.append(flat_update)

            bus.publish(
                "client_training_completed",
                run_id=run_id,
                mode=mode,
                client=name,
                round=round_number,
                duration_seconds=timing["local_training_seconds"],
                final_loss=timing["final_loss"],
            )
            bus.publish(
                "client_update_created",
                run_id=run_id,
                mode=mode,
                client=name,
                round=round_number,
                plaintext_bytes=update_bytes,
            )

        total_plaintext_bytes += round_plaintext_bytes
        total_samples = sum(sample_counts)
        weights = [count / total_samples for count in sample_counts]
        vector_size = len(client_flats[0])

        round_encrypt_seconds = 0.0
        round_aggregation_seconds = 0.0
        round_decrypt_seconds = 0.0
        round_ciphertext_bytes = 0
        max_error = 0.0
        rmse_error = 0.0

        if encrypted and ckks is not None:
            # Step 2: Each client pre-weights its update and encrypts once into
            # N/2-slot CKKS chunks (depth-0 aggregation at the server).
            client_chunk_blobs: list[list[bytes]] = []
            for name, flat_update, weight in zip(CLIENT_NAMES, client_flats, weights):
                weighted_values = flat_update * weight
                serialized_chunks: list[bytes] = []
                client_ct_bytes = 0
                client_enc_seconds = 0.0
                for start in range(0, vector_size, chunk_size):
                    chunk = weighted_values[start:start + chunk_size]
                    _, encryption_timing = ckks.encrypt(chunk)
                    serialized_chunks.append(encryption_timing["serialized"])
                    client_ct_bytes += int(encryption_timing["ciphertext_bytes"])
                    client_enc_seconds += float(encryption_timing["encrypt_seconds"])

                client_chunk_blobs.append(serialized_chunks)
                round_ciphertext_bytes += client_ct_bytes
                round_encrypt_seconds += client_enc_seconds

                bus.publish(
                    "client_update_encrypted",
                    run_id=run_id,
                    mode=mode,
                    client=name,
                    round=round_number,
                    ciphertext_bytes=client_ct_bytes,
                    encrypt_seconds=client_enc_seconds,
                    chunks=len(serialized_chunks),
                )
                bus.publish(
                    "encrypted_update_sent",
                    run_id=run_id,
                    mode=mode,
                    client=name,
                    round=round_number,
                    ciphertext_bytes=client_ct_bytes,
                )

            # Step 3: Server aggregates serialized ciphertexts using public-only context.
            bus.publish(
                "encrypted_update_received",
                run_id=run_id,
                mode=mode,
                round=round_number,
                ciphertext_bytes=round_ciphertext_bytes,
            )
            bus.publish("aggregation_started", run_id=run_id, mode=mode, round=round_number)

            num_chunks = len(client_chunk_blobs[0])
            aggregated_blobs: list[bytes] = []
            for chunk_idx in range(num_chunks):
                blobs_for_chunk = [client_blobs[chunk_idx] for client_blobs in client_chunk_blobs]
                agg_blob, agg_sec = ckks.server_aggregate_serialized(blobs_for_chunk)
                aggregated_blobs.append(agg_blob)
                round_aggregation_seconds += agg_sec

            # Step 4: Clients decrypt the aggregated global update with sk.
            decrypted_values: list[float] = []
            for chunk_idx, agg_blob in enumerate(aggregated_blobs):
                dec_chunk, dec_sec = ckks.decrypt_serialized(agg_blob)
                start = chunk_idx * chunk_size
                expected_len = min(chunk_size, vector_size - start)
                decrypted_values.extend(dec_chunk[:expected_len])
                round_decrypt_seconds += dec_sec

            approximated = np.asarray(decrypted_values[:vector_size], dtype=np.float32)
            plaintext_flat = np.zeros(vector_size, dtype=np.float32)
            for flat_update, weight in zip(client_flats, weights):
                plaintext_flat += flat_update * weight

            diff = plaintext_flat - approximated
            max_error = float(np.max(np.abs(diff)))
            rmse_error = float(np.sqrt(np.mean(diff ** 2)))
            max_ckks_error_overall = max(max_ckks_error_overall, max_error)
            load_flat_model(global_model, approximated)

            bus.publish(
                "aggregation_completed",
                run_id=run_id,
                mode=mode,
                round=round_number,
                aggregation_seconds=round_aggregation_seconds,
                ckks_max_error=max_error,
            )
            bus.publish(
                "global_model_decrypted",
                run_id=run_id,
                mode=mode,
                round=round_number,
                decrypt_seconds=round_decrypt_seconds,
            )
        else:
            for name, flat_update in zip(CLIENT_NAMES, client_flats):
                bus.publish(
                    "plaintext_update_sent",
                    run_id=run_id,
                    mode=mode,
                    client=name,
                    round=round_number,
                    plaintext_bytes=int(flat_update.nbytes),
                )
            bus.publish("aggregation_started", run_id=run_id, mode=mode, round=round_number)
            global_model, round_aggregation_seconds = fed_avg(
                global_model, client_models, sample_counts
            )
            bus.publish(
                "aggregation_completed",
                run_id=run_id,
                mode=mode,
                round=round_number,
                aggregation_seconds=round_aggregation_seconds,
                ckks_max_error=0.0,
            )

        global_metrics = evaluate_model(global_model, x_val, y_val)
        round_seconds = time.perf_counter() - round_started
        total_encrypt_seconds += round_encrypt_seconds
        total_aggregation_seconds += round_aggregation_seconds
        total_decrypt_seconds += round_decrypt_seconds
        total_ciphertext_bytes += round_ciphertext_bytes

        round_record = {
            "round": round_number,
            "participating_clients": CLIENT_NAMES,
            "samples_per_client": sample_counts,
            "encrypt_seconds": round_encrypt_seconds,
            "aggregation_seconds": round_aggregation_seconds,
            "decrypt_seconds": round_decrypt_seconds,
            "round_seconds": round_seconds,
            "plaintext_payload_bytes": round_plaintext_bytes,
            "encrypted_payload_bytes": round_ciphertext_bytes,
            "ckks_max_error": max_error,
            "ckks_rmse": rmse_error,
            "macro_f1": global_metrics["macro_f1"],
            "accuracy": global_metrics["accuracy"],
        }
        rounds_log.append(round_record)
        bus.publish("global_model_distributed", run_id=run_id, mode=mode, round=round_number)
        bus.publish(
            "round_completed",
            run_id=run_id,
            mode=mode,
            round=round_number,
            accuracy=global_metrics["accuracy"],
            macro_f1=global_metrics["macro_f1"],
            ckks_max_error=max_error,
            encrypt_seconds=round_encrypt_seconds,
            aggregation_seconds=round_aggregation_seconds,
            decrypt_seconds=round_decrypt_seconds,
            plaintext_payload_bytes=round_plaintext_bytes,
            encrypted_payload_bytes=round_ciphertext_bytes,
        )

    test_metrics = evaluate_model(global_model, x_test, y_test)
    total_training_seconds = time.perf_counter() - experiment_started
    expansion_ratio = (
        float(total_ciphertext_bytes / total_plaintext_bytes)
        if encrypted and total_plaintext_bytes > 0
        else 1.0
    )

    summary = {
        "parameter_count": parameter_count,
        "total_training_seconds": total_training_seconds,
        "total_encrypt_seconds": total_encrypt_seconds,
        "total_aggregation_seconds": total_aggregation_seconds,
        "total_decrypt_seconds": total_decrypt_seconds,
        "total_plaintext_bytes": total_plaintext_bytes,
        "total_ciphertext_bytes": total_ciphertext_bytes,
        "payload_expansion_ratio": expansion_ratio,
        "max_ckks_error": max_ckks_error_overall,
        "avg_round_seconds": total_training_seconds / max(rounds, 1),
    }

    bus.publish(
        "experiment_completed",
        run_id=run_id,
        mode=mode,
        partition_mode=partition_mode,
        status="completed",
        round=rounds,
        accuracy=test_metrics["accuracy"],
        macro_f1=test_metrics["macro_f1"],
        ckks_max_error=max_ckks_error_overall,
        total_training_seconds=total_training_seconds,
        total_ciphertext_bytes=total_ciphertext_bytes,
        total_plaintext_bytes=total_plaintext_bytes,
        payload_expansion_ratio=expansion_ratio,
    )

    ckks_params = (
        {
            "poly_modulus_degree": ckks.poly_modulus_degree,
            "slot_count": ckks.slot_count,
            "coeff_mod_bit_sizes": ckks.coeff_mod_bit_sizes,
            "scale": ckks.scale,
            "server_holds_secret_key": False,
        }
        if ckks is not None
        else None
    )

    results_dir = Path(__file__).parents[2] / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "run_id": run_id,
        "created_at": created_at,
        "mode": mode,
        "partition_mode": partition_mode,
        "rounds_count": rounds,
        "local_epochs": local_epochs,
        "seed": seed,
        "ckks_params": ckks_params,
        "summary": summary,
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
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--source", type=Path, default=None)
    parser.add_argument(
        "--dataset",
        choices=["auto", "cicids2017", "nsl-kdd", "n-baiot"],
        default="auto",
    )
    parser.add_argument("--poly-modulus-degree", type=int, default=16384)
    args = parser.parse_args()
    result = run_experiment(
        partition_mode=args.partition,
        rounds=args.rounds,
        local_epochs=args.local_epochs,
        seed=args.seed,
        encrypted=args.encrypted,
        source_csv=args.source,
        dataset=args.dataset,
        poly_modulus_degree=args.poly_modulus_degree,
    )
    print(json.dumps({
        "run_id": result["run_id"],
        "mode": result["mode"],
        "partition_mode": result["partition_mode"],
        "summary": result["summary"],
        "test_metrics": result["test_metrics"],
        "rounds": result["rounds"],
    }, indent=2))
