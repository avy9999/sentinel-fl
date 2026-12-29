from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

CLIENT_NAMES = ["Hospital", "Bank", "Manufacturing"]

NSL_KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]


def generate_synthetic(n_samples: int = 6000, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    benign = rng.normal(0.0, 0.9, size=(n_samples * 7 // 10, 30))
    dos = rng.normal(2.0, 1.2, size=(n_samples * 1 // 10, 30))
    probe = rng.normal(-1.5, 1.1, size=(n_samples * 1 // 10, 30))
    bot = rng.normal(0.8, 1.6, size=(n_samples * 1 // 10, 30))
    x = np.vstack([benign, dos, probe, bot])
    y = np.concatenate([
        np.zeros(len(benign)),
        np.ones(len(dos)),
        np.full(len(probe), 2),
        np.full(len(bot), 3),
    ])
    order = rng.permutation(len(y))
    return x[order], y[order].astype(np.int64)


def encode_labels(raw_labels: pd.Series) -> tuple[np.ndarray, dict[str, int]]:
    normalized = raw_labels.astype(str).str.strip()
    normalized = normalized.str.replace(r"\s+", "_", regex=True)
    unique = sorted(normalized.unique())
    mapping = {name: index for index, name in enumerate(unique)}
    return normalized.map(mapping).to_numpy(dtype=np.int64), mapping


def load_cicids(path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    files = sorted(path.glob("*.csv")) if path.is_dir() else [path]
    if not files:
        raise ValueError(f"No CICIDS2017 CSV files found in {path}")
    frame = pd.concat(
        [pd.read_csv(csv_file, low_memory=False) for csv_file in files],
        ignore_index=True,
    )
    frame.columns = [str(column).strip() for column in frame.columns]
    label_column = next(
        (column for column in frame.columns if column.lower() in {"label", "attack", "class"}),
        None,
    )
    if label_column is None:
        raise ValueError("CICIDS2017 requires a Label, Attack or Class column")
    y, mapping = encode_labels(frame[label_column])
    features = frame.drop(columns=[label_column])
    features = features.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    features = features.fillna(features.median())
    features = features.dropna(axis=1, how="all")
    return features.to_numpy(dtype=np.float32), y, mapping


def load_nslkdd(path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    files = sorted(path.glob("*"))
    files = [file for file in files if file.is_file() and file.suffix.lower() in {".csv", ".txt", ".data"}]
    if not files:
        raise ValueError(f"No NSL-KDD train/test files found in {path}")

    frames = []
    for file in files:
        frame = pd.read_csv(file, header=None, low_memory=False)
        if frame.shape[1] == 43:
            frame.columns = NSL_KDD_COLUMNS
        elif frame.shape[1] == 42:
            frame.columns = NSL_KDD_COLUMNS[:41] + ["label"]
        else:
            raise ValueError(f"Unexpected NSL-KDD column count: {frame.shape[1]} in {file.name}")
        frames.append(frame)

    frame = pd.concat(frames, ignore_index=True)
    y, mapping = encode_labels(frame["label"])
    features = frame.drop(columns=["label", "difficulty"], errors="ignore")
    features = pd.get_dummies(features, columns=["protocol_type", "service", "flag"], dtype=np.float32)
    features = features.replace([np.inf, -np.inf], np.nan).fillna(features.median())
    return features.to_numpy(dtype=np.float32), y, mapping


def n_baiot_label(file_name: str) -> str:
    name = file_name.lower()
    if "benign" in name:
        return "benign"
    if "mirai" in name:
        return "mirai"
    if "gafgyt" in name or "bashlite" in name:
        return "gafgyt"
    return "malicious"


def load_n_baiot(path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    files = sorted(path.rglob("*.csv"))
    if not files:
        raise ValueError(f"No N-BaIoT CSV files found in {path}")

    feature_frames = []
    labels = []
    for file in files:
        frame = pd.read_csv(file, header=None, low_memory=False)
        if frame.shape[1] != 115:
            raise ValueError(
                f"N-BaIoT {file.name} has {frame.shape[1]} columns; expected 115."
            )
        feature_frames.append(frame.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan))
        labels.extend([n_baiot_label(file.name)] * len(frame))

    features = pd.concat(feature_frames, ignore_index=True)
    features = features.fillna(features.median())
    y, mapping = encode_labels(pd.Series(labels))
    return features.to_numpy(dtype=np.float32), y, mapping


def load_dataset(
    source: Path,
    dataset: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    if dataset == "auto":
        name = source.name.lower()
        if "nsl" in name or "kdd" in name:
            dataset = "nsl-kdd"
        elif "baiot" in name or "iot" in name:
            dataset = "n-baiot"
        else:
            dataset = "cicids2017"

    if dataset == "cicids2017":
        return load_cicids(source)
    if dataset == "nsl-kdd":
        return load_nslkdd(source)
    if dataset == "n-baiot":
        return load_n_baiot(source)
    raise ValueError(f"Unsupported dataset: {dataset}")


def allocate_noniid(
    y: np.ndarray,
    client_count: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    allocations: list[np.ndarray] = [[] for _ in range(client_count)]
    for label in np.unique(y):
        label_indices = np.flatnonzero(y == label)
        rng.shuffle(label_indices)
        proportions = rng.dirichlet(np.full(client_count, 0.3))
        boundaries = np.round(np.cumsum(proportions) * len(label_indices)).astype(np.int64)
        start = 0
        for client_id, end in enumerate(boundaries):
            allocations[client_id].extend(label_indices[start:end].tolist())
            start = end
    return [rng.permutation(np.asarray(indices, dtype=np.int64)) for indices in allocations]


def prepare(
    output_dir: Path,
    source: Path | None = None,
    partition_mode: str = "iid",
    seed: int = 42,
    dataset: str = "auto",
) -> dict:
    rng = np.random.default_rng(seed)
    if source:
        x, y, label_mapping = load_dataset(source, dataset)
    else:
        x, y = generate_synthetic(seed=seed)
        label_mapping = {"benign": 0, "dos": 1, "probe": 2, "bot": 3}

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=seed, stratify=y
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_train, y_train, test_size=0.1, random_state=seed, stratify=y_train
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train).astype(np.float32)
    x_val = scaler.transform(x_val).astype(np.float32)
    x_test = scaler.transform(x_test).astype(np.float32)

    processed = output_dir / "processed"
    partitions = output_dir / "partitions"
    processed.mkdir(parents=True, exist_ok=True)
    partitions.mkdir(parents=True, exist_ok=True)

    np.save(processed / "x_train.npy", x_train)
    np.save(processed / "y_train.npy", y_train)
    np.save(processed / "x_val.npy", x_val)
    np.save(processed / "y_val.npy", y_val)
    np.save(processed / "x_test.npy", x_test)
    np.save(processed / "y_test.npy", y_test)

    if partition_mode == "noniid":
        client_indices = allocate_noniid(y_train, 3, rng)
    else:
        shuffled = rng.permutation(len(y_train))
        client_indices = np.array_split(shuffled, 3)

    distributions = {}
    for name, indices in zip(CLIENT_NAMES, client_indices):
        np.save(partitions / f"{name.lower()}_x.npy", x_train[indices])
        np.save(partitions / f"{name.lower()}_y.npy", y_train[indices])
        unique, counts = np.unique(y_train[indices], return_counts=True)
        distributions[name] = {
            "samples": int(len(indices)),
            "class_counts": {str(cls): int(count) for cls, count in zip(unique, counts)},
        }

    metadata = {
        "seed": seed,
        "dataset": dataset,
        "partition_mode": partition_mode,
        "num_features": int(x_train.shape[1]),
        "num_classes": int(len(np.unique(y))),
        "label_mapping": label_mapping,
        "source": str(source) if source else "synthetic-fallback",
        "client_distributions": distributions,
    }
    (processed / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    parser.add_argument("--dataset", choices=["auto", "cicids2017", "nsl-kdd", "n-baiot"], default="auto")
    parser.add_argument("--partition", choices=["iid", "noniid"], default="iid")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[1] / "data")
    args = parser.parse_args()
    print(json.dumps(
        prepare(args.output, args.source, args.partition, args.seed, args.dataset),
        indent=2,
    ))
