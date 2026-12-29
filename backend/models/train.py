from __future__ import annotations

import copy
import time
from typing import Dict

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .ids_model import IDSModel


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_local(
    model: IDSModel,
    x: np.ndarray,
    y: np.ndarray,
    epochs: int = 2,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
) -> tuple[IDSModel, Dict[str, float]]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    local_model = copy.deepcopy(model).to(device)
    local_model.train()

    dataset = TensorDataset(
        torch.as_tensor(x, dtype=torch.float32),
        torch.as_tensor(y, dtype=torch.long),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(local_model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    started = time.perf_counter()
    final_loss = 0.0

    for _ in range(epochs):
        for features, labels in loader:
            features = features.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            loss = criterion(local_model(features), labels)
            loss.backward()
            optimizer.step()
            final_loss = float(loss.item())

    duration = time.perf_counter() - started
    return local_model, {"local_training_seconds": duration, "final_loss": final_loss}


def evaluate_model(model: IDSModel, x: np.ndarray, y: np.ndarray) -> Dict[str, float | list]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = copy.deepcopy(model).to(device).eval()
    features = torch.as_tensor(x, dtype=torch.float32, device=device)
    with torch.no_grad():
        logits = model(features)
        predictions = logits.argmax(dim=1).cpu().numpy()

    accuracy = accuracy_score(y, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, predictions, average="macro", zero_division=0
    )
    per_precision, per_recall, per_f1, support = precision_recall_fscore_support(
        y, predictions, average=None, zero_division=0
    )
    return {
        "accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "per_precision": per_precision.tolist(),
        "per_recall": per_recall.tolist(),
        "per_f1": per_f1.tolist(),
        "support": support.tolist(),
    }

