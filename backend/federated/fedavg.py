from __future__ import annotations

import copy
import time
from typing import Iterable

import torch


def flat_state_dict(model: torch.nn.Module) -> list[torch.Tensor]:
    return [value.detach().cpu().view(-1).clone() for value in model.state_dict().values()]


def fed_avg(global_model: torch.nn.Module, client_models: Iterable[torch.nn.Module], sample_counts: Iterable[int]):
    started = time.perf_counter()
    client_models = list(client_models)
    sample_counts = list(sample_counts)
    total = sum(sample_counts)
    weights = [count / total for count in sample_counts]

    aggregated = copy.deepcopy(global_model)
    if not client_models:
        return aggregated, time.perf_counter() - started

    for key in aggregated.state_dict():
        result = torch.zeros_like(aggregated.state_dict()[key])
        for client_model, weight in zip(client_models, weights):
            result += weight * client_model.state_dict()[key].detach().cpu()
        aggregated.state_dict()[key].copy_(result)
    return aggregated, time.perf_counter() - started
