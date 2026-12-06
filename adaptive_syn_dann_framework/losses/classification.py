from __future__ import annotations

import torch
from torch import nn


def build_criterion(label_smoothing: float = 0.0) -> nn.Module:
    return nn.CrossEntropyLoss(reduction="none", label_smoothing=float(label_smoothing))


def synthetic_weight(
    epoch: int,
    total_epochs: int,
    start: float = 1.0,
    end: float = 1.0,
) -> float:
    if total_epochs <= 1:
        return float(end)
    progress = min(max(float(epoch) / float(total_epochs - 1), 0.0), 1.0)
    return float(start) + (float(end) - float(start)) * progress


def weighted_classification_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    is_real: torch.Tensor,
    criterion: nn.Module,
    synth_weight: float,
) -> torch.Tensor:
    raw = criterion(logits, target)
    weights = torch.ones_like(raw)
    weights[is_real <= 0.5] = float(synth_weight)
    return (raw * weights).mean()

