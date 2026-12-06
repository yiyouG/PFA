from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F


class GradientReverseFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambda_: float) -> torch.Tensor:
        ctx.lambda_ = float(lambda_)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        return -ctx.lambda_ * grad_output, None


def grad_reverse(x: torch.Tensor, lambda_: float = 1.0) -> torch.Tensor:
    return GradientReverseFunction.apply(x, lambda_)


class DomainDiscriminator(nn.Module):
    def __init__(self, feature_dim: int, hidden_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


@dataclass
class DANNConfig:
    use_dann: bool = False
    dann_stage1: bool = False
    dann_stage2: bool = True
    lambda_: float = 0.05
    loss_weight: float = 0.1
    warmup_epochs: int = 0
    hidden_dim: int = 256
    dropout: float = 0.2
    lambda_schedule: str = "none"
    domain_label_real: int = 1


def scheduled_lambda(base_lambda: float, schedule: str, step: int, total_steps: int) -> float:
    if schedule == "none":
        return float(base_lambda)
    if schedule != "ganin":
        raise ValueError(f"Unsupported DANN lambda schedule: {schedule}")
    if total_steps <= 0:
        return float(base_lambda)
    p = min(max(float(step) / float(total_steps), 0.0), 1.0)
    return float(base_lambda) * (2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0)


def compute_domain_loss(
    features: torch.Tensor,
    is_real: torch.Tensor,
    domain_head: Optional[nn.Module],
    lambda_: float,
    domain_label_real: int = 1,
    synth_weight: float = 1.0,
) -> Tuple[torch.Tensor, float]:
    if domain_head is None:
        zero = features.new_tensor(0.0)
        return zero, float("nan")

    domain_logits = domain_head(grad_reverse(features, lambda_))
    real_label = int(domain_label_real)
    synth_label = 1 - real_label
    domain_labels = torch.where(
        is_real > 0.5,
        torch.full_like(is_real, real_label, dtype=torch.long),
        torch.full_like(is_real, synth_label, dtype=torch.long),
    )
    raw = F.cross_entropy(domain_logits, domain_labels, reduction="none")
    weights = torch.ones_like(raw)
    weights[is_real <= 0.5] = float(synth_weight)
    loss = (raw * weights).mean()
    acc = (domain_logits.argmax(dim=1) == domain_labels).float().mean().item()
    return loss, acc

