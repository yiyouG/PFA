from __future__ import annotations

from collections import defaultdict
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch


def compute_shot_groups(train_class_counts: Dict[str, int], few_threshold: int, many_threshold: int) -> Dict[str, str]:
    groups = {}
    for name, count in train_class_counts.items():
        if count <= few_threshold:
            groups[name] = "few"
        elif count > many_threshold:
            groups[name] = "many"
        else:
            groups[name] = "medium"
    return groups


def summarize_per_class(per_class_acc: Dict[str, float], shot_groups: Dict[str, str]) -> Dict[str, float]:
    out = {"macro_acc": 0.0, "many_acc": float("nan"), "medium_acc": float("nan"), "few_acc": float("nan")}
    if per_class_acc:
        out["macro_acc"] = float(np.mean(list(per_class_acc.values())))
    for group in ("many", "medium", "few"):
        values = [acc for name, acc in per_class_acc.items() if shot_groups.get(name) == group]
        if values:
            out[f"{group}_acc"] = float(np.mean(values))
    return out


@torch.inference_mode()
def evaluate_classifier(
    model: torch.nn.Module,
    dataloader,
    device: torch.device,
    class_names: Sequence[str],
    criterion: Optional[torch.nn.Module] = None,
    max_batches: Optional[int] = None,
) -> Tuple[float, float, Dict[str, float], Dict]:
    model.eval()
    total_loss = 0.0
    total_seen = 0
    total_correct = 0
    class_total = defaultdict(int)
    class_correct = defaultdict(int)
    y_true = []
    y_pred = []
    for batch_idx, batch in enumerate(dataloader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        if len(batch) == 3:
            images, labels, _is_real = batch
        else:
            images, labels = batch
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        if criterion is not None:
            loss = criterion(logits, labels)
            if loss.ndim > 0:
                loss = loss.mean()
            total_loss += float(loss.item()) * int(labels.numel())
        preds = logits.argmax(dim=1)
        matches = preds.eq(labels)
        total_seen += int(labels.numel())
        total_correct += int(matches.sum().item())
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())
        for idx in range(labels.numel()):
            label = int(labels[idx].item())
            class_total[label] += 1
            class_correct[label] += int(matches[idx].item())
    per_class = {}
    for idx, name in enumerate(class_names):
        per_class[name] = class_correct[idx] / max(class_total[idx], 1)
    avg_loss = total_loss / max(total_seen, 1)
    avg_acc = total_correct / max(total_seen, 1)
    return avg_loss, avg_acc, per_class, {"y_true": y_true, "y_pred": y_pred}

