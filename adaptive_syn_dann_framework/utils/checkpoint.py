from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

import torch


def checkpoint_paths(output_dir: str, model_name: str) -> Dict[str, str]:
    return {
        "last": os.path.join(output_dir, f"{model_name}_checkpoint.pth"),
        "best": os.path.join(output_dir, f"{model_name}_best.pth"),
    }


def resolve_checkpoint_path(resume: str, paths: Dict[str, str]) -> str:
    if resume in {"auto", "checkpoint", "last"}:
        return paths["last"]
    if resume == "best":
        return paths["best"]
    return resume


def global_epoch_to_stage(global_epoch: int, stage1_epochs: int) -> Tuple[int, int]:
    if global_epoch < stage1_epochs:
        return 1, global_epoch
    return 2, global_epoch - stage1_epochs


def compute_resume_position(
    payload: Dict,
    stage1_epochs: int,
    stage2_epochs: int,
) -> Optional[Dict]:
    last_completed = int(payload.get("epoch", -1))
    start_global = last_completed + 1
    total_epochs = stage1_epochs + stage2_epochs
    if start_global >= total_epochs:
        return None
    start_stage, start_local = global_epoch_to_stage(start_global, stage1_epochs)
    saved_stage, saved_local = global_epoch_to_stage(last_completed, stage1_epochs)
    can_restore_optim = (
        start_global == last_completed + 1
        and saved_stage == start_stage
        and start_local > 0
    )
    return {
        "last_completed_epoch": last_completed,
        "start_global_epoch": start_global,
        "start_stage": start_stage,
        "start_local_epoch": start_local,
        "saved_stage": saved_stage,
        "saved_local_epoch": saved_local,
        "can_restore_optim": can_restore_optim,
    }


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    stage: int,
    best_loss: float,
    results: Dict,
    scheduler=None,
    domain_head: Optional[torch.nn.Module] = None,
    selector_state: Optional[Dict] = None,
    best_val_acc: Optional[float] = None,
    best_macro_acc: Optional[float] = None,
    best_metric_name: Optional[str] = None,
    best_metric_value: Optional[float] = None,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "checkpoint_format": 2,
        "epoch": epoch,
        "stage": stage,
        "best_loss": best_loss,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "results": results,
        "selector_state": selector_state or {},
    }
    if best_val_acc is not None:
        payload["best_val_acc"] = best_val_acc
    if best_macro_acc is not None:
        payload["best_macro_acc"] = best_macro_acc
    if best_metric_name is not None:
        payload["best_metric_name"] = best_metric_name
    if best_metric_value is not None:
        payload["best_metric_value"] = best_metric_value
    if domain_head is not None:
        payload["domain_head_state_dict"] = domain_head.state_dict()
    torch.save(payload, path)


def load_checkpoint(path: str, device: torch.device) -> Dict:
    return torch.load(path, map_location=device, weights_only=False)


def restore_optimizer_state(
    optimizer: torch.optim.Optimizer,
    payload: Dict,
    label: str = "optimizer",
) -> bool:
    state = payload.get("optimizer_state_dict")
    if state is None:
        print(f"[Resume] no {label} state in checkpoint; using fresh optimizer")
        return False
    optimizer.load_state_dict(state)
    return True


def restore_scheduler_state(
    scheduler,
    payload: Dict,
    label: str = "scheduler",
) -> bool:
    if scheduler is None:
        return False
    state = payload.get("scheduler_state_dict")
    if state is None:
        print(f"[Resume] no {label} state in checkpoint; using fresh scheduler")
        return False
    scheduler.load_state_dict(state)
    return True

