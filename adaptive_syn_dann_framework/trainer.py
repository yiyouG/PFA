from __future__ import annotations

import csv
import os
import shutil
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR, MultiStepLR, StepLR
from torch.utils.data import DataLoader

from .dann import DANNConfig, DomainDiscriminator, compute_domain_loss, scheduled_lambda
from .losses.classification import build_criterion, synthetic_weight
from .models.vision import set_all_trainable, set_stage1_trainable, trainable_parameters
from .syn_selector import SynSelector, hash_records, should_refresh_syn
from .utils.checkpoint import (
    checkpoint_paths,
    compute_resume_position,
    load_checkpoint,
    resolve_checkpoint_path,
    restore_optimizer_state,
    restore_scheduler_state,
    save_checkpoint,
)
from .utils.common import ensure_dir, save_json
from .utils.metrics import evaluate_classifier, summarize_per_class


@dataclass
class TrainConfig:
    output_dir: str
    model_name: str
    stage1_epochs: int = 0
    stage2_epochs: int = 10
    stage1_data: str = "real"
    stage2_data: str = "hybrid"
    batch_size: int = 64
    num_workers: int = 4
    stage1_lr: float = 0.02
    stage2_lr: float = 0.02
    momentum: float = 0.9
    weight_decay: float = 5e-4
    stage1_lr_scheduler: str = "fixed"
    stage2_lr_scheduler: str = "cosine"
    lr_milestones: Sequence[int] = (15, 30, 40)
    lr_gamma: float = 0.1
    end_lr: float = 0.0
    label_smoothing: float = 0.0
    synth_weight_start: float = 1.0
    synth_weight_end: float = 1.0
    syn_refresh_epochs: int = 10
    syn_start_epoch: int = 10
    syn_offload_for_filter: bool = False
    max_train_batches: Optional[int] = None
    max_eval_batches: Optional[int] = None
    resume: Optional[str] = None
    eval_checkpoint: Optional[str] = None
    synth_confidence_power: float = 0.0 # 和原来代码逻辑保持一致


def _build_optimizer(model, domain_head, cfg: TrainConfig, lr: float) -> SGD:
    return SGD(
        trainable_parameters(model, domain_head),
        lr=lr,
        momentum=cfg.momentum,
        weight_decay=cfg.weight_decay,
    )


def _normalize_lr_scheduler(name: str) -> str:
    key = str(name).strip().lower()
    if key in {"fixed", "none", "constant"}:
        return "fixed"
    return key


def _build_scheduler(optimizer, cfg: TrainConfig, epochs: int, scheduler_name: str):
    if epochs <= 0:
        return None
    name = _normalize_lr_scheduler(scheduler_name)
    if name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=epochs, eta_min=cfg.end_lr)
    if name == "multistep":
        return MultiStepLR(optimizer, milestones=sorted(set(cfg.lr_milestones)), gamma=cfg.lr_gamma)
    if name == "step":
        return StepLR(optimizer, step_size=max(1, epochs // 3), gamma=cfg.lr_gamma)
    if name == "fixed":
        return None
    raise ValueError(f"Unsupported lr scheduler: {scheduler_name}")


def _write_results_csv(path: str, rows: List[Dict]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = sorted({key for row in rows for key in row})
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _make_loader(dataset, cfg: TrainConfig, shuffle: bool = True) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        num_workers=cfg.num_workers,
        pin_memory=False,
    )


def train_one_epoch(
    model,
    dataloader,
    optimizer,
    device,
    criterion,
    epoch: int,
    total_epochs: int,
    cfg: TrainConfig,
    dann_cfg: DANNConfig,
    domain_head=None,
    use_dann: bool = False,
) -> Dict[str, float]:
    model.train()

    if domain_head is not None:
        domain_head.train()

    totals = {
        "train_loss": 0.0,
        "cls_loss": 0.0,
        "domain_loss": 0.0,
        "domain_acc": 0.0,
        "train_acc": 0.0,
        "real_loss": 0.0,
        "syn_loss": 0.0,
        "real_weight": 0.0,
    }

    real_count = 0
    syn_count = 0
    domain_batches = 0
    seen_batches = 0

    # 该权重不再用于分类损失。
    # 若 DANN 的域分类损失仍需要合成域权重调度，可以继续保留。
    sw = synthetic_weight(
        epoch,
        total_epochs,
        cfg.synth_weight_start,
        cfg.synth_weight_end,
    )

    total_steps = max(
        total_epochs * max(len(dataloader), 1),
        1,
    )

    for batch_idx, batch in enumerate(dataloader):
        if (
            cfg.max_train_batches is not None
            and batch_idx >= cfg.max_train_batches
        ):
            break

        if len(batch) == 3:
            images, labels, is_real = batch
        else:
            images, labels = batch
            is_real = torch.ones(
                labels.size(0),
                dtype=torch.float32,
            )

        images = images.to(device)
        labels = labels.to(device)
        is_real = is_real.to(device).float()

        real_mask = is_real > 0.5
        syn_mask = ~real_mask

        optimizer.zero_grad()

        logits = model(images)

        # criterion 必须设置 reduction="none"，
        # 从而为每个样本分别返回交叉熵损失。
        raw_loss = criterion(logits, labels)

        if raw_loss.ndim == 0:
            raise ValueError(
                "criterion must use reduction='none' "
                "for sample-wise reweighting."
            )

        # 模型分配给样本标注类别的预测概率：
        # p_i = softmax(f(x_i))[y_i]
        with torch.no_grad():
            probs = torch.softmax(logits, dim=1)

            label_confidence = probs.gather(
                dim=1,
                index=labels.unsqueeze(1),
            ).squeeze(1)

            # 数值稳定性处理。
            label_confidence = label_confidence.clamp(
                min=0.0,
                max=1.0,
            )

            # 真实样本的逐样本困难度权重：
            # w_i^r = (2 - p_i)^gamma
            #
            # gamma = 0: 所有真实样本权重为 1
            # gamma = 1: 权重范围为 [1, 2]
            # gamma > 1: 更强地强调困难真实样本
            real_confidence_weight = (
                2.0 - label_confidence
            ).pow(cfg.synth_confidence_power)

        # 默认所有样本权重均为 1。
        # 因此，合成样本始终使用普通权重 1。
        sample_weights = torch.ones_like(raw_loss)

        # 仅对真实样本应用逐样本困难度权重。
        sample_weights[real_mask] = (
            real_confidence_weight[real_mask]
        )

        # 当前实现严格对应：
        # 真实样本：逐样本加权；
        # 合成样本：固定权重 1。
        cls_loss = (
            raw_loss * sample_weights
        ).mean()

        loss = cls_loss

        domain_loss_value = images.new_tensor(0.0)
        domain_acc = float("nan")

        if (
            use_dann
            and domain_head is not None
            and epoch >= dann_cfg.warmup_epochs
        ):
            step = (
                epoch * max(len(dataloader), 1)
                + batch_idx
            )

            lam = scheduled_lambda(
                dann_cfg.lambda_,
                dann_cfg.lambda_schedule,
                step,
                total_steps,
            )

            features = model.get_features(images)

            domain_loss_value, domain_acc = compute_domain_loss(
                features,
                is_real,
                domain_head,
                lam,
                domain_label_real=dann_cfg.domain_label_real,
                synth_weight=sw,
            )

            loss = (
                loss
                + dann_cfg.loss_weight
                * domain_loss_value
            )

            totals["domain_loss"] += float(
                dann_cfg.loss_weight
                * domain_loss_value.item()
            )
            totals["domain_acc"] += float(domain_acc)
            domain_batches += 1

        loss.backward()
        optimizer.step()

        preds = logits.argmax(dim=1)

        totals["train_loss"] += float(loss.item())
        totals["cls_loss"] += float(cls_loss.item())
        totals["train_acc"] += float(
            preds.eq(labels).float().mean().item()
        )

        if real_mask.any():
            totals["real_loss"] += float(
                raw_loss[real_mask].sum().item()
            )
            totals["real_weight"] += float(
                real_confidence_weight[real_mask]
                .sum()
                .item()
            )
            real_count += int(real_mask.sum().item())

        if syn_mask.any():
            totals["syn_loss"] += float(
                raw_loss[syn_mask].sum().item()
            )
            syn_count += int(syn_mask.sum().item())

        seen_batches += 1

    denom = max(seen_batches, 1)

    out = {
        "train_loss": (
            totals["train_loss"] / denom
        ),
        "cls_loss": (
            totals["cls_loss"] / denom
        ),
        "domain_loss": (
            totals["domain_loss"]
            / max(domain_batches, 1)
            if domain_batches
            else float("nan")
        ),
        "domain_acc": (
            totals["domain_acc"]
            / max(domain_batches, 1)
            if domain_batches
            else float("nan")
        ),
        "train_acc": (
            totals["train_acc"] / denom
        ),
        "real_loss": (
            totals["real_loss"]
            / max(real_count, 1)
            if real_count
            else float("nan")
        ),
        "syn_loss": (
            totals["syn_loss"]
            / max(syn_count, 1)
            if syn_count
            else float("nan")
        ),
        "mean_real_weight": (
            totals["real_weight"]
            / max(real_count, 1)
            if real_count
            else float("nan")
        ),
        # 这里只表示 DANN 中使用的合成域调度权重，
        # 不再是分类损失中的合成样本权重。
        "domain_synth_weight": sw,
    }

    return out


class Trainer:
    def __init__(
        self,
        model,
        train_loader,
        real_loader,
        val_loader,
        class_names: Sequence[str],
        train_class_counts: Dict[str, int],
        shot_groups: Dict[str, str],
        cfg: TrainConfig,
        dann_cfg: DANNConfig,
        selector: Optional[SynSelector] = None,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.real_loader = real_loader
        self.val_loader = val_loader
        self.class_names = list(class_names)
        self.train_class_counts = train_class_counts
        self.shot_groups = shot_groups
        self.cfg = cfg
        self.dann_cfg = dann_cfg
        self.selector = selector
        self.device = device or torch.device("cpu")
        self.output_dir = ensure_dir(cfg.output_dir)
        self.paths = checkpoint_paths(self.output_dir, cfg.model_name)
        self.results: List[Dict] = []
        self.best_loss = float("inf")
        self.best_val_acc = float("-inf")
        self.best_macro_acc = float("-inf")
        self.domain_head = None
        if dann_cfg.use_dann:
            self.domain_head = DomainDiscriminator(
                int(getattr(model, "feature_dim")),
                hidden_dim=dann_cfg.hidden_dim,
                dropout=dann_cfg.dropout,
            ).to(self.device)
        print(f"[Trainer Initialized]")
        print(f"  Train (hybrid): {len(self.train_loader.dataset)} samples")
        print(f"  Real:           {len(self.real_loader.dataset)} samples")
        print(f"  Val:            {len(self.val_loader.dataset)} samples")
        print(f"  Classes:        {len(self.class_names)}")


    def _loader_for_stage(self, stage_data: str):
        if stage_data == "real":
            return self.real_loader
        if stage_data == "hybrid":
            return self.train_loader
        raise ValueError(f"Unsupported stage data mode: {stage_data}")

    def _offload_training_models_for_filter(self) -> None:
        self.model.to("cpu")
        if self.domain_head is not None:
            self.domain_head.to("cpu")
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _restore_training_models_after_filter(self) -> None:
        self.model.to(self.device)
        if self.domain_head is not None:
            self.domain_head.to(self.device)

    def _refresh_if_needed(self, global_epoch: int) -> None:
        if self.selector is None or self.cfg.syn_refresh_epochs <= 0:
            return
        if not should_refresh_syn(global_epoch, self.cfg.syn_start_epoch, self.cfg.syn_refresh_epochs):
            return
        checkpoint_path = self.paths["best"] if os.path.exists(self.paths["best"]) else None
        has_filter_checkpoint = (
            bool(checkpoint_path and os.path.exists(checkpoint_path))
            or bool(getattr(self.selector, "initial_checkpoint", None) and os.path.exists(self.selector.initial_checkpoint))
        )
        offload_for_filter = (
            bool(getattr(self.cfg, "syn_offload_for_filter", False))
            and self.device.type == "cuda"
            and getattr(self.selector, "filter_device", "cpu") != "cpu"
            and self.selector._should_regenerate_classifier(global_epoch)
            and has_filter_checkpoint
        )
        if offload_for_filter:
            print(f"[SynSelector] epoch={global_epoch} offloading training model from GPU for syn filtering")
            self._offload_training_models_for_filter()
        try:
            result = self.selector.refresh(
                global_epoch,
                model=self.model,
                device=self.device,
                batch_size=self.cfg.batch_size,
                num_workers=self.cfg.num_workers,
                max_eval_batches=self.cfg.max_eval_batches,
                checkpoint_path=checkpoint_path,
            )
        finally:
            if offload_for_filter:
                self._restore_training_models_after_filter()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
        self.train_loader.dataset.update_synth_records(result.records)
        self.train_loader = _make_loader(self.train_loader.dataset, self.cfg, shuffle=True)
        print(
            f"[SynSelector] epoch={global_epoch} method={result.method} "
            f"samples={len(result.records)} hash={result.list_hash[:12]} "
            f"source={result.source_txt}"
        )

    def _save_epoch(self, epoch: int, stage: int, optimizer, scheduler, is_best: bool) -> None:
        selector_state = {}
        if self.selector is not None:
            active_records = self.selector.previous_records
            selector_state = {
                "last_epoch": getattr(self.selector, "_previous_epoch", None),
                "list_hash": hash_records(active_records) if active_records else None,
                "active_epoch": epoch,
            }
        save_checkpoint(
            self.paths["last"],
            self.model,
            optimizer,
            epoch,
            stage,
            self.best_loss,
            {"rows": self.results},
            scheduler=scheduler,
            domain_head=self.domain_head,
            selector_state=selector_state,
            best_val_acc=self.best_val_acc,
            best_macro_acc=self.best_macro_acc,
            best_metric_name="macro_acc",
            best_metric_value=self.best_macro_acc,
        )
        if is_best:
            shutil.copy2(self.paths["last"], self.paths["best"])
        _write_results_csv(os.path.join(self.output_dir, f"results_{self.cfg.model_name}.csv"), self.results)

    def evaluate_only(self, checkpoint: str) -> Dict:
        ckpt_path = self.paths.get(checkpoint, checkpoint)
        if checkpoint in {"auto", "checkpoint", "last"}:
            ckpt_path = self.paths["last"]
        elif checkpoint == "best":
            ckpt_path = self.paths["best"]
        payload = load_checkpoint(ckpt_path, self.device)
        self.model.load_state_dict(payload["model_state_dict"])
        if self.domain_head is not None and "domain_head_state_dict" in payload:
            self.domain_head.load_state_dict(payload["domain_head_state_dict"])
        criterion = torch.nn.CrossEntropyLoss()
        val_loss, val_acc, per_class_acc, details = evaluate_classifier(
            self.model,
            self.val_loader,
            self.device,
            self.class_names,
            criterion=criterion,
            max_batches=self.cfg.max_eval_batches,
        )
        summary = summarize_per_class(per_class_acc, self.shot_groups)
        payload = {
            "checkpoint": ckpt_path,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "per_class_acc": per_class_acc,
            "summary": summary,
            "details": details,
        }
        save_json(os.path.join(self.output_dir, f"{self.cfg.model_name}_eval.json"), payload)
        return payload

    def _restore_selector_for_epoch(self, last_completed_epoch: int) -> None:
        if self.selector is None:
            return
        records = self.selector.restore_from_history(last_completed_epoch)
        if records is None:
            print(f"[Resume] no syn_history for epoch {last_completed_epoch}; synthetic list unchanged")
            return
        self.train_loader.dataset.update_synth_records(records)
        self.train_loader = _make_loader(self.train_loader.dataset, self.cfg, shuffle=True)
        active_epoch = getattr(self.selector, "_previous_epoch", last_completed_epoch)
        print(
            f"[Resume] restored synthetic list from epoch {active_epoch} "
            f"samples={len(records)} hash={hash_records(records)[:12]}"
        )

    def _load_resume_payload(self) -> Optional[Dict]:
        if not self.cfg.resume:
            return None
        resume_path = resolve_checkpoint_path(self.cfg.resume, self.paths)
        if not os.path.exists(resume_path):
            print(f"[Resume] checkpoint not found, training from scratch: {resume_path}")
            return None
        payload = load_checkpoint(resume_path, self.device)
        print(f"[Resume] loaded checkpoint: {resume_path}")
        return payload

    def _apply_model_payload(self, payload: Dict) -> None:
        self.model.load_state_dict(payload["model_state_dict"])
        if self.domain_head is not None and "domain_head_state_dict" in payload:
            self.domain_head.load_state_dict(payload["domain_head_state_dict"])

    def _restore_results_state(self, payload: Dict) -> None:
        saved_results = payload.get("results", {})
        if isinstance(saved_results, dict) and isinstance(saved_results.get("rows"), list):
            self.results = saved_results["rows"]
        self.best_loss = float(payload.get("best_loss", self.best_loss))
        if "best_val_acc" in payload:
            self.best_val_acc = float(payload["best_val_acc"])
        elif self.results:
            self.best_val_acc = max(float(row.get("val_acc", float("-inf"))) for row in self.results)
        if "best_macro_acc" in payload:
            self.best_macro_acc = float(payload["best_macro_acc"])
        elif self.results:
            self.best_macro_acc = max(float(row.get("macro_acc", float("-inf"))) for row in self.results)

    def _restore_optimizer_scheduler(
        self,
        optimizer,
        scheduler,
        payload: Dict,
        can_restore: bool,
        stage: int,
        local_epoch: int,
    ) -> None:
        if not can_restore:
            print(
                f"[Resume] stage {stage} local_epoch {local_epoch}: "
                "fresh optimizer/scheduler (stage boundary or missing state)"
            )
            return
        restored_opt = restore_optimizer_state(optimizer, payload)
        restored_sched = restore_scheduler_state(scheduler, payload)
        lr = optimizer.param_groups[0]["lr"]
        sched_last = getattr(scheduler, "last_epoch", None) if scheduler is not None else None
        print(
            f"[Resume] restored optimizer/scheduler for stage {stage} local_epoch {local_epoch} "
            f"lr={lr:.6g} scheduler_last_epoch={sched_last}"
        )
        if not restored_opt:
            return
        if scheduler is not None and not restored_sched:
            # Align scheduler step count when optimizer was restored but scheduler state is absent.
            for _ in range(local_epoch):
                scheduler.step()

    def fit(self) -> List[Dict]:
        self.model.to(self.device)
        if self.cfg.eval_checkpoint:
            self.evaluate_only(self.cfg.eval_checkpoint)
            return self.results

        total_epochs = self.cfg.stage1_epochs + self.cfg.stage2_epochs
        criterion_train = build_criterion(self.cfg.label_smoothing)
        criterion_eval = torch.nn.CrossEntropyLoss()

        resume_payload = self._load_resume_payload()
        resume_position = None
        if resume_payload is not None:
            self._apply_model_payload(resume_payload)
            self._restore_results_state(resume_payload)
            resume_position = compute_resume_position(
                resume_payload,
                self.cfg.stage1_epochs,
                self.cfg.stage2_epochs,
            )
            if resume_position is None:
                print("[Resume] checkpoint already completed all configured epochs; running final evaluation only")
                self.evaluate_only("best" if os.path.exists(self.paths["best"]) else "last")
                return self.results
            self._restore_selector_for_epoch(resume_position["last_completed_epoch"])
            print(
                f"[Resume] continue from global_epoch={resume_position['start_global_epoch']} "
                f"stage={resume_position['start_stage']} "
                f"local_epoch={resume_position['start_local_epoch']} "
                f"best_val_acc={self.best_val_acc:.4f} "
                f"best_macro_acc={self.best_macro_acc:.4f} "
                f"completed_rows={len(self.results)}"
            )

        stage_specs = [
            (
                1,
                self.cfg.stage1_epochs,
                self.cfg.stage1_data,
                self.cfg.stage1_lr,
                self.cfg.stage1_lr_scheduler,
                self.dann_cfg.dann_stage1,
            ),
            (
                2,
                self.cfg.stage2_epochs,
                self.cfg.stage2_data,
                self.cfg.stage2_lr,
                self.cfg.stage2_lr_scheduler,
                self.dann_cfg.dann_stage2,
            ),
        ]
        for stage, epochs, data_mode, lr, lr_scheduler, stage_dann in stage_specs:
            if epochs <= 0:
                continue
            if resume_position is not None and stage < resume_position["start_stage"]:
                print(f"[Resume] skipping completed stage {stage}")
                continue

            use_dann = bool(self.dann_cfg.use_dann and stage_dann and data_mode == "hybrid")
            if stage == 1:
                set_stage1_trainable(self.model, self.cfg.model_name, use_dann)
            else:
                set_all_trainable(self.model)

            local_start = 0
            if resume_position is not None and stage == resume_position["start_stage"]:
                local_start = resume_position["start_local_epoch"]

            optimizer = _build_optimizer(self.model, self.domain_head if use_dann else None, self.cfg, lr)
            scheduler = _build_scheduler(optimizer, self.cfg, epochs, lr_scheduler)
            can_restore_optim = bool(
                resume_payload is not None
                and resume_position is not None
                and stage == resume_position["start_stage"]
                and resume_position.get("can_restore_optim", False)
            )
            if can_restore_optim:
                self._restore_optimizer_scheduler(
                    optimizer,
                    scheduler,
                    resume_payload,
                    can_restore_optim,
                    stage,
                    local_start,
                )

            print(
                f"[Stage {stage}] data={data_mode} epochs={epochs} "
                f"local_start={local_start} lr={lr} "
                f"lr_scheduler={_normalize_lr_scheduler(lr_scheduler)} dann={use_dann}"
            )

            for local_epoch in range(local_start, epochs):
                global_epoch = (
                    local_epoch
                    if stage == 1
                    else self.cfg.stage1_epochs + local_epoch
                )
                self._refresh_if_needed(global_epoch)
                loader = self._loader_for_stage(data_mode)
                train_stats = train_one_epoch(
                    self.model,
                    loader,
                    optimizer,
                    self.device,
                    criterion_train,
                    global_epoch,
                    total_epochs,
                    self.cfg,
                    self.dann_cfg,
                    domain_head=self.domain_head if use_dann else None,
                    use_dann=use_dann,
                )
                val_loss, val_acc, per_class_acc, _details = evaluate_classifier(
                    self.model,
                    self.val_loader,
                    self.device,
                    self.class_names,
                    criterion=criterion_eval,
                    max_batches=self.cfg.max_eval_batches,
                )
                summary = summarize_per_class(per_class_acc, self.shot_groups)
                macro_acc = float(summary["macro_acc"])
                self.best_val_acc = max(self.best_val_acc, val_acc)
                is_best = macro_acc > self.best_macro_acc
                if is_best:
                    self.best_macro_acc = macro_acc
                    self.best_loss = val_loss
                row = {
                    "epoch": global_epoch,
                    "stage": stage,
                    "stage_epoch": local_epoch,
                    "lr": optimizer.param_groups[0]["lr"],
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "macro_acc": summary["macro_acc"],
                    "many_acc": summary["many_acc"],
                    "medium_acc": summary["medium_acc"],
                    "few_acc": summary["few_acc"],
                    "is_best": is_best,
                }
                row.update(train_stats)
                self.results.append(row)
                print(
                    f"Epoch {global_epoch} | S{stage} | loss={row['train_loss']:.4f} "
                    f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
                    f"macro={summary['macro_acc']:.4f} few={summary['few_acc']:.4f}"
                )
                if scheduler is not None:
                    scheduler.step()
                self._save_epoch(global_epoch, stage, optimizer, scheduler, is_best)

            # Only apply resume skip/restore on the first resumed stage.
            if resume_position is not None and stage == resume_position["start_stage"]:
                resume_position = None
                resume_payload = None

        self.evaluate_only("best" if os.path.exists(self.paths["best"]) else "last")
        return self.results

