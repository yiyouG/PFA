#!/usr/bin/env python
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

from torchvision import datasets

if __package__ is None or __package__ == "":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from adaptive_syn_dann_framework.dann import DANNConfig
from adaptive_syn_dann_framework.dataset import (
    IMAGE_EXTENSIONS,
    SUPPORTED_AUGMENTATION_MODES,
    build_loaders,
    build_wildfish_label_bridge,
    infer_few_labels,
    materialize_wildfish_imagefolder,
)
from adaptive_syn_dann_framework.models import build_model, get_supported_models
from adaptive_syn_dann_framework.syn_selector import SynSelector
from adaptive_syn_dann_framework.trainer import TrainConfig, Trainer
from adaptive_syn_dann_framework.utils.common import ensure_dir, get_device, normalize_path, save_json, seed_everything
from adaptive_syn_dann_framework.utils.metrics import compute_shot_groups


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
DEFAULT_AQU_TRAIN_DIR = os.path.join(PROJECT_ROOT, "AQUA20_Exported", "train")
DEFAULT_AQU_TEST_DIR = os.path.join(PROJECT_ROOT, "AQUA20_Exported", "test-clean")
DEFAULT_AQU_SYNTH_ROOT = os.path.join(PROJECT_ROOT, "seaUrchin-add")
DEFAULT_WILDFISH_ROOT = os.environ.get(
    "WILDFISH_ROOT", os.path.join(PROJECT_ROOT, "data", "WildFish")
)
DEFAULT_WILDFISH_SYNTH_ROOT = os.environ.get(
    "WILDFISH_SYNTH", os.path.join(PROJECT_ROOT, "data", "wildfish-mean-synth")
)


def parse_args():
    parser = argparse.ArgumentParser(description="Adaptive synthetic selection + DANN training framework")
    parser.add_argument("--dataset", default="wildfish", choices=["wildfish", "aqu-main", "imagefolder"])
    parser.add_argument("--train-dir-real", default=None, help="Optional ImageFolder train directory; skips WildFish materialization.")
    parser.add_argument("--test-dir", default=None, help="Optional ImageFolder validation/test directory; skips WildFish materialization.")
    parser.add_argument("--wildfish-root", default=DEFAULT_WILDFISH_ROOT)
    parser.add_argument("--wildfish-setting", default="open-set", choices=["open-set", "fine_grained"])
    parser.add_argument("--wildfish-cache-dir", default=os.path.join(PROJECT_ROOT, "adaptive_syn_dann_framework", ".wildfish_imagefolder"))
    parser.add_argument("--rebuild-wildfish-cache", action="store_true")
    parser.add_argument("--synth-root", default=DEFAULT_WILDFISH_SYNTH_ROOT)
    parser.add_argument("--syn-filter-outputs-dir", default=os.path.join(PROJECT_ROOT, "syn_filter", "outputs"))
    parser.add_argument(
        "--syn-filter-method",
        default="classifier",
        choices=["classifier", "resnet50", "dinov2_cls", "dinov2_match"],
        help=(
            "Synthetic selection method. 'classifier' dynamically filters with the current "
            "training model checkpoint. 'resnet50' is a deprecated alias kept for old commands."
        ),
    )
    parser.add_argument("--syn-list-path", default=None)
    parser.add_argument("--syn-list-pattern", default=None, help="Optional format string, e.g. /tmp/syn_{method}_epoch_{epoch}.txt")
    parser.add_argument("--syn-output-prefix", default="wildfish-images")
    parser.add_argument("--syn-refresh-epochs", type=int, default=10)
    parser.add_argument(
        "--syn-start-epoch",
        type=int,
        default=10,
        help="First global epoch to refresh synthetic samples; later refreshes every --syn-refresh-epochs.",
    )
    parser.add_argument(
        "--syn-initial-checkpoint",
        default=None,
        help="Bootstrap checkpoint for the first dynamic classifier syn refresh when best.pth is missing.",
    )
    parser.add_argument("--syn-target-total-per-class", type=int, default=None)
    parser.add_argument("--syn-selection-mode", default=None, choices=["list", "mean-fill"])
    parser.add_argument("--synth-label-scope", default=None, choices=["few", "all"])
    parser.add_argument(
        "--syn-filter-device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Device for dynamic classifier syn filtering. auto follows training device; "
        "add --syn-offload-for-filter to temporarily move the training model to CPU.",
    )
    parser.add_argument("--syn-filter-batch-size", type=int, default=256)
    parser.add_argument(
        "--no-syn-inference-amp",
        action="store_true",
        help="Disable AMP for synthetic filtering and refresh-time synthetic accuracy inference.",
    )
    parser.add_argument(
        "--syn-accuracy-scope",
        default="selected",
        choices=["none", "selected", "all"],
        help="Refresh-time synthetic accuracy scope. 'all' keeps the old all+selected statistics.",
    )
    parser.add_argument(
        "--syn-accuracy-batch-size",
        type=int,
        default=None,
        help="Batch size for refresh-time synthetic accuracy inference; defaults to --syn-filter-batch-size.",
    )
    parser.add_argument(
        "--syn-accuracy-num-workers",
        type=int,
        default=None,
        help="DataLoader workers for refresh-time synthetic accuracy inference; defaults to --num-workers.",
    )
    parser.add_argument(
        "--syn-offload-for-filter",
        action="store_true",
        help="Move the training model to CPU during dynamic classifier filtering for low-VRAM GPUs.",
    )

    parser.add_argument("--output-dir", default=os.path.join(PROJECT_ROOT, "adaptive_syn_dann_framework", "outputs", "run"))
    parser.add_argument("--model", default="resnet50", choices=list(get_supported_models()))
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--data-mode", default="full", choices=["full", "few-only"])
    parser.add_argument(
        "--few-shot-threshold",
        type=int,
        default=None,
        help="Count cutoff for few-shot classes (count <= threshold). Default: lower tertile.",
    )
    parser.add_argument(
        "--many-shot-threshold",
        type=int,
        default=None,
        help="Count cutoff for many-shot classes (count >= threshold). Default: upper tertile.",
    )
    parser.add_argument("--stage1-data", default="real", choices=["real", "hybrid"])
    parser.add_argument("--stage2-data", default="hybrid", choices=["real", "hybrid"])
    parser.add_argument("--stage1-epochs", type=int, default=0)
    parser.add_argument("--stage2-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--augmentation-mode", default="underwater", choices=SUPPORTED_AUGMENTATION_MODES)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--stage1-lr", type=float, default=0.04)
    parser.add_argument("--stage2-lr", type=float, default=0.04)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    lr_scheduler_choices = ["fixed", "none", "constant", "cosine", "multistep", "step"]
    parser.add_argument(
        "--stage1-lr-scheduler",
        default="fixed",
        choices=lr_scheduler_choices,
        help="Stage1 LR schedule. fixed/none/constant keep a constant LR (default: fixed).",
    )
    parser.add_argument(
        "--stage2-lr-scheduler",
        default="cosine",
        choices=lr_scheduler_choices,
        help="Stage2 LR schedule (default: cosine).",
    )
    parser.add_argument(
        "--lr-scheduler",
        default=None,
        choices=lr_scheduler_choices,
        help="Deprecated: apply the same schedule to both stages. Overrides --stage*-lr-scheduler.",
    )
    parser.add_argument("--lr-milestones", type=int, nargs="+", default=[15, 30, 40])
    parser.add_argument("--lr-gamma", type=float, default=0.1)
    parser.add_argument("--end-lr", type=float, default=0.0)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--synth-weight-start", type=float, default=1.0)
    parser.add_argument("--synth-weight-end", type=float, default=1.0)

    parser.add_argument("--use-dann", action="store_true")
    parser.add_argument("--dann-stage1", action="store_true")
    parser.add_argument("--no-dann-stage2", action="store_true")
    parser.add_argument("--dann-lambda", type=float, default=1.0)
    parser.add_argument("--dann-loss-weight", type=float, default=1.0)
    parser.add_argument("--dann-warmup-epochs", type=int, default=0)
    parser.add_argument("--dann-hidden-dim", type=int, default=256)
    parser.add_argument("--dann-dropout", type=float, default=0.2)
    parser.add_argument("--dann-lambda-schedule", default="none", choices=["none", "ganin"])
    parser.add_argument("--dann-domain-label-real", type=int, default=1, choices=[0, 1])

    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-eval-batches", type=int, default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--eval-checkpoint", default=None, help="best, last, auto, checkpoint, or explicit path")
    parser.add_argument("--synth-confidence-power", type=float, default=0.0)  # 和原来代码逻辑保持一致
    return parser.parse_args()


def apply_dataset_defaults(args):
    if args.dataset == "aqu-main":
        if args.train_dir_real is None:
            args.train_dir_real = DEFAULT_AQU_TRAIN_DIR
        if args.test_dir is None:
            args.test_dir = DEFAULT_AQU_TEST_DIR
        if args.synth_root == DEFAULT_WILDFISH_SYNTH_ROOT:
            args.synth_root = DEFAULT_AQU_SYNTH_ROOT
        if args.syn_output_prefix == "wildfish-images":
            args.syn_output_prefix = os.path.basename(os.path.normpath(args.synth_root))
        if args.syn_target_total_per_class is None:
            args.syn_target_total_per_class = 330
        if args.syn_selection_mode is None:
            args.syn_selection_mode = "mean-fill"
        if args.synth_label_scope is None:
            args.synth_label_scope = "all"
    else:
        if args.syn_target_total_per_class is None:
            args.syn_target_total_per_class = 34
        if args.syn_selection_mode is None:
            args.syn_selection_mode = "list"
        if args.synth_label_scope is None:
            args.synth_label_scope = "few"
    # Partial Namespaces (e.g. category-controlled path parsing) may omit LR fields.
    lr_scheduler = getattr(args, "lr_scheduler", None)
    if lr_scheduler is not None:
        args.stage1_lr_scheduler = lr_scheduler
        args.stage2_lr_scheduler = lr_scheduler
    return args


def resolve_synth_root(path: str) -> str:
    root = normalize_path(path)
    split_image = os.path.join(root, "split_image")
    return split_image if os.path.isdir(split_image) else root


def resolve_wildfish_paths(wildfish_root: str, setting: str) -> tuple[str, str]:
    root = normalize_path(wildfish_root)
    return (
        os.path.join(root, "annotations", setting, "train.txt"),
        os.path.join(root, "images"),
    )


def write_imagefolder_manifest(train_dir: str, output_dir: str) -> str:
    train_root = Path(normalize_path(train_dir))
    manifest_path = Path(output_dir) / "imagefolder_train_manifest.txt"
    rows = []
    for class_idx, class_name in enumerate(sorted(p.name for p in train_root.iterdir() if p.is_dir())):
        class_dir = train_root / class_name
        for image_path in sorted(p for p in class_dir.rglob("*") if p.is_file() and p.name.endswith(IMAGE_EXTENSIONS)):
            rel_path = image_path.relative_to(train_root).as_posix()
            rows.append((rel_path, class_idx, class_name))
    with open(manifest_path, "w", encoding="utf-8") as f:
        for rel_path, class_idx, class_name in rows:
            f.write(f"{rel_path} {class_idx} {class_name}\n")
    return str(manifest_path)


def counts_by_label_from_targets(targets) -> dict[int, int]:
    return {int(label): int(count) for label, count in Counter(int(x) for x in targets).items()}


def default_syn_initial_checkpoint() -> str:
    # Keep supplementary-material code path-agnostic. When an initial filter
    # checkpoint is needed, provide it explicitly with --syn-initial-checkpoint
    # or the SYN_INITIAL_CHECKPOINT environment variable.
    return os.environ.get("SYN_INITIAL_CHECKPOINT", "")


def resolve_syn_filter_device(train_device: torch.device, requested: str) -> str:
    if requested != "auto":
        return requested
    return str(train_device)


def main():
    args = apply_dataset_defaults(parse_args())
    seed_everything(args.seed)
    output_dir = ensure_dir(normalize_path(args.output_dir))
    device = get_device(args.device)

    use_explicit_imagefolder = bool(args.train_dir_real and args.test_dir)
    if use_explicit_imagefolder:
        train_dir = normalize_path(args.train_dir_real)
        val_dir = normalize_path(args.test_dir)
    else:
        train_dir, val_dir = materialize_wildfish_imagefolder(
            args.wildfish_root,
            args.wildfish_setting,
            args.wildfish_cache_dir,
            rebuild=args.rebuild_wildfish_cache,
        )
    few_labels, train_counts, few_threshold, many_threshold = infer_few_labels(
        train_dir,
        few_shot_threshold=args.few_shot_threshold,
        many_shot_threshold=args.many_shot_threshold,
    )
    train_imagefolder = datasets.ImageFolder(train_dir)
    class_to_idx = train_imagefolder.class_to_idx
    full_class_names = train_imagefolder.classes
    label_map = None
    if args.data_mode == "few-only":
        active_old_labels = sorted(few_labels)
        label_map = {old_label: new_label for new_label, old_label in enumerate(active_old_labels)}
        class_names = [full_class_names[old_label] for old_label in active_old_labels]
        active_train_counts = {name: train_counts[name] for name in class_names}
    else:
        class_names = list(full_class_names)
        active_train_counts = train_counts
    shot_groups = compute_shot_groups(active_train_counts, few_threshold, many_threshold)
 
    dynamic_classifier = (
        args.syn_filter_method in {"classifier", "resnet50"}
        and args.syn_refresh_epochs > 0
        and not args.syn_list_path
        and not args.syn_list_pattern
    )
    if dynamic_classifier and args.model not in {"resnet50", "convnext"}:
        raise ValueError(
            "Dynamic classifier syn refresh supports --model resnet50 or convnext; "
            f"got {args.model!r}."
        )

    wildfish_to_imgfolder = {}
    imgfolder_to_wildfish = {}
    few_filter_labels = set(few_labels) if args.data_mode == "few-only" else set()
    if use_explicit_imagefolder:
        filter_train_txt = write_imagefolder_manifest(train_dir, output_dir)
        real_image_root = train_dir
        filter_label_map = label_map
    else:
        filter_train_txt, real_image_root = resolve_wildfish_paths(args.wildfish_root, args.wildfish_setting)
        wildfish_to_imgfolder, imgfolder_to_wildfish = build_wildfish_label_bridge(class_to_idx, filter_train_txt)
        few_filter_labels = {
            imgfolder_to_wildfish[idx]
            for idx in few_labels
            if idx in imgfolder_to_wildfish
        } if args.data_mode == "few-only" else set()
        filter_label_map = label_map
    syn_filter_device = resolve_syn_filter_device(device, args.syn_filter_device)
    train_counts_by_label = counts_by_label_from_targets(train_imagefolder.targets)

    initial_checkpoint = args.syn_initial_checkpoint or (None if use_explicit_imagefolder else default_syn_initial_checkpoint())

    selector = SynSelector(
        method=args.syn_filter_method,
        outputs_dir=args.syn_filter_outputs_dir,
        synth_root=resolve_synth_root(args.synth_root),
        class_to_idx=class_to_idx,
        output_dir=output_dir,
        img_size=args.img_size,
        syn_list_path=args.syn_list_path,
        syn_list_pattern=args.syn_list_pattern,
        output_prefix=args.syn_output_prefix,
        allowed_labels=few_labels if args.data_mode == "few-only" else None,
        label_map=label_map,
        syn_refresh_epochs=args.syn_refresh_epochs,
        syn_start_epoch=args.syn_start_epoch,
        dynamic_classifier_refresh=dynamic_classifier,
        model_name=args.model,
        train_txt=filter_train_txt,
        real_image_root=real_image_root,
        initial_checkpoint=initial_checkpoint,
        filter_target_total_per_class=args.syn_target_total_per_class,
        filter_batch_size=args.syn_filter_batch_size,
        filter_num_workers=args.num_workers,
        filter_device=syn_filter_device,
        filter_use_amp=not args.no_syn_inference_amp,
        wildfish_to_imgfolder=wildfish_to_imgfolder,
        train_label_map=filter_label_map,
        filter_allowed_wildfish_labels=few_filter_labels if args.data_mode == "few-only" else None,
        num_full_classes=len(full_class_names),
        num_train_classes=len(class_names),
        augmentation_mode=args.augmentation_mode,
        selection_mode=args.syn_selection_mode,
        train_counts_by_label=train_counts_by_label,
        selection_seed=args.seed,
        accuracy_scope=args.syn_accuracy_scope,
        accuracy_batch_size=args.syn_accuracy_batch_size or args.syn_filter_batch_size,
        accuracy_num_workers=args.syn_accuracy_num_workers if args.syn_accuracy_num_workers is not None else args.num_workers,
        accuracy_use_amp=not args.no_syn_inference_amp,
    )

    train_loader, real_loader, val_loader, loader_class_names = build_loaders(
        train_dir=train_dir,
        val_dir=val_dir,
        synth_records=[],
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        img_size=args.img_size,
        data_mode=args.data_mode,
        few_labels=few_labels,
        augmentation_mode=args.augmentation_mode,
        label_map=label_map,
        active_classes=class_names,
        bad_image_log_path=os.path.join(output_dir, "bad_images.log"),
        synth_label_scope=args.synth_label_scope,
    )
    if list(loader_class_names) != list(class_names):
        raise RuntimeError("Class order mismatch between ImageFolder and training loaders.")

    model = build_model(args.model, num_classes=len(class_names), pretrained=not args.no_pretrained)
    cfg = TrainConfig(
        output_dir=output_dir,
        model_name=args.model,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        stage1_data=args.stage1_data,
        stage2_data=args.stage2_data,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        stage1_lr=args.stage1_lr,
        stage2_lr=args.stage2_lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        stage1_lr_scheduler=args.stage1_lr_scheduler,
        stage2_lr_scheduler=args.stage2_lr_scheduler,
        lr_milestones=tuple(args.lr_milestones),
        lr_gamma=args.lr_gamma,
        end_lr=args.end_lr,
        label_smoothing=args.label_smoothing,
        synth_weight_start=args.synth_weight_start,
        synth_weight_end=args.synth_weight_end,
        syn_refresh_epochs=args.syn_refresh_epochs,
        syn_start_epoch=args.syn_start_epoch,
        syn_offload_for_filter=args.syn_offload_for_filter,
        max_train_batches=args.max_train_batches,
        max_eval_batches=args.max_eval_batches,
        resume=args.resume,
        eval_checkpoint=args.eval_checkpoint,
        synth_confidence_power=args.synth_confidence_power,
    )
    dann_cfg = DANNConfig(
        use_dann=args.use_dann,
        dann_stage1=args.dann_stage1,
        dann_stage2=not args.no_dann_stage2,
        lambda_=args.dann_lambda,
        loss_weight=args.dann_loss_weight,
        warmup_epochs=args.dann_warmup_epochs,
        hidden_dim=args.dann_hidden_dim,
        dropout=args.dann_dropout,
        lambda_schedule=args.dann_lambda_schedule,
        domain_label_real=args.dann_domain_label_real,
    )
    save_json(
        os.path.join(output_dir, "run_config.json"),
        {
            "args": vars(args),
            "train_dir": train_dir,
            "val_dir": val_dir,
            "few_shot_threshold": few_threshold,
            "many_shot_threshold": many_threshold,
            "num_classes": len(class_names),
            "full_num_classes": len(full_class_names),
            "few_classes": len(few_labels),
            "active_classes": class_names,
            "filter_train_txt": filter_train_txt,
            "real_image_root": real_image_root,
            "train_counts_by_label": train_counts_by_label,
            "initial_checkpoint": initial_checkpoint,
        },
    )
    print(
        f"[Run] model={args.model} classes={len(class_names)} data_mode={args.data_mode} "
        f"few_threshold={few_threshold} many_threshold={many_threshold} device={device}"
    )
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        real_loader=real_loader,
        val_loader=val_loader,
        class_names=class_names,
        train_class_counts=active_train_counts,
        shot_groups=shot_groups,
        cfg=cfg,
        dann_cfg=dann_cfg,
        selector=selector,
        device=device,
    )
    trainer.fit()


if __name__ == "__main__":
    main()

