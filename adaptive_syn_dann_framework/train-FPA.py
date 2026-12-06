#!/usr/bin/env python
"""FPA training entrypoint: category control + dynamic syn selection + domain-loss.
  wildfish real  -> data/WildFish
  wildfish synth -> data/wildfish-synth-ours  
  aqu-main real  -> data/AQUA20_Exported/{train,test-clean}
  aqu-main synth -> data/seaUrchin-add
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F

if __package__ is None or __package__ == "":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from adaptive_syn_dann_framework import train as base_train
from adaptive_syn_dann_framework import train_syn_replacement
from adaptive_syn_dann_framework import trainer as trainer_mod
from adaptive_syn_dann_framework.dataset import IMAGE_EXTENSIONS, materialize_wildfish_imagefolder
from adaptive_syn_dann_framework.syn_selector import SynSelector
from adaptive_syn_dann_framework.utils.common import ensure_dir, normalize_path, save_json


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
DATA_ROOT = os.path.join(PROJECT_ROOT, "data")

DEFAULT_AQU_TRAIN_DIR = os.environ.get("AQU_TRAIN", os.path.join(DATA_ROOT, "AQUA20_Exported", "train"))
DEFAULT_AQU_TEST_DIR = os.environ.get("AQU_TEST", os.path.join(DATA_ROOT, "AQUA20_Exported", "test-clean"))
DEFAULT_AQU_SYNTH_ROOT = os.environ.get("AQU_SYNTH", os.path.join(DATA_ROOT, "seaUrchin-add"))
DEFAULT_WILDFISH_ROOT = os.environ.get("WILDFISH_ROOT", os.path.join(DATA_ROOT, "WildFish"))
DEFAULT_WILDFISH_SYNTH_ROOT = os.environ.get(
    "WILDFISH_SYNTH",
    os.path.join(DATA_ROOT, "wildfish-synth-ours"),
)
DEFAULT_WILDFISH_CACHE = os.environ.get(
    "WILDFISH_CACHE",
    os.path.join(PROJECT_ROOT, "adaptive_syn_dann_framework", ".wildfish_imagefolder"),
)

DEFAULT_SYN_CONFIDENCE_THRESHOLD = 0.5
DEFAULT_SYN_TARGET_TOTAL_PER_CLASS_WILDFISH = 34
DEFAULT_SYN_TARGET_TOTAL_PER_CLASS_AQU = 330
CATEGORY_VIEW_DIRNAME = "category_controlled_dataset_fpa"
NAMMD_REFERENCE = "https://github.com/zhijianzhouml/NAMMD"
AQU_DEFAULT_CLASSES = [
    "coral",
    "crab",
    "diver",
    "eel",
    "fish",
    "fishInGroups",
    "flatworm",
    "jellyfish",
    "marine_dolphin",
    "octopus",
    "rayfish",
    "seaAnemone",
    "seaCucumber",
    "seaSlug",
    "seaUrchin",
    "shark",
    "shrimp",
    "squid",
    "starfish",
    "turtle",
]


# ---------------------------------------------------------------------------
# NAMMD domain loss (from category_controlled-3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NAMMDOptions:
    bandwidths: Optional[Tuple[float, ...]] = None
    kernel_num: int = 5
    kernel_mul: float = 2.0
    eps: float = 1e-6
    min_domain_samples: int = 2
    normalize_features: bool = True
    unbiased: bool = True
    clamp_negative: bool = True
    use_dann_lambda: bool = True
    use_synth_weight: bool = True


def _parse_float_list(text: Optional[str]) -> Optional[Tuple[float, ...]]:
    if not text:
        return None
    values = []
    for raw in text.replace(",", " ").split():
        value = float(raw)
        if value <= 0:
            raise ValueError("--nammd-bandwidths values must be positive.")
        values.append(value)
    return tuple(values) if values else None


def _pairwise_sq_dists(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x_norm = (x * x).sum(dim=1, keepdim=True)
    y_norm = (y * y).sum(dim=1, keepdim=True).transpose(0, 1)
    return (x_norm + y_norm - 2.0 * x.matmul(y.transpose(0, 1))).clamp_min(0.0)


def _resolve_bandwidths(features: torch.Tensor, options: NAMMDOptions) -> torch.Tensor:
    if options.bandwidths:
        return features.new_tensor(options.bandwidths).clamp_min(options.eps)

    with torch.no_grad():
        distances = _pairwise_sq_dists(features.detach(), features.detach())
        positive = distances[distances > 0]
        if positive.numel() == 0:
            base = 1.0
        else:
            base = float(positive.median().item())
        base = max(base / (options.kernel_mul ** (options.kernel_num // 2)), options.eps)
        bandwidths = [base * (options.kernel_mul ** index) for index in range(options.kernel_num)]
    return features.new_tensor(bandwidths).clamp_min(options.eps)


def _rbf_kernel_from_distances(distances: torch.Tensor, bandwidths: torch.Tensor) -> torch.Tensor:
    kernels = [torch.exp(-distances / bandwidth) for bandwidth in bandwidths]
    return torch.stack(kernels, dim=0).mean(dim=0)


def _same_domain_mean(kernel: torch.Tensor, unbiased: bool) -> torch.Tensor:
    n = kernel.size(0)
    if unbiased and n > 1:
        return (kernel.sum() - kernel.diagonal().sum()) / float(n * (n - 1))
    return kernel.mean()


def normalized_mmd_loss(real_features: torch.Tensor, synth_features: torch.Tensor, options: NAMMDOptions) -> torch.Tensor:
    if options.normalize_features:
        real_features = F.normalize(real_features, p=2, dim=1)
        synth_features = F.normalize(synth_features, p=2, dim=1)

    all_features = torch.cat([real_features, synth_features], dim=0)
    bandwidths = _resolve_bandwidths(all_features, options)

    k_xx = _rbf_kernel_from_distances(_pairwise_sq_dists(real_features, real_features), bandwidths)
    k_yy = _rbf_kernel_from_distances(_pairwise_sq_dists(synth_features, synth_features), bandwidths)
    k_xy = _rbf_kernel_from_distances(_pairwise_sq_dists(real_features, synth_features), bandwidths)

    xx = _same_domain_mean(k_xx, options.unbiased)
    yy = _same_domain_mean(k_yy, options.unbiased)
    xy = k_xy.mean()
    mmd = xx - 2.0 * xy + yy
    if options.clamp_negative:
        mmd = torch.relu(mmd)

    denominator = (4.0 - xx - yy).clamp_min(options.eps)
    return mmd / denominator


def install_nammd_domain_loss(options: NAMMDOptions) -> None:
    def compute_nammd_domain_loss(
        features: torch.Tensor,
        is_real: torch.Tensor,
        domain_head,
        lambda_: float,
        domain_label_real: int = 1,
        synth_weight: float = 1.0,
    ) -> tuple[torch.Tensor, float]:
        del domain_head, domain_label_real
        real_mask = is_real > 0.5
        synth_mask = ~real_mask
        real_features = features[real_mask]
        synth_features = features[synth_mask]
        if (
            real_features.size(0) < options.min_domain_samples
            or synth_features.size(0) < options.min_domain_samples
        ):
            return features.new_tensor(0.0), float("nan")

        loss = normalized_mmd_loss(real_features, synth_features, options)
        if options.use_dann_lambda:
            loss = loss * float(lambda_)
        if options.use_synth_weight:
            loss = loss * max(float(synth_weight), 0.0)
        return loss, float("nan")

    trainer_mod.compute_domain_loss = compute_nammd_domain_loss


# ---------------------------------------------------------------------------
# Category-control helpers (from category_controlled / -2)
# ---------------------------------------------------------------------------


def _split_class_values(values: Optional[Sequence[str]]) -> List[str]:
    classes: List[str] = []
    if not values:
        return classes
    for value in values:
        for item in str(value).replace(",", " ").split():
            item = item.strip()
            if item:
                classes.append(item)
    return classes


def _first_word(class_name: str) -> str:
    normalized = class_name.replace("-", "_").replace(" ", "_")
    return normalized.split("_", 1)[0].lower()


def _list_imagefolder_classes(root: str) -> List[str]:
    root_path = Path(normalize_path(root))
    if not root_path.is_dir():
        raise FileNotFoundError(f"ImageFolder root not found: {root}")
    classes = sorted(path.name for path in root_path.iterdir() if path.is_dir())
    if not classes:
        raise ValueError(f"No class directories found under: {root}")
    return classes


def _has_images(class_dir: Path) -> bool:
    return any(path.is_file() and path.suffix in IMAGE_EXTENSIONS for path in class_dir.rglob("*"))


def _safe_link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    try:
        os.symlink(src, dst, target_is_directory=src.is_dir())
    except OSError:
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)


def _link_class_dirs(
    source_root: str,
    target_root: Path,
    class_names: Sequence[str],
    *,
    required: bool,
) -> Dict[str, Dict]:
    source_root_path = Path(normalize_path(source_root))
    summary: Dict[str, Dict] = {}
    for class_name in class_names:
        source_class_dir = source_root_path / class_name
        target_class_dir = target_root / class_name
        if not source_class_dir.is_dir():
            if required:
                raise FileNotFoundError(f"Required class directory not found: {source_class_dir}")
            summary[class_name] = {"linked": False, "reason": "missing"}
            continue
        if required and not _has_images(source_class_dir):
            raise ValueError(f"Required class directory has no images: {source_class_dir}")
        _safe_link_or_copy(source_class_dir, target_class_dir)
        summary[class_name] = {"linked": True, "source": str(source_class_dir)}
    return summary


def _class_hash(parts: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for item in parts:
        digest.update(str(item).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()[:12]


def _read_marker(path: Path) -> Optional[Dict]:
    if not path.is_file():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _write_marker(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def select_category_classes(
    requested_classes: Sequence[str],
    available_classes: Sequence[str],
    mode: str,
) -> List[str]:
    available = list(available_classes)
    if mode == "exact":
        missing = [class_name for class_name in requested_classes if class_name not in available]
        if missing:
            raise ValueError(
                "Requested classes not found in train ImageFolder: "
                + ", ".join(missing)
                + f". Available examples: {', '.join(available[:10])}"
            )
        return sorted(dict.fromkeys(requested_classes))

    requested_prefixes = {_first_word(class_name) for class_name in requested_classes}
    selected = [class_name for class_name in available if _first_word(class_name) in requested_prefixes]
    if not selected:
        raise ValueError(
            "No fine-grained classes matched prefixes: "
            + ", ".join(sorted(requested_prefixes))
            + f". Available examples: {', '.join(available[:10])}"
        )
    return sorted(selected)


def resolve_syn_classes(
    requested_classes: Sequence[str],
    selected_classes: Sequence[str],
    mode: str,
) -> List[str]:
    """Syn is limited to explicitly named classes (exact match against selected)."""
    selected_set = set(selected_classes)
    resolved = [class_name for class_name in requested_classes if class_name in selected_set]
    resolved = sorted(dict.fromkeys(resolved))
    if not resolved:
        raise ValueError(
            "No --category-classes names matched the selected dataset classes. "
            f"requested={list(requested_classes)} selected_count={len(selected_classes)}"
        )
    missing = [class_name for class_name in requested_classes if class_name not in selected_set]
    if missing and mode == "exact":
        raise ValueError(
            "Requested syn classes not found in train ImageFolder: "
            + ", ".join(missing)
            + f". Available examples: {', '.join(sorted(selected_set)[:10])}"
        )
    return resolved


def materialize_category_view_fpa(
    train_dir: str,
    test_dir: str,
    synth_root: str,
    output_dir: str,
    category_args: argparse.Namespace,
    syn_classes: Sequence[str],
    syn_confidence_threshold: float,
    syn_target_total_per_class: int,
) -> tuple[str, str, str, List[str], List[str], Dict]:
    available_classes = _list_imagefolder_classes(train_dir)
    selected_classes = select_category_classes(
        category_args.category_classes,
        available_classes,
        category_args.category_control_mode,
    )
    syn_classes = sorted(dict.fromkeys(syn_classes))
    unknown_syn = [class_name for class_name in syn_classes if class_name not in selected_classes]
    if unknown_syn:
        raise ValueError("Syn classes must be a subset of selected dataset classes: " + ", ".join(unknown_syn))

    cache_root = (
        Path(normalize_path(category_args.category_cache_dir))
        if category_args.category_cache_dir
        else Path(ensure_dir(os.path.join(normalize_path(output_dir), CATEGORY_VIEW_DIRNAME)))
    )
    view_id = _class_hash(
        [
            "fpa",
            category_args.category_control_mode,
            normalize_path(train_dir),
            normalize_path(test_dir),
            normalize_path(synth_root),
            f"conf={syn_confidence_threshold}",
            f"target={syn_target_total_per_class}",
            *selected_classes,
            *syn_classes,
        ]
    )
    view_root = cache_root / f"{category_args.category_control_mode}_{view_id}"
    marker_path = view_root / "category_control_summary.json"
    expected_marker = {
        "version": "fpa",
        "mode": category_args.category_control_mode,
        "requested_classes": list(category_args.category_classes),
        "selected_classes": selected_classes,
        "syn_classes": syn_classes,
        "real_only_classes": sorted(set(selected_classes) - set(syn_classes)),
        "syn_confidence_threshold": float(syn_confidence_threshold),
        "syn_target_total_per_class": int(syn_target_total_per_class),
        "source_train_dir": normalize_path(train_dir),
        "source_test_dir": normalize_path(test_dir),
        "source_synth_root": normalize_path(synth_root),
        "train_dir": str(view_root / "train"),
        "test_dir": str(view_root / "test"),
        "synth_root": str(view_root / "synth"),
    }
    existing_marker = _read_marker(marker_path)
    if (
        existing_marker
        and not category_args.rebuild_category_cache
        and all(Path(existing_marker.get(key, "")).is_dir() for key in ("train_dir", "test_dir", "synth_root"))
        and {key: existing_marker.get(key) for key in expected_marker} == expected_marker
    ):
        print(f"[FPA] Reusing category-controlled dataset: {view_root}")
        return (
            existing_marker["train_dir"],
            existing_marker["test_dir"],
            existing_marker["synth_root"],
            selected_classes,
            syn_classes,
            existing_marker,
        )

    if view_root.exists():
        shutil.rmtree(view_root)
    train_view = view_root / "train"
    test_view = view_root / "test"
    synth_view = view_root / "synth"
    train_view.mkdir(parents=True, exist_ok=True)
    test_view.mkdir(parents=True, exist_ok=True)
    synth_view.mkdir(parents=True, exist_ok=True)

    summary = dict(expected_marker)
    summary["train_links"] = _link_class_dirs(train_dir, train_view, selected_classes, required=True)
    summary["test_links"] = _link_class_dirs(test_dir, test_view, selected_classes, required=True)
    summary["synth_links"] = _link_class_dirs(synth_root, synth_view, syn_classes, required=False)
    _write_marker(marker_path, summary)
    save_json(os.path.join(normalize_path(output_dir), "category_control_summary.json"), summary)
    print(
        f"[FPA] Built {category_args.category_control_mode} dataset "
        f"selected={len(selected_classes)} syn={len(syn_classes)} "
        f"real_only={len(summary['real_only_classes'])} root={view_root}"
    )
    return str(train_view), str(test_view), str(synth_view), selected_classes, syn_classes, summary


def _syn_label_indices(class_to_idx: Dict[str, int], syn_classes: Sequence[str]) -> Set[int]:
    missing = [class_name for class_name in syn_classes if class_name not in class_to_idx]
    if missing:
        raise ValueError(
            "Syn classes missing from training class_to_idx: "
            + ", ".join(missing)
            + f". available={sorted(class_to_idx)}"
        )
    return {int(class_to_idx[class_name]) for class_name in syn_classes}


class CategorySynSelector(SynSelector):
    def __init__(self, *args, syn_confidence_threshold: float = DEFAULT_SYN_CONFIDENCE_THRESHOLD, **kwargs):
        self.syn_confidence_threshold = float(syn_confidence_threshold)
        super().__init__(*args, **kwargs)

    def regenerate_classifier_txt(self, epoch: int, checkpoint_path: Optional[str] = None) -> str:
        syn_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "syn_filter")
        syn_root = os.path.abspath(syn_root)
        if syn_root not in sys.path:
            sys.path.insert(0, syn_root)
        from filter_api import ClassifierFilterConfig, run_classifier_filter

        if not self.train_txt or not self.real_image_root:
            raise ValueError(
                "Dynamic classifier syn refresh requires train_txt and real_image_root. "
                "Pass --wildfish-root or explicit paths."
            )
        resolved_checkpoint = self._resolve_checkpoint_for_filter(checkpoint_path)
        filter_label_map = self._build_filter_label_map(resolved_checkpoint)
        output_txt = self._generated_txt_path(epoch)
        cfg = ClassifierFilterConfig(
            checkpoint_path=resolved_checkpoint,
            train_txt=self.train_txt,
            real_image_root=self.real_image_root,
            syn_image_root=self.synth_root,
            output_syn_txt=output_txt,
            model_name=self.model_name,
            syn_output_prefix=self.output_prefix,
            allowed_labels=self.filter_allowed_wildfish_labels or (self.allowed_labels or None),
            label_map=filter_label_map,
            target_total_per_class=self.filter_target_total_per_class,
            confidence_threshold=self.syn_confidence_threshold,
            batch_size=self.filter_batch_size,
            num_workers=self.filter_num_workers,
            image_size=self.img_size,
            device=self.filter_device,
            use_amp=self.filter_use_amp,
        )
        run_classifier_filter(cfg)
        return output_txt



class CategorySynReplacementSelector(CategorySynSelector, train_syn_replacement.SynReplacementSelector):
    def __init__(
        self,
        *args,
        replacement_options: train_syn_replacement.ReplacementOptions,
        syn_class_names: Optional[Sequence[str]] = None,
        syn_confidence_threshold: float = DEFAULT_SYN_CONFIDENCE_THRESHOLD,
        **kwargs,
    ):
        self.syn_confidence_threshold = float(syn_confidence_threshold)
        self._category_syn_class_names = list(syn_class_names or [])
        class_to_idx = kwargs.get("class_to_idx")
        if class_to_idx is not None and self._category_syn_class_names:
            kwargs["allowed_labels"] = _syn_label_indices(class_to_idx, self._category_syn_class_names)
        train_syn_replacement.SynReplacementSelector.__init__(
            self,
            *args,
            replacement_options=replacement_options,
            **kwargs,
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _option_present(argv: Sequence[str], option: str) -> bool:
    return any(item == option or item.startswith(option + "=") for item in argv)


def _set_option(argv: List[str], option: str, value: str) -> List[str]:
    if _option_present(argv, option):
        return argv
    return [*argv, option, value]


def parse_fpa_args(argv: Optional[Sequence[str]] = None) -> tuple[argparse.Namespace, List[str]]:
    parser = argparse.ArgumentParser(
        description=(
            "FPA entry: category-controlled training + dynamic syn selection + "
            "--domain-loss {nammd,dann}. Unknown args are forwarded to train.py."
        )
    )
    # Domain loss (from -3)
    parser.add_argument(
        "--domain-loss",
        default="nammd",
        choices=["nammd", "dann"],
        help="Domain loss. 'nammd' replaces adversarial CE; 'dann' keeps the original discriminator loss.",
    )
    parser.add_argument(
        "--nammd-auto-enable-dann",
        dest="nammd_auto_enable_dann",
        action="store_true",
        default=True,
        help="Automatically add --use-dann when --domain-loss nammd is selected.",
    )
    parser.add_argument(
        "--no-nammd-auto-enable-dann",
        dest="nammd_auto_enable_dann",
        action="store_false",
    )
    parser.add_argument("--nammd-bandwidths", default=None)
    parser.add_argument("--nammd-kernel-num", type=int, default=5)
    parser.add_argument("--nammd-kernel-mul", type=float, default=2.0)
    parser.add_argument("--nammd-eps", type=float, default=1e-6)
    parser.add_argument("--nammd-min-domain-samples", type=int, default=2)
    parser.add_argument(
        "--no-nammd-normalize-features",
        dest="nammd_normalize_features",
        action="store_false",
        default=True,
    )
    parser.add_argument("--nammd-biased", dest="nammd_unbiased", action="store_false", default=True)
    parser.add_argument("--no-nammd-clamp-negative", dest="nammd_clamp_negative", action="store_false", default=True)
    parser.add_argument("--no-nammd-dann-lambda", dest="nammd_use_dann_lambda", action="store_false", default=True)
    parser.add_argument("--no-nammd-synth-weight", dest="nammd_use_synth_weight", action="store_false", default=True)

    # Category control (from -2); optional -> full dataset when omitted
    parser.add_argument(
        "--category-control-mode",
        default="exact",
        choices=["exact", "prefix-fine"],
        help="exact: train/test uses named classes only; prefix-fine: expand real data by first-word prefix.",
    )
    parser.add_argument(
        "--category-classes",
        "--target-classes",
        nargs="+",
        default=None,
        help=(
            "Classes that may use synthetic data. If omitted, train on the full dataset and allow "
            "syn for every class that has candidates under --synth-root. "
            "For aqu-main you can pass 'all' to use the 20 AQU classes."
        ),
    )
    parser.add_argument("--category-cache-dir", default=None)
    parser.add_argument("--rebuild-category-cache", action="store_true")
    parser.add_argument(
        "--category-auto-replace",
        dest="category_auto_replace",
        action="store_true",
        default=True,
        help="If --replace-syn-classes is not provided and --new-synth-root is set, fill from syn classes.",
    )
    parser.add_argument("--no-category-auto-replace", dest="category_auto_replace", action="store_false")
    parser.add_argument(
        "--category-syn-confidence-threshold",
        type=float,
        default=DEFAULT_SYN_CONFIDENCE_THRESHOLD,
        help="Dynamic classifier syn filter confidence threshold (default 0.5).",
    )
    parser.add_argument(
        "--category-syn-target-total-per-class",
        type=int,
        default=None,
        help="Target selected synthetic count per class after threshold filtering.",
    )

    args, remaining = parser.parse_known_args(argv)

    if args.nammd_kernel_num <= 0:
        raise ValueError("--nammd-kernel-num must be positive.")
    if args.nammd_kernel_mul <= 0:
        raise ValueError("--nammd-kernel-mul must be positive.")
    if args.nammd_eps <= 0:
        raise ValueError("--nammd-eps must be positive.")
    if args.nammd_min_domain_samples < 1:
        raise ValueError("--nammd-min-domain-samples must be at least 1.")
    if not (0.0 <= float(args.category_syn_confidence_threshold) <= 1.0):
        raise ValueError("--category-syn-confidence-threshold must be within [0, 1].")

    args.nammd_bandwidths = _parse_float_list(args.nammd_bandwidths)
    raw_classes = _split_class_values(args.category_classes)
    if len(raw_classes) == 1 and raw_classes[0].lower() == "all":
        args.category_classes = list(AQU_DEFAULT_CLASSES)
        args._category_all = True
    else:
        args.category_classes = raw_classes
        args._category_all = False
    return args, list(remaining)


def _options_from_args(args: argparse.Namespace) -> NAMMDOptions:
    return NAMMDOptions(
        bandwidths=args.nammd_bandwidths,
        kernel_num=int(args.nammd_kernel_num),
        kernel_mul=float(args.nammd_kernel_mul),
        eps=float(args.nammd_eps),
        min_domain_samples=int(args.nammd_min_domain_samples),
        normalize_features=bool(args.nammd_normalize_features),
        unbiased=bool(args.nammd_unbiased),
        clamp_negative=bool(args.nammd_clamp_negative),
        use_dann_lambda=bool(args.nammd_use_dann_lambda),
        use_synth_weight=bool(args.nammd_use_synth_weight),
    )


def _parse_train_path_args(train_argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--dataset", default="wildfish", choices=["wildfish", "aqu-main", "imagefolder"])
    parser.add_argument("--train-dir-real", default=None)
    parser.add_argument("--test-dir", default=None)
    parser.add_argument("--wildfish-root", default=DEFAULT_WILDFISH_ROOT)
    parser.add_argument("--wildfish-setting", default="open-set", choices=["open-set", "fine_grained"])
    parser.add_argument("--wildfish-cache-dir", default=DEFAULT_WILDFISH_CACHE)
    parser.add_argument("--rebuild-wildfish-cache", action="store_true")
    parser.add_argument("--synth-root", default=None)
    parser.add_argument(
        "--output-dir",
        default=os.path.join(PROJECT_ROOT, "adaptive_syn_dann_framework", "outputs", "fpa"),
    )
    parser.add_argument("--syn-target-total-per-class", type=int, default=None)
    parser.add_argument("--syn-output-prefix", default=None)
    parsed, _ = parser.parse_known_args(train_argv)

    if parsed.synth_root is None:
        parsed.synth_root = DEFAULT_AQU_SYNTH_ROOT if parsed.dataset == "aqu-main" else DEFAULT_WILDFISH_SYNTH_ROOT

    if parsed.dataset == "aqu-main":
        if parsed.train_dir_real is None:
            parsed.train_dir_real = DEFAULT_AQU_TRAIN_DIR
        if parsed.test_dir is None:
            parsed.test_dir = DEFAULT_AQU_TEST_DIR
        if parsed.syn_target_total_per_class is None:
            parsed.syn_target_total_per_class = DEFAULT_SYN_TARGET_TOTAL_PER_CLASS_AQU
        if parsed.syn_output_prefix is None:
            parsed.syn_output_prefix = os.path.basename(os.path.normpath(parsed.synth_root))
        parsed.syn_selection_mode = "mean-fill"
        parsed.synth_label_scope = "all"
    else:
        if parsed.syn_target_total_per_class is None:
            parsed.syn_target_total_per_class = DEFAULT_SYN_TARGET_TOTAL_PER_CLASS_WILDFISH
        if parsed.syn_output_prefix is None:
            parsed.syn_output_prefix = "wildfish-images"
        parsed.syn_selection_mode = "list"
        parsed.synth_label_scope = "few" if parsed.dataset == "wildfish" else "all"

    return parsed


def resolve_source_roots(path_args: argparse.Namespace) -> tuple[str, str, str]:
    if path_args.train_dir_real and path_args.test_dir:
        train_dir = normalize_path(path_args.train_dir_real)
        test_dir = normalize_path(path_args.test_dir)
    elif path_args.dataset == "wildfish":
        train_dir, test_dir = materialize_wildfish_imagefolder(
            path_args.wildfish_root,
            path_args.wildfish_setting,
            path_args.wildfish_cache_dir,
            rebuild=path_args.rebuild_wildfish_cache,
        )
    elif path_args.dataset == "aqu-main":
        train_dir = normalize_path(path_args.train_dir_real or DEFAULT_AQU_TRAIN_DIR)
        test_dir = normalize_path(path_args.test_dir or DEFAULT_AQU_TEST_DIR)
    else:
        raise ValueError("--dataset imagefolder requires --train-dir-real and --test-dir.")

    synth_root = base_train.resolve_synth_root(path_args.synth_root)
    return train_dir, test_dir, synth_root


def build_forward_argv(
    train_argv: Sequence[str],
    *,
    train_dir: str,
    test_dir: str,
    synth_root: str,
    syn_classes: Sequence[str],
    path_args: argparse.Namespace,
    auto_replace: bool,
    syn_target_total_per_class: int,
) -> List[str]:
    forwarded = list(train_argv)
    # Force explicit ImageFolder roots so train.py does not fall back to stale defaults.
    forwarded.extend(
        [
            "--dataset",
            "imagefolder",
            "--train-dir-real",
            train_dir,
            "--test-dir",
            test_dir,
            "--synth-root",
            synth_root,
        ]
    )
    forwarded = _set_option(forwarded, "--syn-output-prefix", path_args.syn_output_prefix)
    forwarded = _set_option(forwarded, "--synth-label-scope", path_args.synth_label_scope)
    forwarded = _set_option(forwarded, "--syn-selection-mode", path_args.syn_selection_mode)
    forwarded = _set_option(forwarded, "--syn-target-total-per-class", str(int(syn_target_total_per_class)))
    if auto_replace and _option_present(forwarded, "--new-synth-root") and not _option_present(
        forwarded, "--replace-syn-classes"
    ):
        forwarded.append("--replace-syn-classes")
        forwarded.extend(syn_classes)
    return forwarded


def _write_fpa_config(
    output_dir: str,
    fpa_args: argparse.Namespace,
    path_args: argparse.Namespace,
    forwarded_train_argv: Sequence[str],
    selected_classes: Sequence[str],
    syn_classes: Sequence[str],
    summary: Optional[Dict],
) -> None:
    ensure_dir(output_dir)
    save_json(
        os.path.join(output_dir, "fpa_run_config.json"),
        {
            "entrypoint": "train-FPA.py",
            "domain_loss": fpa_args.domain_loss,
            "nammd_reference": NAMMD_REFERENCE,
            "nammd": {
                "bandwidths": list(fpa_args.nammd_bandwidths) if fpa_args.nammd_bandwidths else None,
                "kernel_num": int(fpa_args.nammd_kernel_num),
                "kernel_mul": float(fpa_args.nammd_kernel_mul),
                "eps": float(fpa_args.nammd_eps),
                "min_domain_samples": int(fpa_args.nammd_min_domain_samples),
                "normalize_features": bool(fpa_args.nammd_normalize_features),
                "unbiased": bool(fpa_args.nammd_unbiased),
                "clamp_negative": bool(fpa_args.nammd_clamp_negative),
                "use_dann_lambda": bool(fpa_args.nammd_use_dann_lambda),
                "use_synth_weight": bool(fpa_args.nammd_use_synth_weight),
                "auto_enable_dann": bool(fpa_args.nammd_auto_enable_dann),
            },
            "dataset": path_args.dataset,
            "defaults": {
                "wildfish_root": DEFAULT_WILDFISH_ROOT,
                "wildfish_synth": DEFAULT_WILDFISH_SYNTH_ROOT,
                "aqu_train": DEFAULT_AQU_TRAIN_DIR,
                "aqu_test": DEFAULT_AQU_TEST_DIR,
                "aqu_synth": DEFAULT_AQU_SYNTH_ROOT,
            },
            "selected_classes": list(selected_classes),
            "syn_classes": list(syn_classes),
            "category_summary": summary,
            "forwarded_train_argv": list(forwarded_train_argv),
        },
    )


def main() -> None:
    fpa_args, train_argv = parse_fpa_args(sys.argv[1:])
    path_args = _parse_train_path_args(train_argv)
    output_dir = ensure_dir(normalize_path(path_args.output_dir))

    syn_target_total_per_class = (
        int(fpa_args.category_syn_target_total_per_class)
        if fpa_args.category_syn_target_total_per_class is not None
        else int(path_args.syn_target_total_per_class)
    )

    # Domain loss install (before training imports use trainer.compute_domain_loss)
    if fpa_args.domain_loss == "nammd":
        options = _options_from_args(fpa_args)
        install_nammd_domain_loss(options)
        print(
            "[FPA] domain_loss=nammd "
            f"kernel_num={options.kernel_num} kernel_mul={options.kernel_mul} "
            f"normalize_features={options.normalize_features} reference={NAMMD_REFERENCE}"
        )
        if fpa_args.nammd_auto_enable_dann and not _option_present(train_argv, "--use-dann"):
            train_argv = [*train_argv, "--use-dann"]
    else:
        print("[FPA] domain_loss=dann (adversarial CE)")

    train_dir, test_dir, synth_root = resolve_source_roots(path_args)
    print(f"[FPA] dataset={path_args.dataset}")
    print(f"[FPA] train_dir={train_dir}")
    print(f"[FPA] test_dir={test_dir}")
    print(f"[FPA] synth_root={synth_root}")

    use_category = bool(fpa_args.category_classes)
    if path_args.dataset == "aqu-main" and not use_category:
        # Match historical aqu-main FPA runs: exact 20-class control with syn on all.
        fpa_args.category_classes = list(AQU_DEFAULT_CLASSES)
        fpa_args.category_control_mode = "exact"
        use_category = True
        print("[FPA] aqu-main: auto-enabling --category-classes all (20 AQU classes)")

    if use_category:
        selected_probe = select_category_classes(
            fpa_args.category_classes,
            _list_imagefolder_classes(train_dir),
            fpa_args.category_control_mode,
        )
        syn_classes = resolve_syn_classes(
            fpa_args.category_classes,
            selected_probe,
            fpa_args.category_control_mode,
        )
        controlled_train, controlled_test, controlled_synth, selected_classes, syn_classes, summary = (
            materialize_category_view_fpa(
                train_dir=train_dir,
                test_dir=test_dir,
                synth_root=synth_root,
                output_dir=output_dir,
                category_args=fpa_args,
                syn_classes=syn_classes,
                syn_confidence_threshold=fpa_args.category_syn_confidence_threshold,
                syn_target_total_per_class=syn_target_total_per_class,
            )
        )
        print("[FPA] selected_classes=" + " ".join(selected_classes))
        print("[FPA] syn_classes=" + " ".join(syn_classes))
        print("[FPA] real_only_classes=" + " ".join(summary["real_only_classes"]))
    else:
        controlled_train, controlled_test, controlled_synth = train_dir, test_dir, synth_root
        selected_classes = _list_imagefolder_classes(train_dir)
        # Allow syn for every selected class that exists under synth_root.
        synth_available = set(_list_imagefolder_classes(synth_root)) if Path(synth_root).is_dir() else set()
        syn_classes = [name for name in selected_classes if name in synth_available]
        summary = {
            "version": "fpa",
            "mode": "full",
            "selected_classes": selected_classes,
            "syn_classes": syn_classes,
            "real_only_classes": sorted(set(selected_classes) - set(syn_classes)),
            "source_train_dir": normalize_path(train_dir),
            "source_test_dir": normalize_path(test_dir),
            "source_synth_root": normalize_path(synth_root),
        }
        save_json(os.path.join(output_dir, "category_control_summary.json"), summary)
        print(f"[FPA] full-dataset mode classes={len(selected_classes)} syn={len(syn_classes)}")

    print(
        "[FPA] syn_filter confidence_threshold="
        f"{fpa_args.category_syn_confidence_threshold} target_total_per_class={syn_target_total_per_class}"
    )

    forwarded_train_argv = build_forward_argv(
        train_argv,
        train_dir=controlled_train,
        test_dir=controlled_test,
        synth_root=controlled_synth,
        syn_classes=syn_classes,
        path_args=path_args,
        auto_replace=fpa_args.category_auto_replace,
        syn_target_total_per_class=syn_target_total_per_class,
    )
    replacement_options, forwarded_train_argv = train_syn_replacement.parse_replacement_args(forwarded_train_argv)

    _write_fpa_config(
        output_dir=output_dir,
        fpa_args=fpa_args,
        path_args=path_args,
        forwarded_train_argv=forwarded_train_argv,
        selected_classes=selected_classes,
        syn_classes=syn_classes,
        summary=summary,
    )

    syn_confidence_threshold = float(fpa_args.category_syn_confidence_threshold)
    syn_class_names = list(syn_classes)

    def selector_factory(*args, **kwargs):
        class_to_idx = kwargs.get("class_to_idx")
        if class_to_idx is not None and syn_class_names:
            kwargs["allowed_labels"] = _syn_label_indices(class_to_idx, syn_class_names)
        if replacement_options.enabled:
            return CategorySynReplacementSelector(
                *args,
                replacement_options=replacement_options,
                syn_class_names=syn_class_names,
                syn_confidence_threshold=syn_confidence_threshold,
                **kwargs,
            )
        return CategorySynSelector(
            *args,
            syn_confidence_threshold=syn_confidence_threshold,
            **kwargs,
        )

    base_train.SynSelector = selector_factory
    sys.argv = [sys.argv[0], *forwarded_train_argv]
    base_train.main()


if __name__ == "__main__":
    main()
