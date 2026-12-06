"""Programmatic synthetic filtering API for training-time dynamic refresh."""
from __future__ import annotations

import importlib.util
import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import DefaultDict, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

_SYN_DIR = os.path.dirname(os.path.abspath(__file__))


def _import_local_module(name: str):
    module_path = os.path.join(_SYN_DIR, f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"syn_filter_{name}", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import syn_filter module: {name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_sf_models = _import_local_module("models")
_sf_utils = _import_local_module("utils")

load_classifier_model = _sf_models.load_classifier_model
infer_classifier_architecture = _sf_models.infer_classifier_architecture
SynPrediction = _sf_utils.SynPrediction
SynSample = _sf_utils.SynSample
build_eval_transform = _sf_utils.build_eval_transform
class_counts = _sf_utils.class_counts
collect_syn_samples = _sf_utils.collect_syn_samples
get_device = _sf_utils.get_device
read_train_txt = _sf_utils.read_train_txt
summarize_thresholds = _sf_utils.summarize_thresholds
write_syn_txt = _sf_utils.write_syn_txt

ScoreItem = Tuple[SynSample, float]
ClassifierResult = Tuple[List[ScoreItem], List[SynPrediction]]


@dataclass
class ClassifierFilterConfig:
    checkpoint_path: str
    train_txt: str
    real_image_root: str
    syn_image_root: str
    output_syn_txt: str
    model_name: Optional[str] = None
    output_threshold_info: Optional[str] = None
    syn_output_prefix: str = "wildfish-images"
    output_include_label: bool = False
    allowed_labels: Optional[Set[int]] = None
    label_map: Optional[Dict[int, int]] = None
    filter_rule: str = "threshold_total"
    target_total_per_class: int = 34
    confidence_threshold: float = 0.5
    confidence_max_per_class: Optional[int] = None
    fixed_number_per_class: int = 50
    device: str = "auto"
    batch_size: int = 64
    num_workers: int = 4
    image_size: int = 224
    save_syn_predictions: bool = False
    use_amp: bool = True


def _make_loader(samples, transform, batch_size: int, num_workers: int, device: torch.device) -> DataLoader:
    ImagePathDataset = _sf_utils.ImagePathDataset
    workers = max(0, int(num_workers))
    kwargs = {
        "batch_size": int(batch_size),
        "shuffle": False,
        "num_workers": workers,
        # pin_memory can trigger "CUDA error: invalid argument" in pin_memory threads
        # when another large model was recently on the same GPU.
        "pin_memory": False,
    }
    if workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(ImagePathDataset(samples, transform), **kwargs)


def _predictions_from_probs(
    syn_samples: Sequence[SynSample],
    labels: torch.Tensor,
    probs: torch.Tensor,
    id_to_class: Dict[int, str],
    label_map: Optional[Dict[int, int]] = None,
    keep_predictions: bool = True,
) -> Tuple[List[ScoreItem], List[SynPrediction]]:
    scored: List[ScoreItem] = []
    predictions: List[SynPrediction] = []
    labels_cpu = labels.detach().cpu()
    probs_cpu = probs.detach().cpu()
    max_probs = pred_labels = None
    if keep_predictions:
        max_probs, pred_labels = probs_cpu.max(dim=1)
    model_to_orig = None
    if label_map is not None and keep_predictions:
        model_to_orig = {int(model_idx): int(orig_label) for orig_label, model_idx in label_map.items()}

    for idx, sample in enumerate(syn_samples):
        true_label_orig = int(labels_cpu[idx].item())
        if label_map is not None:
            if true_label_orig not in label_map:
                continue
            model_label = int(label_map[true_label_orig])
            pred_label_orig = (
                model_to_orig.get(int(pred_labels[idx].item()), true_label_orig)
                if keep_predictions and pred_labels is not None and model_to_orig is not None
                else true_label_orig
            )
        else:
            model_label = true_label_orig
            pred_label_orig = int(pred_labels[idx].item()) if keep_predictions and pred_labels is not None else true_label_orig

        target_prob = float(probs_cpu[idx, model_label].item())
        if keep_predictions:
            max_prob = float(max_probs[idx].item()) if max_probs is not None else target_prob
            pred = SynPrediction(
                sample=sample,
                pred_label=pred_label_orig,
                pred_class=id_to_class.get(pred_label_orig, sample.class_name),
                max_prob=max_prob,
                target_prob=target_prob,
                correct=(pred_label_orig == true_label_orig),
            )
            predictions.append(pred)
        scored.append((sample, target_prob))
    return scored, predictions


def _checkpoint_state_dict(checkpoint_path: str) -> Dict:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict):
        state = checkpoint.get("model_state_dict") or checkpoint.get("state_dict") or checkpoint
        if isinstance(state, dict):
            return state
    raise ValueError(f"Could not read checkpoint state_dict: {checkpoint_path}")


def infer_model_name_from_checkpoint(checkpoint_path: str, model_name: Optional[str] = None) -> str:
    if model_name:
        return model_name.lower()
    state = _checkpoint_state_dict(checkpoint_path)
    return infer_classifier_architecture(state)


@torch.inference_mode()
def score_with_classifier(
    syn_samples: List[SynSample],
    id_to_class: Dict[int, str],
    device: torch.device,
    checkpoint_path: str,
    num_classes: int,
    batch_size: int,
    num_workers: int,
    image_size: int,
    label_map: Optional[Dict[int, int]] = None,
    use_amp: bool = True,
    keep_predictions: bool = True,
    model_name: Optional[str] = None,
) -> ClassifierResult:
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Classifier checkpoint not found: {checkpoint_path}")
    resolved_model_name = infer_model_name_from_checkpoint(checkpoint_path, model_name=model_name)
    model = load_classifier_model(
        checkpoint_path,
        num_classes,
        device,
        model_name=resolved_model_name,
    )
    try:
        loader = _make_loader(
            syn_samples,
            build_eval_transform(image_size),
            batch_size,
            num_workers,
            device,
        )

        scored: List[ScoreItem] = []
        predictions: List[SynPrediction] = []
        offset = 0
        amp_enabled = bool(use_amp and device.type == "cuda")
        for images, labels, _paths, _class_names in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                probs = F.softmax(model(images), dim=1)
            batch_samples = syn_samples[offset : offset + labels.numel()]
            batch_scored, batch_predictions = _predictions_from_probs(
                batch_samples,
                labels,
                probs,
                id_to_class,
                label_map=label_map,
                keep_predictions=keep_predictions,
            )
            scored.extend(batch_scored)
            if keep_predictions:
                predictions.extend(batch_predictions)
            offset += labels.numel()
        return scored, predictions
    finally:
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


def infer_num_classes_from_checkpoint(checkpoint_path: str) -> int:
    state = _checkpoint_state_dict(checkpoint_path)
    for key in ("fc.weight", "classifier.2.weight", "classifier.6.weight"):
        if key in state:
            return int(state[key].shape[0])
    classifier1 = state.get("classifier.1.weight")
    if classifier1 is not None and getattr(classifier1, "ndim", 0) == 4:
        return int(classifier1.shape[0])
    raise ValueError(f"Could not infer num_classes from checkpoint: {checkpoint_path}")


def select_samples(
    scored: List[ScoreItem],
    real_counts: Dict[int, int],
    id_to_class: Dict[int, str],
    *,
    allowed_labels: Optional[Set[int]] = None,
    filter_rule: str = "threshold_total",
    target_total_per_class: int = 34,
    confidence_threshold: float = 0.5,
    confidence_max_per_class: Optional[int] = None,
    fixed_number_per_class: int = 50,
) -> Tuple[List[ScoreItem], Dict[str, Optional[float]], Dict[str, int], Dict[str, int]]:
    by_label: DefaultDict[int, List[ScoreItem]] = defaultdict(list)
    for item in scored:
        by_label[int(item[0].label)].append(item)

    labels = sorted(id_to_class)
    if allowed_labels is not None:
        labels = [label for label in labels if label in allowed_labels]

    selected: List[ScoreItem] = []
    per_class_thresholds: Dict[str, Optional[float]] = {}
    per_class_selected: Dict[str, int] = {}
    per_class_available: Dict[str, int] = {}

    for label in labels:
        class_name = id_to_class[label]
        candidates = sorted(by_label.get(label, []), key=lambda pair: pair[1], reverse=True)
        per_class_available[class_name] = len(candidates)

        if filter_rule == "threshold_total":
            need = max(0, int(target_total_per_class) - int(real_counts.get(label, 0)))
            chosen = candidates[:need]
        elif filter_rule == "confidence_threshold":
            chosen = [item for item in candidates if item[1] > float(confidence_threshold)]
            if confidence_max_per_class is not None:
                chosen = chosen[: int(confidence_max_per_class)]
        elif filter_rule == "fixed_number":
            chosen = candidates[: int(fixed_number_per_class)]
        else:
            raise ValueError(f"Unsupported FILTER_RULE: {filter_rule}")

        selected.extend(chosen)
        per_class_selected[class_name] = len(chosen)
        per_class_thresholds[class_name] = min((score for _sample, score in chosen), default=None)

    return selected, per_class_thresholds, per_class_selected, per_class_available


def run_classifier_filter(cfg: ClassifierFilterConfig) -> Dict:
    device = get_device(cfg.device)
    os.makedirs(os.path.dirname(cfg.output_syn_txt), exist_ok=True)

    real_samples, id_to_class, class_to_id = read_train_txt(cfg.train_txt, cfg.real_image_root)
    syn_samples = collect_syn_samples(cfg.syn_image_root, class_to_id, cfg.syn_output_prefix)
    if cfg.allowed_labels is not None:
        syn_samples = [s for s in syn_samples if int(s.label) in cfg.allowed_labels]

    real_counts = class_counts(real_samples)
    num_classes = infer_num_classes_from_checkpoint(cfg.checkpoint_path)

    resolved_model_name = infer_model_name_from_checkpoint(cfg.checkpoint_path, model_name=cfg.model_name)
    scored, syn_predictions = score_with_classifier(
        syn_samples,
        id_to_class,
        device,
        checkpoint_path=cfg.checkpoint_path,
        num_classes=num_classes,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        image_size=cfg.image_size,
        label_map=cfg.label_map,
        use_amp=cfg.use_amp,
        keep_predictions=cfg.save_syn_predictions,
        model_name=resolved_model_name,
    )
    selected, thresholds, per_class_selected, per_class_available = select_samples(
        scored,
        real_counts,
        id_to_class,
        allowed_labels=cfg.allowed_labels,
        filter_rule=cfg.filter_rule,
        target_total_per_class=cfg.target_total_per_class,
        confidence_threshold=cfg.confidence_threshold,
        confidence_max_per_class=cfg.confidence_max_per_class,
        fixed_number_per_class=cfg.fixed_number_per_class,
    )
    selected = sorted(selected, key=lambda item: (item[0].label, -item[1], item[0].rel_output_path))
    write_syn_txt(cfg.output_syn_txt, selected, include_label=cfg.output_include_label)
    if cfg.output_threshold_info:
        summarize_thresholds(
            cfg.output_threshold_info,
            thresholds,
            per_class_selected,
            per_class_available,
            rule_name=cfg.filter_rule,
        )

    result = {
        "checkpoint_path": cfg.checkpoint_path,
        "model_name": resolved_model_name,
        "output_syn_txt": cfg.output_syn_txt,
        "num_selected": len(selected),
        "num_candidates": len(syn_samples),
        "num_classes": len(id_to_class),
        "model_num_classes": num_classes,
    }
    if syn_predictions:
        correct = sum(int(p.correct) for p in syn_predictions)
        result["filter_prediction_accuracy"] = correct / max(len(syn_predictions), 1)
    print(
        f"[SynFilter] model={resolved_model_name} checkpoint={cfg.checkpoint_path} "
        f"selected={len(selected)} candidates={len(syn_samples)} -> {cfg.output_syn_txt}"
    )
    return result

