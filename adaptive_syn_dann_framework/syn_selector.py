from __future__ import annotations

import glob
import hashlib
import os
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set

import torch
from torch.utils.data import DataLoader, Dataset
from PIL import Image

from .dataset import IMAGE_EXTENSIONS, SynRecord, eval_transform
from .utils.common import ensure_dir, normalize_path, save_json

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
SYN_FILTER_ROOT = os.path.join(PROJECT_ROOT, "syn_filter")


def should_refresh_syn(epoch: int, syn_start_epoch: int, syn_refresh_epochs: int) -> bool:
    if syn_refresh_epochs <= 0:
        return False
    if epoch < syn_start_epoch:
        return False
    return (epoch - syn_start_epoch) % syn_refresh_epochs == 0


@dataclass
class SelectionResult:
    epoch: int
    method: str
    source_txt: str
    records: List[SynRecord]
    list_hash: str
    prediction_accuracy: Optional[Dict]


class SynImageDataset(Dataset):
    def __init__(self, records: Sequence[SynRecord], transform):
        self.records = list(records)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        with Image.open(record.path) as img:
            image = img.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(record.label), record.rel_path, record.class_name


def hash_records(records: Sequence[SynRecord]) -> str:
    h = hashlib.sha256()
    for record in sorted(records, key=lambda item: item.rel_path):
        h.update(record.rel_path.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


class SynSelector:
    def __init__(
        self,
        method: str,
        outputs_dir: str,
        synth_root: str,
        class_to_idx: Dict[str, int],
        output_dir: str,
        img_size: int = 224,
        syn_list_path: Optional[str] = None,
        syn_list_pattern: Optional[str] = None,
        output_prefix: str = "wildfish-images",
        allowed_labels: Optional[Set[int]] = None,
        label_map: Optional[Dict[int, int]] = None,
        syn_refresh_epochs: int = 0,
        syn_start_epoch: int = 10,
        dynamic_classifier_refresh: bool = False,
        model_name: str = "resnet50",
        train_txt: Optional[str] = None,
        real_image_root: Optional[str] = None,
        initial_checkpoint: Optional[str] = None,
        filter_target_total_per_class: int = 34,
        filter_batch_size: int = 64,
        filter_num_workers: int = 4,
        filter_device: str = "auto",
        filter_use_amp: bool = True,
        wildfish_to_imgfolder: Optional[Dict[int, int]] = None,
        train_label_map: Optional[Dict[int, int]] = None,
        filter_allowed_wildfish_labels: Optional[Set[int]] = None,
        num_full_classes: Optional[int] = None,
        num_train_classes: Optional[int] = None,
        augmentation_mode: str = "bbn",
        selection_mode: str = "list",
        train_counts_by_label: Optional[Dict[int, int]] = None,
        selection_seed: int = 42,
        accuracy_scope: str = "selected",
        accuracy_batch_size: Optional[int] = None,
        accuracy_num_workers: Optional[int] = None,
        accuracy_use_amp: bool = True,
    ):
        self.method = "classifier" if method == "resnet50" else method
        self.outputs_dir = normalize_path(outputs_dir)
        self.synth_root = normalize_path(synth_root)
        self.class_to_idx = dict(class_to_idx)
        self.output_dir = normalize_path(output_dir)
        self.history_dir = ensure_dir(os.path.join(self.output_dir, "syn_history"))
        self.generated_dir = ensure_dir(os.path.join(self.history_dir, "generated"))
        self.img_size = int(img_size)
        self.syn_list_path = syn_list_path
        self.syn_list_pattern = syn_list_pattern
        self.output_prefix = output_prefix.strip("/")
        self.allowed_labels = set(allowed_labels or [])
        self.label_map = dict(label_map or {})
        self.syn_refresh_epochs = int(syn_refresh_epochs)
        self.syn_start_epoch = int(syn_start_epoch)
        self.dynamic_classifier_refresh = bool(dynamic_classifier_refresh)
        self.model_name = model_name
        self.train_txt = normalize_path(train_txt) if train_txt else None
        self.real_image_root = normalize_path(real_image_root) if real_image_root else None
        self.initial_checkpoint = normalize_path(initial_checkpoint) if initial_checkpoint else None
        self.filter_target_total_per_class = int(filter_target_total_per_class)
        self.filter_batch_size = int(filter_batch_size)
        self.filter_num_workers = int(filter_num_workers)
        self.filter_device = filter_device
        self.filter_use_amp = bool(filter_use_amp)
        self.wildfish_to_imgfolder = dict(wildfish_to_imgfolder or {})
        self.train_label_map = dict(train_label_map or {})
        self.filter_allowed_wildfish_labels = set(filter_allowed_wildfish_labels or [])
        self.num_full_classes = num_full_classes
        self.num_train_classes = num_train_classes
        self.augmentation_mode = augmentation_mode
        self.selection_mode = selection_mode
        self.train_counts_by_label = {int(k): int(v) for k, v in (train_counts_by_label or {}).items()}
        self.selection_seed = int(selection_seed)
        if accuracy_scope not in {"none", "selected", "all"}:
            raise ValueError(f"Unsupported synthetic accuracy scope: {accuracy_scope}")
        self.accuracy_scope = accuracy_scope
        self.accuracy_batch_size = int(accuracy_batch_size) if accuracy_batch_size is not None else None
        self.accuracy_num_workers = int(accuracy_num_workers) if accuracy_num_workers is not None else None
        self.accuracy_use_amp = bool(accuracy_use_amp)
        self.previous_records: Optional[List[SynRecord]] = None
        self._previous_epoch: int = 0
        self._all_records_cache: Optional[List[SynRecord]] = None

    def _default_list_path(self) -> str:
        if self.method == "classifier":
            return os.path.join(self.outputs_dir, "syn_classifier.txt")
        if self.method == "dinov2_cls":
            preferred = os.path.join(self.outputs_dir, "syn_dinov2_vitg14_reg4.txt")
            if os.path.exists(preferred):
                return preferred
            return os.path.join(self.outputs_dir, "syn_dinov2_vits14.txt")
        if self.method == "dinov2_match":
            matches = sorted(glob.glob(os.path.join(self.outputs_dir, "syn_dinov2_match*.txt")))
            if matches:
                return matches[-1]
            raise FileNotFoundError(
                "No dinov2_match selection txt found. Pass --syn-list-path or create syn_dinov2_match*.txt."
            )
        raise ValueError(f"Unsupported --syn-filter-method: {self.method}")

    def _generated_txt_path(self, epoch: int) -> str:
        return os.path.join(self.generated_dir, f"syn_epoch_{epoch}.txt")

    def _should_regenerate_classifier(self, epoch: int) -> bool:
        return (
            self.method == "classifier"
            and self.dynamic_classifier_refresh
            and should_refresh_syn(epoch, self.syn_start_epoch, self.syn_refresh_epochs)
            and self.syn_list_path is None
            and self.syn_list_pattern is None
        )


    def _resolve_checkpoint_for_filter(self, checkpoint_path: Optional[str]) -> str:
        if checkpoint_path and os.path.exists(checkpoint_path):
            return normalize_path(checkpoint_path)
        if self.initial_checkpoint and os.path.exists(self.initial_checkpoint):
            return self.initial_checkpoint
        raise FileNotFoundError(
            "Dynamic classifier syn refresh requires a trained checkpoint "
            f"({self.model_name}_best.pth) or --syn-initial-checkpoint."
        )

    def _build_filter_label_map(self, checkpoint_path: str) -> Optional[Dict[int, int]]:
        if SYN_FILTER_ROOT not in sys.path:
            sys.path.insert(0, SYN_FILTER_ROOT)
        from filter_api import infer_num_classes_from_checkpoint

        num_classes = infer_num_classes_from_checkpoint(checkpoint_path)
        if self.num_full_classes and num_classes == int(self.num_full_classes):
            return dict(self.wildfish_to_imgfolder) or None
        if self.num_train_classes and num_classes == int(self.num_train_classes):
            if self.wildfish_to_imgfolder and self.train_label_map:
                return {
                    wildfish_label: self.train_label_map[imgfolder_label]
                    for wildfish_label, imgfolder_label in self.wildfish_to_imgfolder.items()
                    if imgfolder_label in self.train_label_map
                }
            return dict(self.train_label_map) or None
        raise ValueError(
            f"Checkpoint classes ({num_classes}) do not match full ({self.num_full_classes}) "
            f"or train ({self.num_train_classes}) class counts."
        )

    def regenerate_classifier_txt(self, epoch: int, checkpoint_path: Optional[str]) -> str:
        if SYN_FILTER_ROOT not in sys.path:
            sys.path.insert(0, SYN_FILTER_ROOT)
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
            batch_size=self.filter_batch_size,
            num_workers=self.filter_num_workers,
            image_size=self.img_size,
            device=self.filter_device,
            use_amp=self.filter_use_amp,
        )
        run_classifier_filter(cfg)
        return output_txt


    def resolve_list_path(self, epoch: int, checkpoint_path: Optional[str] = None) -> str:
        if self._should_regenerate_classifier(epoch):
            return self.regenerate_classifier_txt(epoch, checkpoint_path)
        if self.syn_list_pattern:
            candidate = self.syn_list_pattern.format(epoch=epoch, method=self.method)
            candidate = normalize_path(candidate)
            if os.path.exists(candidate):
                return candidate
        if self.syn_list_path:
            return normalize_path(self.syn_list_path)
        return self._default_list_path()

    def _resolve_syn_path(self, rel_path: str, class_name: str) -> str:
        rel_path = rel_path.replace("\\", "/")
        if os.path.isabs(rel_path) and os.path.exists(rel_path):
            return rel_path

        candidates = []
        if rel_path.startswith(self.output_prefix + "/"):
            stripped = rel_path[len(self.output_prefix) + 1 :]
            candidates.append(os.path.join(self.synth_root, stripped))
        candidates.append(os.path.join(self.synth_root, rel_path))
        candidates.append(os.path.join(self.synth_root, class_name, os.path.basename(rel_path)))

        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate
        raise FileNotFoundError(f"Could not resolve synthetic path {rel_path!r} under {self.synth_root}")

    def read_records(self, txt_path: str) -> List[SynRecord]:
        if not os.path.exists(txt_path):
            raise FileNotFoundError(f"Synthetic selection txt not found: {txt_path}")
        records: List[SynRecord] = []
        with open(txt_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                rel_path = parts[0]
                path_parts = rel_path.replace("\\", "/").split("/")
                if len(path_parts) < 2:
                    raise ValueError(f"Bad synthetic line {txt_path}:{line_no}: {line}")
                class_name = path_parts[-2]
                if class_name not in self.class_to_idx:
                    continue
                label = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else int(self.class_to_idx[class_name])
                if self.allowed_labels and label not in self.allowed_labels:
                    continue
                abs_path = self._resolve_syn_path(rel_path, class_name)
                records.append(SynRecord(path=abs_path, label=label, class_name=class_name, rel_path=rel_path))
        return records

    def collect_all_records(self) -> List[SynRecord]:
        if self._all_records_cache is not None:
            return list(self._all_records_cache)
        if not os.path.isdir(self.synth_root):
            self._all_records_cache = []
            return []
        records: List[SynRecord] = []
        for class_name in sorted(os.listdir(self.synth_root)):
            class_dir = os.path.join(self.synth_root, class_name)
            if not os.path.isdir(class_dir) or class_name not in self.class_to_idx:
                continue
            label = int(self.class_to_idx[class_name])
            if self.allowed_labels and label not in self.allowed_labels:
                continue
            for filename in sorted(os.listdir(class_dir)):
                if not filename.endswith(IMAGE_EXTENSIONS):
                    continue
                rel_path = os.path.join(self.output_prefix, class_name, filename).replace(os.sep, "/")
                records.append(
                    SynRecord(
                        path=os.path.join(class_dir, filename),
                        label=label,
                        class_name=class_name,
                        rel_path=rel_path,
                    )
                )
        self._all_records_cache = records
        return list(records)

    def _select_mean_fill_records(self, records: Sequence[SynRecord]) -> List[SynRecord]:
        by_label: Dict[int, List[SynRecord]] = defaultdict(list)
        for record in records:
            by_label[int(record.label)].append(record)

        selected: List[SynRecord] = []
        labels = sorted(set(self.class_to_idx.values()))
        if self.allowed_labels:
            labels = [label for label in labels if int(label) in self.allowed_labels]

        for label in labels:
            candidates = sorted(by_label.get(int(label), []), key=lambda item: item.rel_path)
            real_count = int(self.train_counts_by_label.get(int(label), 0))
            need = max(0, self.filter_target_total_per_class - real_count)
            if need <= 0 or not candidates:
                continue
            if need >= len(candidates):
                chosen = candidates
            else:
                rng = random.Random(self.selection_seed + int(label))
                chosen = sorted(rng.sample(candidates, need), key=lambda item: item.rel_path)
            selected.extend(chosen)
        return sorted(selected, key=lambda item: (item.label, item.rel_path))

    def _write_generated_records_txt(self, epoch: int, records: Sequence[SynRecord]) -> str:
        path = self._generated_txt_path(epoch)
        with open(path, "w", encoding="utf-8") as f:
            for record in sorted(records, key=lambda item: (item.label, item.rel_path)):
                f.write(f"{record.rel_path}\n")
        return path

    def _has_filter_checkpoint(self, checkpoint_path: Optional[str]) -> bool:
        return bool(
            (checkpoint_path and os.path.exists(checkpoint_path))
            or (self.initial_checkpoint and os.path.exists(self.initial_checkpoint))
        )

    def _read_static_records_for_epoch(self, epoch: int, checkpoint_path: Optional[str]) -> tuple[str, List[SynRecord], bool]:
        if self.selection_mode == "mean-fill" and not (self.syn_list_path or self.syn_list_pattern):
            records = self._select_mean_fill_records(self.collect_all_records())
            return self._write_generated_records_txt(epoch, records), records, False

        txt_path = self.resolve_list_path(epoch, checkpoint_path=checkpoint_path)
        records = self.read_records(txt_path)
        if self.selection_mode == "mean-fill":
            records = self._select_mean_fill_records(records)
            txt_path = self._write_generated_records_txt(epoch, records)
        return txt_path, records, False

    def _epoch_history_txt(self, epoch: int) -> str:
        return os.path.join(self.history_dir, f"epoch_{epoch}.txt")

    def _write_epoch_txt(self, epoch: int, records: Sequence[SynRecord]) -> str:
        path = self._epoch_history_txt(epoch)
        with open(path, "w", encoding="utf-8") as f:
            for record in sorted(records, key=lambda item: (item.label, item.rel_path)):
                f.write(f"{record.rel_path}\n")
        return path

    def restore_from_history(self, last_completed_epoch: int) -> Optional[List[SynRecord]]:
        epoch_txt = self._epoch_history_txt(last_completed_epoch)
        if not os.path.exists(epoch_txt):
            candidates = sorted(
                glob.glob(os.path.join(self.history_dir, "epoch_*.txt")),
                key=lambda path: int(os.path.basename(path).split("_")[1].split(".")[0]),
            )
            if not candidates:
                return None
            epoch_txt = candidates[-1]
            last_completed_epoch = int(os.path.basename(epoch_txt).split("_")[1].split(".")[0])
            print(
                f"[SynSelector] epoch_{last_completed_epoch}.txt missing; "
                f"falling back to {os.path.basename(epoch_txt)}"
            )
        records = self.read_records(epoch_txt)
        self.previous_records = list(records)
        self._previous_epoch = last_completed_epoch
        return records

    def _write_diff(self, prev_epoch: int, epoch: int, prev: Sequence[SynRecord], cur: Sequence[SynRecord], stats: Optional[Dict]) -> str:
        prev_set = {r.rel_path for r in prev}
        cur_set = {r.rel_path for r in cur}
        payload = {
            "from_epoch": prev_epoch,
            "to_epoch": epoch,
            "added_samples": sorted(cur_set - prev_set),
            "removed_samples": sorted(prev_set - cur_set),
            "kept_samples": sorted(cur_set & prev_set),
            "prediction_accuracy": stats,
        }
        path = os.path.join(self.history_dir, f"diff_epoch_{prev_epoch}_{epoch}.json")
        save_json(path, payload)
        return path

    @torch.inference_mode()
    def evaluate_syn_predictions(
        self,
        model: torch.nn.Module,
        records: Sequence[SynRecord],
        device: torch.device,
        batch_size: int,
        num_workers: int,
        max_batches: Optional[int] = None,
        use_amp: bool = True,
    ) -> Dict:
        if model is None or not records:
            return {"overall": None, "total": 0, "correct": 0, "per_class": {}}
        was_training = model.training
        original_device = next(model.parameters()).device
        target_device = torch.device(device) if device is not None else original_device
        moved_model = original_device != target_device
        if moved_model:
            model.to(target_device)
        model.eval()
        model_device = next(model.parameters()).device
        workers = max(0, int(num_workers))
        loader_kwargs = {
            "batch_size": int(batch_size),
            "shuffle": False,
            "num_workers": workers,
            "pin_memory": model_device.type == "cuda",
        }
        if workers > 0:
            loader_kwargs["persistent_workers"] = True
            loader_kwargs["prefetch_factor"] = 2
        loader = DataLoader(
            SynImageDataset(records, eval_transform(self.img_size, self.augmentation_mode)),
            **loader_kwargs,
        )
        per_class_total = defaultdict(int)
        per_class_correct = defaultdict(int)
        total = 0
        correct = 0
        amp_enabled = bool(use_amp and model_device.type == "cuda")
        try:
            for batch_idx, (images, labels, _paths, class_names) in enumerate(loader):
                if max_batches is not None and batch_idx >= max_batches:
                    break
                if self.label_map:
                    keep = [idx for idx, label in enumerate(labels.tolist()) if int(label) in self.label_map]
                    if not keep:
                        continue
                    images = images[keep]
                    labels = torch.tensor([self.label_map[int(labels[idx].item())] for idx in keep], dtype=torch.long)
                    class_names = [class_names[idx] for idx in keep]
                images = images.to(model_device, non_blocking=True)
                labels = labels.to(model_device, non_blocking=True)
                with torch.autocast(device_type=model_device.type, dtype=torch.float16, enabled=amp_enabled):
                    logits = model(images)
                preds = logits.argmax(dim=1)
                matches = preds.eq(labels)
                total += int(labels.numel())
                correct += int(matches.sum().item())
                for idx, class_name in enumerate(class_names):
                    per_class_total[class_name] += 1
                    per_class_correct[class_name] += int(matches[idx].item())
        finally:
            if was_training:
                model.train()
            if moved_model:
                model.to(original_device)
        per_class = {
            name: {
                "total": per_class_total[name],
                "correct": per_class_correct[name],
                "accuracy": per_class_correct[name] / max(per_class_total[name], 1),
            }
            for name in sorted(per_class_total)
        }
        return {
            "overall": None if total == 0 else correct / total,
            "total": total,
            "correct": correct,
            "per_class": per_class,
        }

    def build_prediction_accuracy(
        self,
        model: Optional[torch.nn.Module],
        selected_records: Sequence[SynRecord],
        device: Optional[torch.device],
        batch_size: int,
        num_workers: int,
        max_eval_batches: Optional[int] = None,
    ) -> Optional[Dict]:
        if model is None or device is None or self.accuracy_scope == "none":
            return None
        eval_batch_size = self.accuracy_batch_size or batch_size
        eval_workers = self.accuracy_num_workers if self.accuracy_num_workers is not None else num_workers
        selected_stats = self.evaluate_syn_predictions(
            model,
            selected_records,
            device,
            eval_batch_size,
            eval_workers,
            max_batches=max_eval_batches,
            use_amp=self.accuracy_use_amp,
        )
        all_stats = None
        if self.accuracy_scope == "all":
            all_stats = self.evaluate_syn_predictions(
                model,
                self.collect_all_records(),
                device,
                eval_batch_size,
                eval_workers,
                max_batches=max_eval_batches,
                use_amp=self.accuracy_use_amp,
            )
        return {
            "scope": self.accuracy_scope,
            "all_synthetic": (
                {
                    "overall": all_stats.get("overall"),
                    "total": all_stats.get("total", 0),
                    "correct": all_stats.get("correct", 0),
                }
                if all_stats is not None
                else {"overall": None, "total": 0, "correct": 0, "skipped": True}
            ),
            "selected_synthetic": selected_stats,
            # Backward-compatible aliases for existing analysis scripts.
            "overall": selected_stats.get("overall"),
            "total": selected_stats.get("total", 0),
            "correct": selected_stats.get("correct", 0),
            "per_class": selected_stats.get("per_class", {}),
        }

    def refresh(
        self,
        epoch: int,
        model: Optional[torch.nn.Module] = None,
        device: Optional[torch.device] = None,
        batch_size: int = 64,
        num_workers: int = 0,
        max_eval_batches: Optional[int] = None,
        checkpoint_path: Optional[str] = None,
    ) -> SelectionResult:
        regenerated = self._should_regenerate_classifier(epoch)
        static_fallback = False
        if regenerated and self._has_filter_checkpoint(checkpoint_path):
            txt_path = self.resolve_list_path(epoch, checkpoint_path=checkpoint_path)
            records = self.read_records(txt_path)
        else:
            if regenerated and self.selection_mode != "mean-fill":
                txt_path = self.resolve_list_path(epoch, checkpoint_path=checkpoint_path)
                records = self.read_records(txt_path)
            else:
                txt_path, records, _ = self._read_static_records_for_epoch(epoch, checkpoint_path)
                static_fallback = regenerated
                regenerated = False
        stats = None
        if model is not None and device is not None:
            stats = self.build_prediction_accuracy(
                model,
                records,
                device,
                batch_size,
                num_workers,
                max_eval_batches=max_eval_batches,
            )
        self._write_epoch_txt(epoch, records)
        if self.previous_records is not None:
            prev_epoch = getattr(self, "_previous_epoch", 0)
            self._write_diff(prev_epoch, epoch, self.previous_records, records, stats)
        self.previous_records = list(records)
        self._previous_epoch = epoch
        result = SelectionResult(
            epoch=epoch,
            method=self.method,
            source_txt=txt_path,
            records=records,
            list_hash=hash_records(records),
            prediction_accuracy=stats,
        )
        save_json(
            os.path.join(self.history_dir, f"epoch_{epoch}.json"),
            {
                "epoch": epoch,
                "method": self.method,
                "source_txt": txt_path,
                "num_records": len(records),
                "list_hash": result.list_hash,
                "prediction_accuracy": stats,
                "dynamic_regenerated": regenerated,
                "static_fallback": static_fallback,
                "selection_mode": self.selection_mode,
                "filter_checkpoint": checkpoint_path if regenerated else None,
            },
        )
        return result

