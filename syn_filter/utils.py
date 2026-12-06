import csv
import os
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision import transforms
from tqdm.auto import tqdm


ImageFile.LOAD_TRUNCATED_IMAGES = True

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".ppm", ".JPG", ".JPEG", ".PNG", ".BMP", ".WEBP", ".PPM")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class TrainSample:
    rel_path: str
    label: int
    class_name: str
    abs_path: str


@dataclass(frozen=True)
class SynSample:
    abs_path: str
    rel_output_path: str
    label: int
    class_name: str


@dataclass(frozen=True)
class SynPrediction:
    sample: SynSample
    pred_label: int
    pred_class: str
    max_prob: float
    target_prob: float
    correct: bool


def normalize_user_path(path: str) -> str:
    """Accept Linux paths and copied Windows-style absolute paths like \\opt\\data."""
    return os.path.abspath(os.path.expanduser(path.replace("\\", os.sep)))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_name: str) -> torch.device:
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        print("[WARN] CUDA requested but unavailable; falling back to CPU.")
        device_name = "cpu"
    return torch.device(device_name)


def infer_class_name_from_filename(path: str) -> str:
    stem = os.path.splitext(os.path.basename(path))[0]
    prefix, sep, suffix = stem.rpartition("_")
    if sep and suffix.isdigit():
        return prefix
    return stem


def read_train_txt(train_txt: str, real_image_root: str) -> Tuple[List[TrainSample], Dict[int, str], Dict[str, int]]:
    train_txt = normalize_user_path(train_txt)
    real_image_root = normalize_user_path(real_image_root)
    rows: List[Tuple[str, int, str]] = []
    id_to_class_candidates: Dict[int, Counter] = defaultdict(Counter)

    with open(train_txt, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                raise ValueError(f"Invalid train.txt line {line_no}: {line!r}")
            rel_path = parts[0]
            label = int(parts[1])
            class_name = parts[2] if len(parts) >= 3 else infer_class_name_from_filename(rel_path)
            rows.append((rel_path, label, class_name))
            id_to_class_candidates[label][class_name] += 1

    id_to_class = {
        label: counts.most_common(1)[0][0]
        for label, counts in sorted(id_to_class_candidates.items())
    }
    class_to_id = {name: label for label, name in id_to_class.items()}
    filename_index = build_filename_index(real_image_root)

    samples: List[TrainSample] = []
    missing: List[str] = []
    for rel_path, label, fallback_class_name in rows:
        class_name = id_to_class.get(label, fallback_class_name)
        abs_path = resolve_real_image_path(rel_path, real_image_root, filename_index)
        if abs_path is None:
            missing.append(rel_path)
            continue
        samples.append(TrainSample(rel_path=rel_path, label=label, class_name=class_name, abs_path=abs_path))

    if missing:
        preview = ", ".join(missing[:5])
        raise FileNotFoundError(
            f"Could not resolve {len(missing)} real images under {real_image_root}. "
            f"Examples: {preview}"
        )
    return samples, id_to_class, class_to_id


def build_filename_index(root: str) -> Dict[str, str]:
    index: Dict[str, str] = {}
    if not os.path.isdir(root):
        return index
    for current_root, _dirs, files in os.walk(root):
        for filename in files:
            if filename.endswith(IMAGE_EXTENSIONS) and filename not in index:
                index[filename] = os.path.join(current_root, filename)
    return index


def resolve_real_image_path(rel_path: str, real_image_root: str, filename_index: Dict[str, str]) -> Optional[str]:
    candidate = normalize_user_path(rel_path) if os.path.isabs(rel_path) else os.path.join(real_image_root, rel_path)
    if os.path.exists(candidate):
        return candidate
    return filename_index.get(os.path.basename(rel_path))


def collect_syn_samples(
    syn_image_root: str,
    class_to_id: Dict[str, int],
    output_prefix: str,
) -> List[SynSample]:
    syn_image_root = normalize_user_path(syn_image_root)
    samples: List[SynSample] = []
    if not os.path.isdir(syn_image_root):
        raise FileNotFoundError(f"Synthetic image root not found: {syn_image_root}")

    for class_name in sorted(os.listdir(syn_image_root)):
        class_dir = os.path.join(syn_image_root, class_name)
        if not os.path.isdir(class_dir) or class_name not in class_to_id:
            continue
        label = class_to_id[class_name]
        for filename in sorted(os.listdir(class_dir)):
            if not filename.endswith(IMAGE_EXTENSIONS):
                continue
            abs_path = os.path.join(class_dir, filename)
            rel_output_path = os.path.join(output_prefix, class_name, filename).replace(os.sep, "/")
            samples.append(
                SynSample(
                    abs_path=abs_path,
                    rel_output_path=rel_output_path,
                    label=label,
                    class_name=class_name,
                )
            )
    return samples


class ImagePathDataset(Dataset):
    def __init__(self, samples: Sequence[Union[TrainSample, SynSample]], transform):
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        with Image.open(sample.abs_path) as img:
            image = img.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(sample.label), sample.abs_path, sample.class_name


def build_eval_transform(image_size: int = 224):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def chunked(iterable: Sequence, chunk_size: int) -> Iterable[Sequence]:
    for start in range(0, len(iterable), chunk_size):
        yield iterable[start : start + chunk_size]


def class_counts(samples: Sequence[Union[TrainSample, SynSample]]) -> Dict[int, int]:
    return dict(Counter(int(sample.label) for sample in samples))


def write_syn_prediction_details(path: str, predictions: Sequence[SynPrediction]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["path", "true_class", "true_label", "pred_class", "pred_label", "max_prob", "target_prob", "correct"]
        )
        for pred in predictions:
            sample = pred.sample
            writer.writerow(
                [
                    sample.rel_output_path,
                    sample.class_name,
                    sample.label,
                    pred.pred_class,
                    pred.pred_label,
                    f"{pred.max_prob:.6f}",
                    f"{pred.target_prob:.6f}",
                    int(pred.correct),
                ]
            )


def write_syn_prediction_per_class(
    path: str,
    predictions: Sequence[SynPrediction],
    id_to_class: Dict[int, str],
) -> None:
    by_label: Dict[int, List[SynPrediction]] = defaultdict(list)
    for pred in predictions:
        by_label[int(pred.sample.label)].append(pred)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "total", "correct", "accuracy"])
        for label in sorted(id_to_class):
            class_name = id_to_class[label]
            class_preds = by_label.get(label, [])
            total = len(class_preds)
            correct = sum(int(p.correct) for p in class_preds)
            accuracy = "" if total == 0 else f"{correct / total:.6f}"
            writer.writerow([class_name, total, correct, accuracy])


def write_syn_prediction_summary(
    path: str,
    predictions: Sequence[SynPrediction],
    backend: str,
    id_to_class: Dict[int, str],
) -> None:
    by_label: Dict[int, List[SynPrediction]] = defaultdict(list)
    for pred in predictions:
        by_label[int(pred.sample.label)].append(pred)

    total = len(predictions)
    correct = sum(int(p.correct) for p in predictions)
    wrong = total - correct
    overall_accuracy = correct / max(total, 1)

    per_class_accs = []
    for label in id_to_class:
        class_preds = by_label.get(label, [])
        if class_preds:
            per_class_accs.append(sum(int(p.correct) for p in class_preds) / len(class_preds))
    macro_accuracy = float(np.mean(per_class_accs)) if per_class_accs else 0.0

    max_probs = np.asarray([p.max_prob for p in predictions], dtype=np.float64)
    target_probs = np.asarray([p.target_prob for p in predictions], dtype=np.float64)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"backend: {backend}\n")
        f.write(f"num_samples: {total}\n")
        f.write(f"num_classes: {len(id_to_class)}\n")
        f.write(f"overall_accuracy: {overall_accuracy:.6f}\n")
        f.write(f"macro_accuracy: {macro_accuracy:.6f}\n")
        f.write(f"correct: {correct}\n")
        f.write(f"wrong: {wrong}\n")
        if total > 0:
            f.write(f"mean_max_prob: {max_probs.mean():.6f}\n")
            f.write(f"median_max_prob: {np.median(max_probs):.6f}\n")
            f.write(f"mean_target_prob: {target_probs.mean():.6f}\n")
            f.write(f"median_target_prob: {np.median(target_probs):.6f}\n")
        else:
            f.write("mean_max_prob: NA\n")
            f.write("median_max_prob: NA\n")
            f.write("mean_target_prob: NA\n")
            f.write("median_target_prob: NA\n")


def write_syn_txt(path: str, selected: Sequence[Tuple[SynSample, float]], include_label: bool) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for sample, _score in selected:
            if include_label:
                f.write(f"{sample.rel_output_path} {sample.label}\n")
            else:
                f.write(f"{sample.rel_output_path}\n")


def summarize_thresholds(
    path: str,
    per_class_thresholds: Dict[str, Optional[float]],
    per_class_selected: Dict[str, int],
    per_class_available: Dict[str, int],
    rule_name: str,
) -> None:
    values = [v for v in per_class_thresholds.values() if v is not None]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"rule: {rule_name}\n")
        f.write(f"num_classes_with_selection: {len(values)}\n")
        if values:
            arr = np.asarray(values, dtype=np.float64)
            f.write(f"overall_average_threshold: {arr.mean():.6f}\n")
            f.write(f"highest_threshold: {arr.max():.6f}\n")
            f.write(f"lowest_threshold: {arr.min():.6f}\n")
            f.write("threshold_distribution:\n")
            for q in [0, 10, 25, 50, 75, 90, 100]:
                f.write(f"  p{q}: {np.percentile(arr, q):.6f}\n")
        else:
            f.write("overall_average_threshold: NA\n")
            f.write("highest_threshold: NA\n")
            f.write("lowest_threshold: NA\n")
            f.write("threshold_distribution: NA\n")

        f.write("\nper_class:\n")
        f.write("class\tavailable\tselected\taverage_threshold\n")
        for class_name in sorted(per_class_available):
            threshold = per_class_thresholds.get(class_name)
            threshold_text = "NA" if threshold is None else f"{threshold:.6f}"
            f.write(
                f"{class_name}\t{per_class_available.get(class_name, 0)}\t"
                f"{per_class_selected.get(class_name, 0)}\t{threshold_text}\n"
            )


def progress(iterable, desc: str):
    return tqdm(iterable, desc=desc, dynamic_ncols=True)
