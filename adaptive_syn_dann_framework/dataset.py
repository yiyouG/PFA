from __future__ import annotations

import os
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

try:
    import cv2
    import numpy as np
except Exception:
    cv2 = None
    np = None

from .utils.common import normalize_path

ImageFile.LOAD_TRUNCATED_IMAGES = True

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".ppm", ".JPG", ".JPEG", ".PNG", ".BMP", ".WEBP", ".PPM")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SUPPORTED_AUGMENTATION_MODES = ("underwater", "bbn", "real-guided")

# Measured by Real-guided_Synthetic_Texture_Enhancement/outputs/texture_stats.
# The synthetic domain is close in frequency/sharpness but lower in G/B mean
# and slightly higher in channel std, so this mode nudges synth color stats
# toward the real-domain values.
REAL_GUIDED_RGB_MEAN = (0.36240194864714137, 0.4168911073035374, 0.39730326340415306)
REAL_GUIDED_RGB_STD = (0.2190748331525855, 0.21448197943932892, 0.20997823499525128)


@dataclass(frozen=True)
class SynRecord:
    path: str
    label: int
    class_name: str
    rel_path: str


class UnderwaterEnhance:
    def __init__(
        self,
        clip_limit: float = 2.0,
        tile_grid_size: Tuple[int, int] = (8, 8),
        clahe_blend: float = 1.0,
        target_rgb_mean: Optional[Tuple[float, float, float]] = None,
        target_rgb_std: Optional[Tuple[float, float, float]] = None,
        color_strength: float = 0.0,
    ):
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size
        self.clahe_blend = float(max(0.0, min(1.0, clahe_blend)))
        self.target_rgb_mean = target_rgb_mean
        self.target_rgb_std = target_rgb_std
        self.color_strength = float(max(0.0, min(1.0, color_strength)))

    def _apply_clahe(self, arr: "np.ndarray") -> "np.ndarray":
        if cv2 is None or self.clahe_blend <= 0.0:
            return arr
        img_np = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=self.tile_grid_size)
        l = clahe.apply(l)
        lab = cv2.merge((l, a, b))
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0
        return arr * (1.0 - self.clahe_blend) + enhanced * self.clahe_blend

    def _match_color_stats(self, arr: "np.ndarray") -> "np.ndarray":
        if self.color_strength <= 0.0 or self.target_rgb_mean is None:
            return arr
        src_mean = arr.mean(axis=(0, 1), keepdims=True)
        target_mean = np.asarray(self.target_rgb_mean, dtype=np.float32).reshape(1, 1, 3)

        if self.target_rgb_std is None:
            matched = arr + (target_mean - src_mean)
        else:
            src_std = arr.std(axis=(0, 1), keepdims=True) + 1e-6
            target_std = np.asarray(self.target_rgb_std, dtype=np.float32).reshape(1, 1, 3)
            matched = (arr - src_mean) / src_std * target_std + target_mean

        return arr * (1.0 - self.color_strength) + matched * self.color_strength

    def __call__(self, img):
        if np is None or (cv2 is None and self.color_strength <= 0.0):
            return img
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        arr = self._apply_clahe(arr)
        arr = self._match_color_stats(arr)
        arr = np.clip(arr, 0.0, 1.0)
        return Image.fromarray((arr * 255.0).astype(np.uint8))


def _ensure_augmentation_mode(augmentation_mode: str) -> None:
    if augmentation_mode not in SUPPORTED_AUGMENTATION_MODES:
        raise ValueError(
            f"Unsupported augmentation_mode: {augmentation_mode}. "
            f"Choose from {', '.join(SUPPORTED_AUGMENTATION_MODES)}."
        )


def train_transform_real(img_size: int, augmentation_mode: str = "underwater"):
    _ensure_augmentation_mode(augmentation_mode)
    if augmentation_mode == "bbn":
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(img_size),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    if augmentation_mode == "real-guided":
        return transforms.Compose(
            [
                transforms.Resize((256, 256)),
                UnderwaterEnhance(clip_limit=1.2, clahe_blend=0.12),
                transforms.RandomRotation(degrees=12),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomResizedCrop(img_size, scale=(0.9, 1.0)),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((256, 256)),
            UnderwaterEnhance(clip_limit=2.0),
            transforms.RandomRotation(degrees=15),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomResizedCrop(img_size, scale=(0.9, 1.0)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def train_transform_synth(img_size: int, augmentation_mode: str = "underwater"):
    _ensure_augmentation_mode(augmentation_mode)
    if augmentation_mode == "bbn":
        return train_transform_real(img_size, augmentation_mode="bbn")
    if augmentation_mode == "real-guided":
        return transforms.Compose(
            [
                transforms.Resize((256, 256)),
                UnderwaterEnhance(
                    clip_limit=1.0,
                    clahe_blend=0.0,
                    target_rgb_mean=REAL_GUIDED_RGB_MEAN,
                    target_rgb_std=REAL_GUIDED_RGB_STD,
                    color_strength=0.35,
                ),
                transforms.RandomRotation(degrees=15),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
                transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.12, hue=0.03),
                transforms.RandomApply(
                    [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.5))],
                    p=0.25,
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((256, 256)),
            UnderwaterEnhance(clip_limit=2.0),
            transforms.RandomRotation(degrees=25),
            transforms.RandomHorizontalFlip(p=0.5),
            # transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            # transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def eval_transform(img_size: int, augmentation_mode: str = "underwater"):
    _ensure_augmentation_mode(augmentation_mode)
    if augmentation_mode == "bbn":
        return transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    if augmentation_mode == "real-guided":
        return transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                UnderwaterEnhance(clip_limit=1.2, clahe_blend=0.12),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            UnderwaterEnhance(clip_limit=2.0),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def species_from_filename(filename: str) -> str:
    stem = Path(filename).stem
    prefix, sep, suffix = stem.rpartition("_")
    if sep and suffix.isdigit():
        return prefix
    if "_" in stem:
        return stem.rsplit("_", 1)[0]
    return stem


def read_annotation(annotation_path: str) -> List[Tuple[str, int, str]]:
    rows = []
    with open(annotation_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                raise ValueError(f"Bad annotation line {annotation_path}:{line_no}: {line}")
            rel_path = parts[0]
            label = int(parts[1])
            rows.append((rel_path, label, species_from_filename(rel_path)))
    return rows


def build_image_index(images_root: str) -> Dict[str, Path]:
    root = Path(images_root)
    index: Dict[str, Path] = {}
    if not root.is_dir():
        return index
    for path in root.rglob("*"):
        if path.is_file() and path.suffix in IMAGE_EXTENSIONS and path.name not in index:
            index[path.name] = path.resolve()
    return index


def _safe_link(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def materialize_wildfish_imagefolder(
    wildfish_root: str,
    setting: str,
    cache_dir: str,
    rebuild: bool = False,
) -> Tuple[str, str]:
    root = Path(normalize_path(wildfish_root))
    cache_root = Path(normalize_path(cache_dir)) / setting
    train_dir = cache_root / "train"
    val_dir = cache_root / "val"
    marker = cache_root / ".complete"
    if marker.exists() and train_dir.is_dir() and val_dir.is_dir() and not rebuild:
        print(f"[WildFish] Reusing cached ImageFolder split: {cache_root}")
        return str(train_dir), str(val_dir)

    if cache_root.exists():
        shutil.rmtree(cache_root)
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    ann_root = root / "annotations" / setting
    train_rows = read_annotation(str(ann_root / "train.txt"))
    val_rows = read_annotation(str(ann_root / "val.txt"))
    image_index = build_image_index(str(root / "images"))

    def materialize(rows: Sequence[Tuple[str, int, str]], split_dir: Path) -> int:
        missing = []
        count = 0
        for rel_path, _label, class_name in rows:
            src = image_index.get(os.path.basename(rel_path))
            if src is None:
                missing.append(rel_path)
                continue
            _safe_link(src, split_dir / class_name / os.path.basename(rel_path))
            count += 1
        if missing:
            raise FileNotFoundError(f"{len(missing)} WildFish images missing. Examples: {missing[:5]}")
        return count

    n_train = materialize(train_rows, train_dir)
    n_val = materialize(val_rows, val_dir)
    marker.write_text(f"setting={setting}\ntrain={n_train}\nval={n_val}\nsource={root}\n", encoding="utf-8")
    print(f"[WildFish] Built cached ImageFolder split: {cache_root}")
    return str(train_dir), str(val_dir)


class HybridSyntheticDataset(Dataset):
    def __init__(
        self,
        real_dir: str,
        synth_records: Sequence[SynRecord],
        transform_real=None,
        transform_synth=None,
        data_mode: str = "full",
        few_labels: Optional[Set[int]] = None,
        label_map: Optional[Dict[int, int]] = None,
        active_classes: Optional[Sequence[str]] = None,
        bad_image_log_path: Optional[str] = None,
        synth_label_scope: str = "few",
    ):
        self.all_real_dataset = datasets.ImageFolder(real_dir, transform=None)
        self.classes = list(active_classes) if active_classes is not None else list(self.all_real_dataset.classes)
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
        self.label_map = dict(label_map or {})
        self.transform_real = transform_real
        self.transform_synth = transform_synth or transform_real
        self.data_mode = data_mode
        self.few_labels = set(few_labels or [])
        self.synth_label_scope = synth_label_scope
        self.bad_image_log_path = bad_image_log_path
        self._bad_seen = set()

        if data_mode == "few-only":
            allowed_labels = set(self.label_map) if self.label_map else self.few_labels
            self.real_indices = [
                idx for idx, (_path, label) in enumerate(self.all_real_dataset.samples)
                if int(label) in allowed_labels
            ]
        elif data_mode == "full":
            self.real_indices = list(range(len(self.all_real_dataset.samples)))
        else:
            raise ValueError(f"Unsupported data_mode: {data_mode}")

        self.synth_records: List[SynRecord] = []
        self.update_synth_records(synth_records)

    @property
    def n_real(self) -> int:
        return len(self.real_indices)

    @property
    def n_synth(self) -> int:
        return len(self.synth_records)

    def update_synth_records(self, synth_records: Sequence[SynRecord]) -> None:
        records = list(synth_records)
        if self.synth_label_scope == "few":
            records = [record for record in records if int(record.label) in self.few_labels]
        elif self.synth_label_scope == "all":
            pass
        else:
            raise ValueError(f"Unsupported synth_label_scope: {self.synth_label_scope}")
        if self.label_map:
            records = [
                SynRecord(
                    path=record.path,
                    label=int(self.label_map[int(record.label)]),
                    class_name=record.class_name,
                    rel_path=record.rel_path,
                )
                for record in records
                if int(record.label) in self.label_map
            ]
        self.synth_records = records
        self.synth_samples = [(record.path, record.label) for record in self.synth_records]

    def __len__(self) -> int:
        return self.n_real + self.n_synth

    def _record_bad_image(self, path: str, source: str, error: Exception) -> None:
        if not self.bad_image_log_path or path in self._bad_seen:
            return
        self._bad_seen.add(path)
        os.makedirs(os.path.dirname(self.bad_image_log_path), exist_ok=True)
        with open(self.bad_image_log_path, "a", encoding="utf-8") as f:
            f.write(f"[{source}] {path}\t{type(error).__name__}: {error}\n")

    def _load_image(self, path: str, transform):
        with Image.open(path) as img:
            img = img.convert("RGB")
            if transform is not None:
                img = transform(img)
            return img

    def _map_real_label(self, label: int) -> int:
        if self.label_map:
            return int(self.label_map[int(label)])
        return int(label)

    def __getitem__(self, idx: int):
        if idx < self.n_real:
            real_pos = idx
            for _ in range(5):
                real_idx = self.real_indices[real_pos]
                path, label = self.all_real_dataset.samples[real_idx]
                try:
                    return self._load_image(path, self.transform_real), self._map_real_label(label), 1.0
                except OSError as exc:
                    self._record_bad_image(path, "real", exc)
                    real_pos = (real_pos + 1) % max(self.n_real, 1)
            path, label = self.all_real_dataset.samples[self.real_indices[real_pos]]
            return self._load_image(path, self.transform_real), self._map_real_label(label), 1.0

        synth_idx = idx - self.n_real
        for _ in range(5):
            record = self.synth_records[synth_idx]
            try:
                return self._load_image(record.path, self.transform_synth), int(record.label), 0.0
            except OSError as exc:
                self._record_bad_image(record.path, "synth", exc)
                synth_idx = (synth_idx + 1) % max(self.n_synth, 1)
        record = self.synth_records[synth_idx]
        return self._load_image(record.path, self.transform_synth), int(record.label), 0.0


class RemappedImageFolderDataset(Dataset):
    def __init__(
        self,
        root: str,
        transform=None,
        label_map: Optional[Dict[int, int]] = None,
        active_classes: Optional[Sequence[str]] = None,
    ):
        self.base = datasets.ImageFolder(root, transform=None)
        self.transform = transform
        self.label_map = dict(label_map or {})
        self.classes = list(active_classes) if active_classes is not None else list(self.base.classes)
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
        if self.label_map:
            self.indices = [
                idx for idx, (_path, label) in enumerate(self.base.samples)
                if int(label) in self.label_map
            ]
        else:
            self.indices = list(range(len(self.base.samples)))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        base_idx = self.indices[index]
        path, label = self.base.samples[base_idx]
        with Image.open(path) as img:
            image = img.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        if self.label_map:
            label = self.label_map[int(label)]
        return image, int(label)


def imagefolder_class_counts(dataset: datasets.ImageFolder, class_names: Sequence[str]) -> Dict[str, int]:
    counts = Counter(int(label) for label in dataset.targets)
    return {class_names[label]: int(counts.get(label, 0)) for label in range(len(class_names))}


def infer_few_labels(
    train_dir: str,
    few_shot_threshold: Optional[int] = None,
    many_shot_threshold: Optional[int] = None,
) -> Tuple[Set[int], Dict[str, int], int, int]:
    """Infer few-shot labels and shot thresholds from real train counts.

    When ``few_shot_threshold`` / ``many_shot_threshold`` are provided, they are
    used directly. Otherwise thresholds fall back to count tertiles
    (lower ~1/3 for few, upper ~1/3 boundary for many).
    """
    ds = datasets.ImageFolder(train_dir)
    class_names = ds.classes
    counts_by_name = imagefolder_class_counts(ds, class_names)
    values = sorted(counts_by_name.values())
    if few_shot_threshold is None:
        if not values:
            few_shot_threshold = 0
        else:
            few_shot_threshold = values[max(0, len(values) // 3 - 1)]
    if many_shot_threshold is None:
        many_shot_threshold = values[(2 * len(values)) // 3] if values else 0
    few_shot_threshold = int(few_shot_threshold)
    many_shot_threshold = int(many_shot_threshold)
    if many_shot_threshold < few_shot_threshold:
        raise ValueError(
            f"many_shot_threshold ({many_shot_threshold}) must be >= "
            f"few_shot_threshold ({few_shot_threshold})."
        )
    few_labels = {
        idx for idx, name in enumerate(class_names)
        if counts_by_name.get(name, 0) <= few_shot_threshold
    }
    return few_labels, counts_by_name, few_shot_threshold, many_shot_threshold


def infer_class_name_from_wildfish_path(path: str) -> str:
    stem = os.path.splitext(os.path.basename(path))[0]
    prefix, sep, suffix = stem.rpartition("_")
    if sep and suffix.isdigit():
        return prefix
    return stem


def build_wildfish_label_bridge(
    class_to_idx: Dict[str, int],
    wildfish_train_txt: str,
) -> Tuple[Dict[int, int], Dict[int, int]]:
    label_to_class: Dict[int, str] = {}
    with open(wildfish_train_txt, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            rel_path, label_text = parts[0], parts[1]
            class_name = infer_class_name_from_wildfish_path(rel_path)
            label_to_class[int(label_text)] = class_name

    wildfish_to_imgfolder: Dict[int, int] = {}
    imgfolder_to_wildfish: Dict[int, int] = {}
    for wildfish_label, class_name in label_to_class.items():
        if class_name not in class_to_idx:
            continue
        imgfolder_label = int(class_to_idx[class_name])
        wildfish_to_imgfolder[int(wildfish_label)] = imgfolder_label
        imgfolder_to_wildfish[imgfolder_label] = int(wildfish_label)
    return wildfish_to_imgfolder, imgfolder_to_wildfish


def build_loaders(
    train_dir: str,
    val_dir: str,
    synth_records: Sequence[SynRecord],
    batch_size: int,
    num_workers: int,
    img_size: int,
    data_mode: str,
    few_labels: Set[int],
    augmentation_mode: str,
    label_map: Optional[Dict[int, int]] = None,
    active_classes: Optional[Sequence[str]] = None,
    bad_image_log_path: Optional[str] = None,
    synth_label_scope: str = "few",
):
    tr_real = train_transform_real(img_size, augmentation_mode)
    tr_syn = train_transform_synth(img_size, augmentation_mode)
    hybrid_dataset = HybridSyntheticDataset(
        train_dir,
        synth_records,
        transform_real=tr_real,
        transform_synth=tr_syn,
        data_mode=data_mode,
        few_labels=few_labels,
        label_map=label_map,
        active_classes=active_classes,
        bad_image_log_path=bad_image_log_path,
        synth_label_scope=synth_label_scope,
    )
    real_dataset = HybridSyntheticDataset(
        train_dir,
        [],
        transform_real=tr_real,
        transform_synth=tr_syn,
        data_mode=data_mode,
        few_labels=few_labels,
        label_map=label_map,
        active_classes=active_classes,
        bad_image_log_path=bad_image_log_path,
        synth_label_scope=synth_label_scope,
    )
    val_dataset = RemappedImageFolderDataset(
        val_dir,
        transform=eval_transform(img_size, augmentation_mode),
        label_map=label_map,
        active_classes=active_classes,
    )
    train_loader = DataLoader(
        hybrid_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
    )
    real_loader = DataLoader(
        real_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )
    return train_loader, real_loader, val_loader, hybrid_dataset.classes

