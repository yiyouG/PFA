#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".ppm",
    ".JPG", ".JPEG", ".PNG", ".BMP", ".WEBP", ".PPM",
}


def species_from_filename(filename: str) -> str:
    stem = Path(filename).stem
    prefix, sep, suffix = stem.rpartition("_")
    if sep and suffix.isdigit():
        return prefix
    return stem


def count_imagefolder(train_dir: Path) -> Dict[str, int]:
    if not train_dir.is_dir():
        raise FileNotFoundError(f"ImageFolder train_dir not found: {train_dir}")
    counts: Dict[str, int] = {}
    for class_dir in sorted(path for path in train_dir.iterdir() if path.is_dir()):
        counts[class_dir.name] = sum(
            1
            for image_path in class_dir.rglob("*")
            if image_path.is_file() and image_path.suffix in IMAGE_EXTENSIONS
        )
    if not counts:
        raise ValueError(f"No class directories found under: {train_dir}")
    return counts


def count_wildfish_train_txt(train_txt: Path) -> Dict[str, int]:
    if not train_txt.is_file():
        raise FileNotFoundError(f"WildFish train.txt not found: {train_txt}")
    label_names: Dict[int, Counter[str]] = defaultdict(Counter)
    label_counts: Counter[int] = Counter()
    with train_txt.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                raise ValueError(f"Invalid train.txt line {line_no}: {line!r}")
            rel_path = parts[0]
            label = int(parts[1])
            class_name = parts[2] if len(parts) >= 3 else species_from_filename(rel_path)
            label_counts[label] += 1
            label_names[label][class_name] += 1
    counts: Dict[str, int] = {}
    for label, count in sorted(label_counts.items()):
        class_name = label_names[label].most_common(1)[0][0]
        counts[class_name] = int(count)
    if not counts:
        raise ValueError(f"No samples found in: {train_txt}")
    return counts


def assign_group(count: int, few_threshold: int, many_threshold: int) -> str:
    if count <= few_threshold:
        return "few"
    if count > many_threshold:
        return "many"
    return "medium"


def summarize_groups(counts: Dict[str, int], few_threshold: int, many_threshold: int) -> Tuple[Counter[str], Dict[str, List[Tuple[str, int]]]]:
    totals: Counter[str] = Counter()
    grouped: Dict[str, List[Tuple[str, int]]] = {"many": [], "medium": [], "few": []}
    for class_name, count in sorted(counts.items()):
        group = assign_group(int(count), few_threshold, many_threshold)
        totals[group] += 1
        grouped[group].append((class_name, int(count)))
    return totals, grouped


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify long-tail shot-group class counts.")
    parser.add_argument("--dataset-name", required=True, help="Label printed in reports, e.g. aqu20 or wildfish.")
    parser.add_argument("--train-dir", type=Path, default=None, help="ImageFolder train directory.")
    parser.add_argument("--train-txt", type=Path, default=None, help="WildFish train.txt annotation file.")
    parser.add_argument("--few-shot-threshold", type=int, required=True)
    parser.add_argument("--many-shot-threshold", type=int, required=True)
    parser.add_argument("--expect-many", type=int, default=None)
    parser.add_argument("--expect-medium", type=int, default=None)
    parser.add_argument("--expect-few", type=int, default=None)
    parser.add_argument("--write-json", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if bool(args.train_dir) == bool(args.train_txt):
        raise SystemExit("Provide exactly one of --train-dir or --train-txt.")

    counts = count_imagefolder(args.train_dir) if args.train_dir else count_wildfish_train_txt(args.train_txt)
    totals, grouped = summarize_groups(counts, args.few_shot_threshold, args.many_shot_threshold)
    payload = {
        "dataset_name": args.dataset_name,
        "num_classes": len(counts),
        "few_shot_threshold": int(args.few_shot_threshold),
        "many_shot_threshold": int(args.many_shot_threshold),
        "group_semantics": {
            "few": "count <= few_shot_threshold",
            "medium": "few_shot_threshold < count <= many_shot_threshold",
            "many": "count > many_shot_threshold",
        },
        "classes_per_group": {key: int(totals.get(key, 0)) for key in ("many", "medium", "few")},
        "groups": {
            key: [{"class_name": name, "train_count": count} for name, count in grouped[key]]
            for key in ("many", "medium", "few")
        },
    }

    print(json.dumps(payload["classes_per_group"], ensure_ascii=False))
    if args.write_json:
        args.write_json.parent.mkdir(parents=True, exist_ok=True)
        args.write_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[saved] {args.write_json}")

    expected = {
        "many": args.expect_many,
        "medium": args.expect_medium,
        "few": args.expect_few,
    }
    mismatches = [
        f"{group}: expected {expected[group]}, got {totals.get(group, 0)}"
        for group in ("many", "medium", "few")
        if expected[group] is not None and int(totals.get(group, 0)) != int(expected[group])
    ]
    if mismatches:
        print("ERROR: shot-group verification failed", file=sys.stderr)
        for item in mismatches:
            print(f"  {item}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
