#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

if __package__ is None or __package__ == "":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from adaptive_syn_dann_framework import train as base_train
from adaptive_syn_dann_framework.dataset import IMAGE_EXTENSIONS, SynRecord
from adaptive_syn_dann_framework.syn_selector import SynSelector
from adaptive_syn_dann_framework.utils.common import ensure_dir, normalize_path, save_json


DEFAULT_NEW_SYNTH_ROOT = os.environ.get("NEW_SYNTH_ROOT", "")
REPLACEMENT_REL_PREFIX = "syn-replacement"


@dataclass
class ClassReplacementConfig:
    enabled: bool = True
    subdirs: List[str] = field(default_factory=list)


@dataclass
class ReplacementOptions:
    new_synth_root: Optional[str] = None
    report_path: Optional[str] = None
    enabled_classes: Set[str] = field(default_factory=set)
    class_configs: Dict[str, ClassReplacementConfig] = field(default_factory=dict)
    rel_prefix: str = REPLACEMENT_REL_PREFIX
    seed: int = 42

    @property
    def enabled(self) -> bool:
        return bool(self.new_synth_root and self.enabled_classes)


def _str_to_bool(text: str) -> bool:
    value = text.strip().lower()
    if value in {"1", "true", "yes", "y", "on", "enable", "enabled"}:
        return True
    if value in {"0", "false", "no", "n", "off", "disable", "disabled"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value, got: {text}")


def _parse_assignment(value: str, option_name: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError(f"{option_name} expects CLASS=VALUE, got: {value}")
    key, raw_value = value.split("=", 1)
    key = key.strip()
    raw_value = raw_value.strip()
    if not key or not raw_value:
        raise argparse.ArgumentTypeError(f"{option_name} expects non-empty CLASS=VALUE, got: {value}")
    return key, raw_value


def _load_json_config(path: Optional[str]) -> Dict:
    if not path:
        return {}
    with open(normalize_path(path), "r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Replacement config must be a JSON object: {path}")
    return payload


def _class_config_from_payload(payload: Dict) -> ClassReplacementConfig:
    raw_subdirs = payload.get("subdirs", payload.get("subdir", []))
    if isinstance(raw_subdirs, str):
        subdirs = [raw_subdirs]
    else:
        subdirs = [str(item) for item in raw_subdirs]
    return ClassReplacementConfig(
        enabled=bool(payload.get("enabled", True)),
        subdirs=[item.strip("/") for item in subdirs if item],
    )


def parse_replacement_args(argv: Optional[Sequence[str]] = None) -> tuple[ReplacementOptions, List[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--replacement-config", default=None)
    parser.add_argument("--new-synth-root", default=None)
    parser.add_argument("--new-syn-report", default=None)
    parser.add_argument("--replace-syn-classes", nargs="*", default=[])
    parser.add_argument("--disable-new-syn-classes", nargs="*", default=[])
    parser.add_argument("--new-syn-class-setting", action="append", default=[])
    parser.add_argument("--new-syn-class-dir", action="append", default=[])
    parser.add_argument("--new-syn-rel-prefix", default=REPLACEMENT_REL_PREFIX)
    parser.add_argument("--new-syn-replacement-seed", type=int, default=None)
    parsed, remaining = parser.parse_known_args(argv)

    payload = _load_json_config(parsed.replacement_config)
    class_configs: Dict[str, ClassReplacementConfig] = {}
    for class_name, class_payload in payload.get("classes", {}).items():
        if isinstance(class_payload, bool):
            class_configs[str(class_name)] = ClassReplacementConfig(enabled=class_payload)
        elif isinstance(class_payload, dict):
            class_configs[str(class_name)] = _class_config_from_payload(class_payload)
        else:
            raise ValueError(f"Unsupported class config for {class_name}: {class_payload!r}")

    enabled_classes = {
        str(item)
        for item in payload.get("replace_syn_classes", payload.get("enabled_classes", []))
    }
    enabled_classes.update(str(item) for item in parsed.replace_syn_classes)
    ## enabled_classes 所有 REPLACE_SYN_CLASSES 

    for item in parsed.new_syn_class_setting:
        class_name, value = _parse_assignment(item, "--new-syn-class-setting")
        config = class_configs.setdefault(class_name, ClassReplacementConfig())
        config.enabled = _str_to_bool(value)
        if config.enabled:
            enabled_classes.add(class_name)
    ## 跳过
    for class_name in parsed.disable_new_syn_classes:
        config = class_configs.setdefault(str(class_name), ClassReplacementConfig())
        config.enabled = False
    ## 跳过
    for item in parsed.new_syn_class_dir:
        class_name, value = _parse_assignment(item, "--new-syn-class-dir")
        config = class_configs.setdefault(class_name, ClassReplacementConfig())
        config.subdirs.append(value.strip("/"))
        enabled_classes.add(class_name)
    ## 跳过
    for class_name, config in class_configs.items():
        if config.enabled and class_name not in parsed.disable_new_syn_classes:
            enabled_classes.add(class_name)
    enabled_classes = {
        class_name
        for class_name in enabled_classes
        if class_configs.get(class_name, ClassReplacementConfig()).enabled
    }  

    new_synth_root = parsed.new_synth_root or payload.get("new_synth_root") or payload.get("root")
    report_path = parsed.new_syn_report or payload.get("report_path")
    seed = parsed.new_syn_replacement_seed
    if seed is None:
        seed = int(payload.get("seed", 42))

    options = ReplacementOptions(
        new_synth_root=normalize_path(new_synth_root) if new_synth_root else None,
        report_path=normalize_path(report_path) if report_path else None,
        enabled_classes=enabled_classes,
        class_configs=class_configs,
        rel_prefix=parsed.new_syn_rel_prefix.strip("/") or REPLACEMENT_REL_PREFIX,
        seed=int(seed),
    )

    return options, remaining


class ReplacementIndex:
    def __init__(self, options: ReplacementOptions, class_to_idx: Dict[str, int]):
        self.options = options
        self.root = Path(normalize_path(options.new_synth_root))
        self.class_to_idx = dict(class_to_idx)
        self.by_class: Dict[str, List[SynRecord]] = {}
        self.path_by_rel: Dict[str, str] = {}
        self.report = self._load_report()
        self.label_dir_to_class = self._build_label_dir_map()
        self.by_class = self._build_records()
        self.path_by_rel = {
            record.rel_path.replace("\\", "/"): record.path
            for records in self.by_class.values()
            for record in records
        }

    def _load_report(self) -> Dict:
        candidates = []
        if self.options.report_path:
            candidates.append(Path(self.options.report_path))
        candidates.append(self.root / "filter_report.json")
        candidates.append(self.root.parent / "filter_report.json")
        for candidate in candidates:
            if candidate.is_file():
                with open(candidate, "r", encoding="utf-8") as f:
                    return json.load(f)
        return {}

    def _build_label_dir_map(self) -> Dict[str, str]:
        per_class = self.report.get("per_class", {})
        mapping = {}
        if isinstance(per_class, dict):
            for label_text, payload in per_class.items():
                if isinstance(payload, dict) and payload.get("class_name"):
                    mapping[str(label_text)] = str(payload["class_name"])
        return mapping

    def _class_from_path(self, path: Path) -> Optional[str]:
        rel_parts = path.relative_to(self.root).parts
        if not rel_parts:
            return None

        explicit_matches = []
        rel_text = path.relative_to(self.root).as_posix()
        for class_name, config in self.options.class_configs.items():
            for subdir in config.subdirs:
                if rel_text == subdir or rel_text.startswith(subdir.rstrip("/") + "/"):
                    explicit_matches.append(class_name)
        if explicit_matches:
            return sorted(explicit_matches, key=len, reverse=True)[0]

        first = rel_parts[0]
        if first in self.class_to_idx:
            return first
        if first in self.label_dir_to_class:
            return self.label_dir_to_class[first]

        name = path.name
        for class_name in sorted(self.class_to_idx, key=len, reverse=True):
            if class_name in name:
                return class_name
        return None

    def _record_for_path(self, path: Path, class_name: str) -> Optional[SynRecord]:
        if class_name not in self.class_to_idx:
            return None
        root_rel = path.relative_to(self.root).as_posix()
        rel_path = f"{self.options.rel_prefix}/{class_name}/{root_rel}"
        return SynRecord(
            path=str(path),
            label=int(self.class_to_idx[class_name]),
            class_name=class_name,
            rel_path=rel_path,
        )

    def _records_from_report(self) -> Dict[str, List[SynRecord]]:
        selected_images = self.report.get("selected_images", [])
        by_class: Dict[str, List[SynRecord]] = defaultdict(list)
        if not isinstance(selected_images, list):
            return {}
        for item in selected_images:
            if not isinstance(item, dict) or not item.get("target"):
                continue
            path = Path(item["target"])
            try:
                path.relative_to(self.root)
            except ValueError:
                continue
            if not path.is_file() or path.suffix not in IMAGE_EXTENSIONS:
                continue
            class_name = str(item.get("class_name") or self._class_from_path(path) or "")
            record = self._record_for_path(path, class_name)
            if record is not None:
                by_class[class_name].append(record)
        return {key: sorted(value, key=lambda item: item.rel_path) for key, value in by_class.items()}

    def _build_records(self) -> Dict[str, List[SynRecord]]:
        by_class = self._records_from_report()
        if by_class:
            return by_class

        scanned: Dict[str, List[SynRecord]] = defaultdict(list)
        if not self.root.is_dir():
            return {}
        for path in sorted(self.root.rglob("*")):
            if not path.is_file() or path.suffix not in IMAGE_EXTENSIONS:
                continue
            class_name = self._class_from_path(path)
            if not class_name:
                continue
            record = self._record_for_path(path, class_name)
            if record is not None:
                scanned[class_name].append(record)
        return {key: sorted(value, key=lambda item: item.rel_path) for key, value in scanned.items()}

    def resolve_replacement_rel_path(self, rel_path: str) -> str:
        rel_path = rel_path.replace("\\", "/")
        if rel_path not in self.path_by_rel:
            raise FileNotFoundError(f"Replacement synthetic path not indexed: {rel_path}")
        return self.path_by_rel[rel_path]


def _safe_link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _unique_destination(class_dir: Path, filename: str) -> Path:
    candidate = class_dir / filename
    if not candidate.exists() and not candidate.is_symlink():
        return candidate
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    index = 1
    while True:
        candidate = class_dir / f"{stem}_{index:04d}{suffix}"
        if not candidate.exists() and not candidate.is_symlink():
            return candidate
        index += 1


def _link_flat_class_records(records: Sequence[SynRecord], class_dir: Path) -> int:
    count = 0
    for record in records:
        src = Path(record.path)
        if not src.is_file():
            continue
        dst = _unique_destination(class_dir, src.name)
        _safe_link_or_copy(src, dst)
        count += 1
    return count


def _link_original_class_dir(src_class_dir: Path, dst_class_dir: Path) -> int:
    count = 0
    if not src_class_dir.is_dir():
        return count
    for src in sorted(src_class_dir.iterdir()):
        if not src.is_file() or src.suffix not in IMAGE_EXTENSIONS:
            continue
        _safe_link_or_copy(src, dst_class_dir / src.name)
        count += 1
    return count


def _class_is_active(class_name: str, class_to_idx: Dict[str, int], allowed_labels: Optional[Set[int]]) -> bool:
    if class_name not in class_to_idx:
        return False
    label = int(class_to_idx[class_name])
    return not allowed_labels or label in allowed_labels


def materialize_replacement_candidate_pool(
    original_synth_root: str,
    output_dir: str,
    replacement_options: ReplacementOptions,
    class_to_idx: Dict[str, int],
    allowed_labels: Optional[Set[int]],
) -> tuple[str, Dict]:
    original_root = Path(normalize_path(original_synth_root))
    pool_root = Path(ensure_dir(os.path.join(output_dir, "syn_replacement_candidates")))
    if pool_root.exists():
        shutil.rmtree(pool_root)
    pool_root.mkdir(parents=True, exist_ok=True)

    replacement_index = ReplacementIndex(replacement_options, class_to_idx)
    enabled_classes = {
        class_name
        for class_name in replacement_options.enabled_classes
        if _class_is_active(class_name, class_to_idx, allowed_labels)
    }
    skipped_classes = sorted(set(replacement_options.enabled_classes) - enabled_classes)
    summary = {
        "enabled": True,
        "mode": "candidate_pool",
        "original_synth_root": str(original_root),
        "new_synth_root": str(replacement_index.root),
        "candidate_pool_root": str(pool_root),
        "enabled_classes": sorted(enabled_classes),
        "skipped_classes": skipped_classes,
        "per_class": {},
    }

    for class_name in sorted(class_to_idx):
        if allowed_labels and int(class_to_idx[class_name]) not in allowed_labels:
            continue
        dst_class_dir = pool_root / class_name
        if class_name in enabled_classes:
            new_records = replacement_index.by_class.get(class_name, [])
            if new_records:
                count = _link_flat_class_records(new_records, dst_class_dir)
                summary["per_class"][class_name] = {
                    "source": "new",
                    "candidate_count": count,
                    "available_new_count": len(new_records),
                    "old_candidates_replaced": True,
                }
                print(f"[SynReplacement] class={class_name} candidate_pool=new count={count}")
                continue

            print(f"[SynReplacement] class={class_name} no new candidates found; keeping old pool")
            summary["per_class"][class_name] = {
                "source": "old_fallback",
                "candidate_count": 0,
                "available_new_count": 0,
                "old_candidates_replaced": False,
            }

        count = _link_original_class_dir(original_root / class_name, dst_class_dir)
        if class_name in enabled_classes:
            summary["per_class"][class_name]["candidate_count"] = count
        else:
            summary["per_class"][class_name] = {
                "source": "old",
                "candidate_count": count,
                "old_candidates_replaced": False,
            }

    save_json(str(pool_root / "candidate_pool_summary.json"), summary)
    return str(pool_root), summary


class SynReplacementSelector(SynSelector):
    def __init__(self, *args, replacement_options: ReplacementOptions, **kwargs):
        self.replacement_options = replacement_options
        self.candidate_pool_summary = {"enabled": False}
        if replacement_options.enabled:
            original_synth_root = kwargs.get("synth_root")
            output_dir = kwargs.get("output_dir")
            class_to_idx = kwargs.get("class_to_idx")
            allowed_labels = kwargs.get("allowed_labels")
            if original_synth_root is None or output_dir is None or class_to_idx is None:
                raise ValueError("Syn replacement requires synth_root, output_dir, and class_to_idx.")
            candidate_pool_root, summary = materialize_replacement_candidate_pool(
                original_synth_root=original_synth_root,
                output_dir=output_dir,
                replacement_options=replacement_options,
                class_to_idx=class_to_idx,
                allowed_labels=allowed_labels,
            )
            kwargs["synth_root"] = candidate_pool_root
            self.candidate_pool_summary = summary
        super().__init__(*args, **kwargs)
        save_json(
            os.path.join(self.history_dir, "candidate_pool_summary.json"),
            self.candidate_pool_summary,
        )


def main() -> None:
    replacement_options, train_argv = parse_replacement_args(sys.argv[1:])
    

    def selector_factory(*args, **kwargs):
        return SynReplacementSelector(
            *args,
            replacement_options=replacement_options,
            **kwargs,
        )

    base_train.SynSelector = selector_factory
    sys.argv = [sys.argv[0], *train_argv]
    base_train.main()


if __name__ == "__main__":
    main()
