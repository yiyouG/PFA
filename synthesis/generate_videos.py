#!/usr/bin/env python3
"""Generate WildFish synthetic videos from reference images and prompts.

This entry keeps only the generation stage needed for supplementary material:
reference image + class + prompt -> Wan2.2 video. It does not extract frames and
it does not filter generated samples.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import logging
import os
import queue
import re
import subprocess
import sys
import threading
from collections import Counter, defaultdict, OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, DefaultDict, Dict, Iterable, List, Optional, Sequence, Tuple

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".ppm"}
PROMPT_SOURCE_PATTERNS = (
    "generated-images_wildfish_mean_need_videos_prompts-*.txt",
    "prompt-*.txt",
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class TrainSample:
    rel_path: str
    label: int
    class_name: str
    abs_path: Path


@dataclass(frozen=True)
class GenerationJob:
    job_id: str
    label: int
    class_name: str
    reference_image_path: Path
    reference_image_stem: str
    prompt_index: int
    prompt: str
    repeat_index: int
    seed: int
    video_path: Path
    last_frame_path: Path


def normalize_species(name: str) -> str:
    return name.strip().replace(" ", "_")


def species_from_filename(filename: str) -> str:
    stem = Path(filename).stem
    prefix, sep, suffix = stem.rpartition("_")
    if sep and suffix.isdigit():
        return prefix
    return stem


def sanitize_filename(value: str, max_len: int = 96) -> str:
    value = re.sub(r"[^0-9A-Za-z._-]+", "_", value.strip())
    value = re.sub(r"_+", "_", value).strip("._")
    return (value or "item")[:max_len]


def deterministic_seed(base_seed: int, *parts: object) -> int:
    raw = "::".join(str(part) for part in parts)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return (int(base_seed) + int(digest[:12], 16)) % (2**31 - 1)


def parse_requested_classes(values: Sequence[str]) -> List[str]:
    requested: List[str] = []
    for value in values:
        for item in value.split(","):
            class_name = normalize_species(item)
            if class_name:
                requested.append(class_name)
    return list(OrderedDict.fromkeys(requested))


def build_filename_index(root: Path) -> Dict[str, Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"real image root not found: {root}")
    index: Dict[str, Path] = {}
    for current_root, _dirs, files in os.walk(root):
        for filename in files:
            if Path(filename).suffix.lower() in IMAGE_EXTENSIONS and filename not in index:
                index[filename] = Path(current_root) / filename
    return index


def read_train_samples(train_txt: Path, image_root: Path) -> Tuple[List[TrainSample], Dict[int, str], Dict[str, int]]:
    if not train_txt.is_file():
        raise FileNotFoundError(f"train.txt not found: {train_txt}")
    filename_index = build_filename_index(image_root)
    rows: List[Tuple[str, int, str]] = []
    names_by_label: DefaultDict[int, Counter[str]] = defaultdict(Counter)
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
            class_name = normalize_species(parts[2]) if len(parts) >= 3 else species_from_filename(rel_path)
            rows.append((rel_path, label, class_name))
            names_by_label[label][class_name] += 1

    id_to_class = {label: counts.most_common(1)[0][0] for label, counts in sorted(names_by_label.items())}
    class_to_id = {class_name: label for label, class_name in id_to_class.items()}
    samples: List[TrainSample] = []
    missing: List[str] = []
    for rel_path, label, fallback_class in rows:
        candidate = Path(rel_path)
        abs_path = candidate if candidate.is_absolute() and candidate.exists() else image_root / rel_path
        if not abs_path.exists():
            abs_path = filename_index.get(Path(rel_path).name)
        if abs_path is None or not abs_path.exists():
            missing.append(rel_path)
            continue
        samples.append(
            TrainSample(
                rel_path=rel_path,
                label=label,
                class_name=id_to_class.get(label, fallback_class),
                abs_path=abs_path,
            )
        )
    if missing:
        raise FileNotFoundError(f"Could not resolve {len(missing)} train images. Examples: {missing[:5]}")
    return samples, id_to_class, class_to_id


def select_fewshot_samples(samples: Sequence[TrainSample], few: int) -> Tuple[List[TrainSample], Dict[int, int]]:
    counts = Counter(sample.label for sample in samples)
    allowed = {label for label, count in counts.items() if count <= int(few)}
    return [sample for sample in samples if sample.label in allowed], dict(counts)


def resolve_requested_labels(
    requested_classes: Sequence[str],
    class_to_id: Dict[str, int],
    allowed_labels: Sequence[int],
    train_counts: Dict[int, int],
    few: int,
) -> List[int]:
    if not requested_classes:
        return list(allowed_labels)
    by_normalized = {normalize_species(class_name).casefold(): class_name for class_name in class_to_id}
    missing: List[str] = []
    over_few: List[str] = []
    selected: List[int] = []
    allowed = set(allowed_labels)
    for requested in requested_classes:
        canonical = by_normalized.get(normalize_species(requested).casefold())
        if canonical is None:
            missing.append(requested)
            continue
        label = int(class_to_id[canonical])
        if label not in allowed:
            over_few.append(f"{canonical}(label={label}, train_count={train_counts.get(label, 0)})")
            continue
        selected.append(label)
    if missing:
        raise ValueError(f"Requested class names were not found in train.txt: {missing}")
    if over_few:
        raise ValueError(f"Requested classes are outside --few {few}: {over_few}. Increase --few if intentional.")
    return list(OrderedDict.fromkeys(selected))


def group_samples_by_label(samples: Sequence[TrainSample]) -> Dict[int, List[TrainSample]]:
    grouped: DefaultDict[int, List[TrainSample]] = defaultdict(list)
    for sample in samples:
        grouped[int(sample.label)].append(sample)
    return {label: grouped[label] for label in sorted(grouped)}


def sort_labels_by_train_count(labels: Iterable[int], train_counts: Dict[int, int]) -> List[int]:
    return sorted((int(label) for label in labels), key=lambda label: (int(train_counts.get(label, 0)), label))


def parse_prompt_file(path: Path) -> Dict[str, List[str]]:
    prompts: Dict[str, List[str]] = {}
    if not path or not path.exists():
        return prompts
    current_class: Optional[str] = None
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                current_class = None
                continue
            normalized_line = normalize_species(line)
            if current_class is None:
                current_class = normalized_line
                prompts.setdefault(current_class, [])
                continue
            prompts.setdefault(current_class, []).append(line)
    return prompts


def prompt_source_files(prompt_source_dir: Optional[Path]) -> List[Path]:
    if prompt_source_dir is None or not prompt_source_dir.exists():
        return []
    files: List[Path] = []
    for pattern in PROMPT_SOURCE_PATTERNS:
        files.extend(sorted(prompt_source_dir.glob(pattern)))
    return [path for path in files if path.is_file()]


def fallback_prompt(class_name: str) -> str:
    species = class_name.replace("_", " ")
    return f"A clear underwater photo of a single {species} fish, natural colors, sharp details."


def load_prompt_map(prompt_file: Path, prompt_source_dir: Optional[Path]) -> Tuple[Dict[str, List[str]], List[Path]]:
    prompt_map: Dict[str, List[str]] = defaultdict(list)
    sources: List[Path] = []
    local_prompts = parse_prompt_file(prompt_file)
    local_classes = {class_name for class_name, prompts in local_prompts.items() if prompts}
    if prompt_file.exists():
        sources.append(prompt_file)
    for class_name, prompts in local_prompts.items():
        for prompt in prompts:
            if prompt and prompt not in prompt_map[class_name]:
                prompt_map[class_name].append(prompt)
    for source in prompt_source_files(prompt_source_dir):
        if source == prompt_file:
            continue
        sources.append(source)
        for class_name, prompts in parse_prompt_file(source).items():
            if class_name in local_classes:
                continue
            for prompt in prompts:
                if prompt and prompt not in prompt_map[class_name]:
                    prompt_map[class_name].append(prompt)
    return dict(prompt_map), sources


def prepare_prompts(
    samples: Sequence[TrainSample],
    id_to_class: Dict[int, str],
    args: argparse.Namespace,
    metadata_dir: Path,
) -> Dict[str, List[str]]:
    prompt_map, sources = load_prompt_map(args.prompt_file, args.prompt_source_dir)
    required_classes = sorted({id_to_class[sample.label] for sample in samples})
    missing = [class_name for class_name in required_classes if not prompt_map.get(class_name)]
    for class_name in missing:
        prompt_map.setdefault(class_name, []).append(fallback_prompt(class_name))
    coverage = {
        "required_classes": len(required_classes),
        "covered_classes": len([name for name in required_classes if prompt_map.get(name)]),
        "missing_classes_filled_with_fallback": missing,
        "prompt_sources": [str(path) for path in sources],
        "prompt_file": str(args.prompt_file),
    }
    (metadata_dir / "prompt_coverage.json").write_text(json.dumps(coverage, indent=2, ensure_ascii=False), encoding="utf-8")
    return {class_name: prompt_map[class_name] for class_name in required_classes}


def ensure_output_dirs(output_dir: Path) -> Dict[str, Path]:
    paths = {
        "videos": output_dir / "generated_videos",
        "last_frames": output_dir / "generated_last_frames",
        "logs": output_dir / "logs",
        "metadata": output_dir / "metadata",
        "prepared": output_dir / "_prepared_images",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def build_generation_jobs(
    samples: Sequence[TrainSample],
    prompt_map: Dict[str, List[str]],
    args: argparse.Namespace,
    paths: Dict[str, Path],
) -> List[GenerationJob]:
    selected_samples = list(samples[:1]) if args.smoke else list(samples)
    jobs: List[GenerationJob] = []
    per_image = max(1, int(args.per_image))
    for sample in selected_samples:
        prompts = prompt_map.get(sample.class_name, [])
        if args.smoke:
            prompts = prompts[:1]
        for prompt_index, prompt in enumerate(prompts):
            for repeat_index in range(per_image):
                seed = deterministic_seed(args.base_seed, sample.label, sample.abs_path.name, prompt_index, repeat_index)
                image_stem = sanitize_filename(sample.abs_path.stem, 80)
                basename = (
                    f"class{sample.label:04d}_{sanitize_filename(sample.class_name, 64)}_"
                    f"{image_stem}_p{prompt_index + 1:03d}_r{repeat_index + 1:03d}_"
                    f"f{args.wan_frame_num:03d}_s{seed}"
                )
                jobs.append(
                    GenerationJob(
                        job_id=basename,
                        label=int(sample.label),
                        class_name=sample.class_name,
                        reference_image_path=sample.abs_path,
                        reference_image_stem=sample.abs_path.stem,
                        prompt_index=int(prompt_index),
                        prompt=prompt,
                        repeat_index=int(repeat_index),
                        seed=int(seed),
                        video_path=paths["videos"] / sample.class_name / f"{basename}.mp4",
                        last_frame_path=paths["last_frames"] / sample.class_name / f"{basename}.jpg",
                    )
                )
    if args.smoke:
        jobs = jobs[:per_image]
    return jobs


def count_existing_videos(video_class_dir: Path) -> int:
    if not video_class_dir.is_dir():
        return 0
    return sum(1 for path in video_class_dir.iterdir() if path.is_file() and path.suffix.lower() == ".mp4" and path.stat().st_size > 0)


def select_jobs_for_cap(class_jobs: Sequence[GenerationJob], max_per_class: Optional[int], paths: Dict[str, Path], overwrite: bool) -> List[GenerationJob]:
    del paths, overwrite
    if not class_jobs:
        return []
    if max_per_class is None:
        return list(class_jobs)
    return list(class_jobs[: int(max_per_class)])


def parse_gpus(value: str) -> List[str]:
    gpus = [part.strip() for part in str(value).split(",") if part.strip()]
    return gpus or ["0"]


def wan_command(job: GenerationJob, args: argparse.Namespace, paths: Dict[str, Path]) -> List[str]:
    cmd = [
        sys.executable,
        str(args.wan_root / "generate.py"),
        "--task",
        "ti2v-5B",
        "--size",
        args.size,
        "--ckpt_dir",
        str(args.wan_ckpt_dir),
        "--image",
        str(job.reference_image_path),
        "--prompt",
        job.prompt,
        "--frame_num",
        str(args.wan_frame_num),
        "--base_seed",
        str(job.seed),
        "--save_file",
        str(job.video_path),
        "--output_root",
        str(paths["videos"]),
        "--prepared_image_root",
        str(paths["prepared"]),
        "--offload_model",
        "True",
        "--convert_model_dtype",
        "--t5_cpu",
    ]
    if args.sample_steps is not None:
        cmd.extend(["--sample_steps", str(args.sample_steps)])
    return cmd


def job_to_json(job: GenerationJob, status: str = "pending", result: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    item = asdict(job)
    for key in ("reference_image_path", "video_path", "last_frame_path"):
        item[key] = str(item[key])
    item["status"] = status
    if result:
        item["result"] = result
    return item


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_job(job: GenerationJob, gpu_id: str, args: argparse.Namespace, paths: Dict[str, Path]) -> Dict[str, Any]:
    job.video_path.parent.mkdir(parents=True, exist_ok=True)
    if job.video_path.exists() and job.video_path.stat().st_size > 0 and not args.overwrite:
        return {"job_id": job.job_id, "status": "skipped_video_exists", "gpu": gpu_id, "video_path": str(job.video_path)}

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    cmd = wan_command(job, args, paths)
    logging.info("GPU %s generating %s", gpu_id, job.job_id)
    proc = subprocess.run(
        cmd,
        cwd=str(args.wan_root),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    log_file = paths["logs"] / f"{job.job_id}.log"
    log_file.write_text(proc.stdout or "", encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        return {
            "job_id": job.job_id,
            "status": "failed_generate",
            "gpu": gpu_id,
            "returncode": proc.returncode,
            "log_file": str(log_file),
        }
    if not job.video_path.exists() or job.video_path.stat().st_size <= 0:
        return {"job_id": job.job_id, "status": "failed_missing_video", "gpu": gpu_id, "log_file": str(log_file)}
    return {"job_id": job.job_id, "status": "ok", "gpu": gpu_id, "video_path": str(job.video_path), "log_file": str(log_file)}


def worker_loop(
    gpu_id: str,
    jobs_queue: "queue.Queue[GenerationJob]",
    args: argparse.Namespace,
    paths: Dict[str, Path],
    results: List[Dict[str, Any]],
    lock: threading.Lock,
) -> None:
    while True:
        try:
            job = jobs_queue.get_nowait()
        except queue.Empty:
            return
        try:
            result = run_job(job, gpu_id, args, paths)
        except Exception as exc:  # noqa: BLE001
            result = {"job_id": job.job_id, "status": "failed_unhandled", "gpu": gpu_id, "error": str(exc)}
        finally:
            jobs_queue.task_done()
        with lock:
            results.append(result)


def run_generation(jobs: Sequence[GenerationJob], args: argparse.Namespace, paths: Dict[str, Path]) -> List[Dict[str, Any]]:
    if args.dry_run:
        return [{"job_id": job.job_id, "status": "dry_run", "video_path": str(job.video_path)} for job in jobs]
    gpus = parse_gpus(args.gpus)
    jobs_queue: "queue.Queue[GenerationJob]" = queue.Queue()
    for job in jobs:
        jobs_queue.put(job)
    results: List[Dict[str, Any]] = []
    lock = threading.Lock()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as executor:
        futures = [executor.submit(worker_loop, gpu, jobs_queue, args, paths, results, lock) for gpu in gpus]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    return sorted(results, key=lambda item: str(item.get("job_id", "")))


def setup_logging(output_dir: Path, level: str) -> None:
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, level),
        format="[%(asctime)s] %(levelname)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_dir / "generate_videos.log", encoding="utf-8")],
        force=True,
    )


def validate_paths(args: argparse.Namespace) -> None:
    if args.wan_frame_num < 1 or (args.wan_frame_num - 1) % 4 != 0:
        raise ValueError("--wan-frame-num should follow Wan's 4n+1 rule, e.g. 1, 5, 9, 17, 121.")
    required = {
        "Wan root": args.wan_root,
        "Wan generate.py": args.wan_root / "generate.py",
        "Wan checkpoint": args.wan_ckpt_dir,
        "train.txt": args.train_txt,
        "real image root": args.real_image_root,
    }
    for name, path in required.items():
        if not path.exists():
            raise FileNotFoundError(f"{name} not found: {path}")
    if args.max_per_class is not None and int(args.max_per_class) < 1:
        raise ValueError("--max-per-class must be >= 1 when provided.")


def write_class_processing_order(path: Path, labels: Sequence[int], id_to_class: Dict[int, str], train_counts: Dict[int, int]) -> None:
    write_json(
        path,
        [
            {"label": int(label), "class_name": id_to_class[label], "train_count": int(train_counts.get(label, 0))}
            for label in labels
        ],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate WildFish videos from reference images and prompts.")
    parser.add_argument("--train-txt", type=Path, required=True)
    parser.add_argument("--real-image-root", type=Path, required=True)
    parser.add_argument("--wan-root", type=Path, required=True)
    parser.add_argument("--wan-ckpt-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "synthesis" / "wildfish")
    parser.add_argument("--prompt-file", type=Path, default=PROJECT_ROOT / "prompts" / "wildfish_fewshot_prompts.txt")
    parser.add_argument("--prompt-source-dir", type=Path, default=None)
    parser.add_argument("--few", type=int, default=23, help="Generate for classes with train count <= this value.")
    parser.add_argument("--classes", nargs="+", default=[], help="Optional class names to process; values may be comma-separated.")
    parser.add_argument("--per-image", type=int, default=1)
    parser.add_argument("--max-per-class", type=int, default=None, help="Optional cap on videos per class for resumable runs.")
    parser.add_argument("--smoke", action="store_true", help="Run only one reference image and one prompt.")
    parser.add_argument("--gpus", default="0", help="Comma-separated GPU ids for independent worker processes.")
    parser.add_argument("--size", default="1280*704")
    parser.add_argument("--wan-frame-num", type=int, default=17)
    parser.add_argument("--sample-steps", type=int, default=None)
    parser.add_argument("--base-seed", type=int, default=20260624)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    args.train_txt = args.train_txt.resolve()
    args.real_image_root = args.real_image_root.resolve()
    args.wan_root = args.wan_root.resolve()
    args.wan_ckpt_dir = args.wan_ckpt_dir.resolve()
    args.prompt_file = args.prompt_file.resolve()
    if args.prompt_source_dir is None:
        args.prompt_source_dir = args.wan_root
    else:
        args.prompt_source_dir = args.prompt_source_dir.resolve()
    return args


def main() -> int:
    args = parse_args()
    paths = ensure_output_dirs(args.output_dir)
    setup_logging(args.output_dir, args.log_level)
    validate_paths(args)

    requested_classes = parse_requested_classes(args.classes)
    train_samples, id_to_class, class_to_id = read_train_samples(args.train_txt, args.real_image_root)
    few_samples, train_counts = select_fewshot_samples(train_samples, args.few)
    if not few_samples:
        raise RuntimeError(f"No classes found with train count <= {args.few}")
    if args.smoke and not requested_classes:
        few_samples = few_samples[:1]

    grouped_samples = group_samples_by_label(few_samples)
    fewshot_labels = sort_labels_by_train_count(grouped_samples.keys(), train_counts)
    allowed_labels = resolve_requested_labels(requested_classes, class_to_id, fewshot_labels, train_counts, args.few)
    if not allowed_labels:
        raise RuntimeError("No classes selected for processing.")

    ordered_samples = [sample for label in allowed_labels for sample in grouped_samples[label]]
    write_class_processing_order(paths["metadata"] / "class_processing_order.json", allowed_labels, id_to_class, train_counts)
    prompt_map = prepare_prompts(ordered_samples, id_to_class, args, paths["metadata"])

    all_jobs = build_generation_jobs(ordered_samples, prompt_map, args, paths)
    grouped_jobs: DefaultDict[int, List[GenerationJob]] = defaultdict(list)
    for job in all_jobs:
        grouped_jobs[int(job.label)].append(job)

    scheduled_jobs: List[GenerationJob] = []
    not_scheduled: List[GenerationJob] = []
    for label in allowed_labels:
        class_jobs = grouped_jobs[label]
        selected = select_jobs_for_cap(class_jobs, args.max_per_class, paths, args.overwrite)
        selected_ids = {job.job_id for job in selected}
        scheduled_jobs.extend(selected)
        not_scheduled.extend(job for job in class_jobs if job.job_id not in selected_ids)

    write_json(paths["metadata"] / "all_candidate_generation_jobs.json", [job_to_json(job, "candidate") for job in all_jobs])
    write_json(paths["metadata"] / "generation_jobs.json", [job_to_json(job, "scheduled") for job in scheduled_jobs])
    write_json(paths["metadata"] / "not_scheduled_generation_jobs.json", [job_to_json(job, "not_scheduled_cap_or_existing") for job in not_scheduled])
    logging.info("Prepared %s candidate jobs; scheduled %s jobs.", len(all_jobs), len(scheduled_jobs))

    results = run_generation(scheduled_jobs, args, paths)
    write_json(paths["metadata"] / "generation_results.json", results)
    result_by_id = {str(item.get("job_id")): item for item in results}
    correspondence = [
        job_to_json(job, status=str(result_by_id.get(job.job_id, {}).get("status", "not_run")), result=result_by_id.get(job.job_id))
        for job in scheduled_jobs
    ]
    write_jsonl(paths["metadata"] / "correspondence_manifest.jsonl", correspondence)
    write_json(paths["metadata"] / "correspondence_manifest.json", correspondence)

    status_counts = Counter(str(item.get("status", "unknown")) for item in results)
    summary = {
        "output_dir": str(args.output_dir),
        "num_candidate_jobs": len(all_jobs),
        "num_scheduled_jobs": len(scheduled_jobs),
        "status_counts": dict(status_counts),
        "jobs_manifest": str(paths["metadata"] / "generation_jobs.json"),
        "correspondence_manifest": str(paths["metadata"] / "correspondence_manifest.jsonl"),
    }
    write_json(paths["metadata"] / "generation_summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 1 if any(str(item.get("status", "")).startswith("failed") for item in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
