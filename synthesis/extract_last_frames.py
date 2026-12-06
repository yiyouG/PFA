#!/usr/bin/env python3
"""Extract the final frame from generated videos into class-name folders."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_manifest(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"jobs manifest not found: {path}")
    if path.suffix.lower() == ".jsonl":
        rows: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError(f"Invalid JSONL item at {path}:{line_no}")
                rows.append(item)
        return rows
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"jobs manifest must contain a list: {path}")
    return [dict(item) for item in payload]


def extract_last_frame(video_path: Path, image_path: Path, jpeg_quality: int) -> None:
    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) is required to extract frames.")
    image_path.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    frame = None
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if frame_count > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_count - 1))
        ok, candidate = cap.read()
        if ok:
            frame = candidate

    if frame is None:
        cap.release()
        cap = cv2.VideoCapture(str(video_path))
        while True:
            ok, candidate = cap.read()
            if not ok:
                break
            frame = candidate
    cap.release()

    if frame is None:
        raise RuntimeError(f"No readable frame in: {video_path}")
    ok = cv2.imwrite(str(image_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        raise RuntimeError(f"Failed to write: {image_path}")


def output_path_for_job(job: Dict[str, Any], output_root: Path) -> Path:
    class_name = str(job.get("class_name") or "unknown_class")
    last_frame_path = job.get("last_frame_path")
    if last_frame_path:
        filename = Path(str(last_frame_path)).name
    else:
        filename = Path(str(job.get("video_path", job.get("job_id", "frame")))).with_suffix(".jpg").name
    return output_root / class_name / filename


def row_for_job(job: Dict[str, Any], image_path: Path, status: str, error: str = "") -> Dict[str, Any]:
    return {
        "job_id": job.get("job_id"),
        "label": job.get("label"),
        "class_name": job.get("class_name"),
        "reference_image_path": job.get("reference_image_path"),
        "prompt_index": job.get("prompt_index"),
        "prompt": job.get("prompt"),
        "repeat_index": job.get("repeat_index"),
        "seed": job.get("seed"),
        "video_path": job.get("video_path"),
        "last_frame_path": str(image_path),
        "status": status,
        "error": error,
    }


def write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "job_id", "label", "class_name", "reference_image_path", "prompt_index", "prompt",
        "repeat_index", "seed", "video_path", "last_frame_path", "status", "error",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract final video frames as class-folder synthetic training images.")
    parser.add_argument("--jobs-manifest", type=Path, default=PROJECT_ROOT / "outputs" / "synthesis" / "wildfish" / "metadata" / "generation_jobs.json")
    parser.add_argument("--output-root", type=Path, default=None, help="Defaults to <jobs output>/generated_last_frames when inferable.")
    parser.add_argument("--metadata-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def infer_output_root(args: argparse.Namespace) -> Path:
    if args.output_root is not None:
        return args.output_root.resolve()
    # generation manifest lives at <output>/metadata/generation_jobs.json.
    if args.jobs_manifest.parent.name == "metadata":
        return (args.jobs_manifest.parent.parent / "generated_last_frames").resolve()
    return (args.jobs_manifest.parent / "generated_last_frames").resolve()


def main() -> int:
    args = parse_args()
    args.jobs_manifest = args.jobs_manifest.resolve()
    output_root = infer_output_root(args)
    metadata_dir = (args.metadata_dir.resolve() if args.metadata_dir else (args.jobs_manifest.parent if args.jobs_manifest.parent.name == "metadata" else output_root.parent / "metadata"))
    rows = load_manifest(args.jobs_manifest)
    if cv2 is None and not args.dry_run:
        print("ERROR: cv2 unavailable. Install opencv-python or activate the Wan environment.", file=sys.stderr)
        return 1

    output_root.mkdir(parents=True, exist_ok=True)
    manifest_rows: List[Dict[str, Any]] = []
    for job in rows:
        video_path = Path(str(job.get("video_path", ""))).expanduser()
        image_path = output_path_for_job(job, output_root)
        if args.dry_run:
            manifest_rows.append(row_for_job(job, image_path, "dry_run"))
            print(f"DRY {video_path} -> {image_path}")
            continue
        if not video_path.is_file() or video_path.stat().st_size <= 0:
            manifest_rows.append(row_for_job(job, image_path, "failed", f"missing or empty video: {video_path}"))
            continue
        if image_path.exists() and image_path.stat().st_size > 0 and not args.overwrite:
            manifest_rows.append(row_for_job(job, image_path, "skipped_existing"))
            continue
        try:
            extract_last_frame(video_path, image_path, args.jpeg_quality)
            manifest_rows.append(row_for_job(job, image_path, "extracted"))
            print(f"OK {video_path} -> {image_path}")
        except Exception as exc:  # noqa: BLE001
            manifest_rows.append(row_for_job(job, image_path, "failed", str(exc)))
            print(f"FAIL {video_path}: {exc}", file=sys.stderr)

    jsonl_path = metadata_dir / "last_frame_manifest.jsonl"
    csv_path = metadata_dir / "last_frame_manifest.csv"
    write_jsonl(jsonl_path, manifest_rows)
    write_csv(csv_path, manifest_rows)

    counts: Dict[str, int] = {}
    for row in manifest_rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    summary = {
        "jobs_manifest": str(args.jobs_manifest),
        "output_root": str(output_root),
        "metadata_dir": str(metadata_dir),
        "status_counts": counts,
        "last_frame_manifest_jsonl": str(jsonl_path),
        "last_frame_manifest_csv": str(csv_path),
    }
    (metadata_dir / "last_frame_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 1 if counts.get("failed", 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
