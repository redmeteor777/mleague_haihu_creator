from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "tools"))

from extract_post_meld_hand_candidates import (  # noqa: E402
    extract_post_meld_candidates,
)


@dataclass(frozen=True)
class VideoJob:
    filename: str
    video_key: str
    output_prefix: str


VIDEO_JOBS = (
    VideoJob("2026-07-20 10-46-21.mp4", "2026-07-20_10-46-21", "meld20260720_1046_"),
    VideoJob("2026-07-20 12-01-33.mp4", "2026-07-20_12-01-33", "meld20260720_1201_"),
    VideoJob("2026-07-20 12-48-55.mp4", "2026-07-20_12-48-55", "meld20260720_1248_"),
    VideoJob("2026-07-20 13-46-16.mp4", "2026-07-20_13-46-16", "meld20260720_1346_"),
    VideoJob("2026-07-20 14-43-13.mp4", "2026-07-20_14-43-13", "meld20260720_1443_"),
    VideoJob("2026-07-20 15-09-07.mp4", "2026-07-20_15-09-07", "meld20260720_1509_"),
    VideoJob("2026-07-20 16-01-02.mp4", "2026-07-20_16-01-02", "meld20260720_1601_"),
    VideoJob("2026-07-20 17-17-38.mp4", "2026-07-20_17-17-38", "meld20260720_1717_"),
    VideoJob("2026-07-20 17-46-51.mp4", "2026-07-20_17-46-51", "meld20260720_1746_"),
    VideoJob("2026-07-20 20-16-33.mp4", "2026-07-20_20-16-33", "meld20260720_2016_"),
)


def readable_predictions(output_root: Path) -> dict[str, object] | None:
    path = output_root / "predictions.json"
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def run_batch(
    *,
    video_dir: Path,
    raw_root: Path,
    model_path: Path,
    jobs: tuple[VideoJob, ...] = VIDEO_JOBS,
    extractor: Callable[..., dict[str, object]] = extract_post_meld_candidates,
) -> dict[str, object]:
    if not model_path.is_file():
        raise FileNotFoundError(f"model does not exist: {model_path}")
    results: list[dict[str, object]] = []
    total = len(jobs)
    for index, job in enumerate(jobs, start=1):
        video_path = video_dir / job.filename
        if not video_path.is_file():
            raise FileNotFoundError(f"video does not exist: {video_path}")
        output_root = raw_root / job.video_key
        existing = readable_predictions(output_root)
        if existing is not None:
            print(
                f"[{index}/{total}] SKIP {job.filename}: readable predictions.json",
                flush=True,
            )
            results.append(
                {
                    "videoKey": job.video_key,
                    "filename": job.filename,
                    "outputPrefix": job.output_prefix,
                    "status": "skipped_existing",
                    "predictionPath": (output_root / "predictions.json").resolve().as_posix(),
                    "shotCount": existing.get("shotCount"),
                }
            )
            continue
        if output_root.exists():
            print(
                f"[{index}/{total}] REMOVE incomplete output {output_root}",
                flush=True,
            )
            shutil.rmtree(output_root)
        print(
            f"[{index}/{total}] START {job.filename} prefix={job.output_prefix}",
            flush=True,
        )
        payload = extractor(
            video_path=video_path.resolve(),
            model_path=model_path.resolve(),
            output_root=output_root.resolve(),
            output_prefix=job.output_prefix,
        )
        print(
            f"[{index}/{total}] DONE {job.filename} shots={payload['shotCount']}",
            flush=True,
        )
        results.append(
            {
                "videoKey": job.video_key,
                "filename": job.filename,
                "outputPrefix": job.output_prefix,
                "status": "generated",
                "predictionPath": (output_root / "predictions.json").resolve().as_posix(),
                "shotCount": payload["shotCount"],
            }
        )
    summary: dict[str, object] = {
        "schemaVersion": 1,
        "artifactType": "post_meld_candidate_batch_run",
        "modelPath": model_path.resolve().as_posix(),
        "rawRoot": raw_root.resolve().as_posix(),
        "videoCount": total,
        "generatedCount": sum(value["status"] == "generated" for value in results),
        "skippedCount": sum(value["status"] == "skipped_existing" for value in results),
        "videos": results,
    }
    raw_root.mkdir(parents=True, exist_ok=True)
    (raw_root / "batch_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-dir", type=Path, default=Path(r"D:\OBS\M"))
    parser.add_argument(
        "--model",
        type=Path,
        default=REPOSITORY_ROOT / "tmp/hand_band_classifier/hand_band_classifier.joblib",
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=REPOSITORY_ROOT / "tmp/post_meld_hand_candidates/20260811/_raw",
    )
    args = parser.parse_args()
    summary = run_batch(
        video_dir=args.video_dir.resolve(),
        raw_root=args.raw_root.resolve(),
        model_path=args.model.resolve(),
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
