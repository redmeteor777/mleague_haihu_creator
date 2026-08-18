"""Extraction-only, meld-independent full-video scan for hand-band candidates.

This tool extracts raw (unclassified) hand-row candidate snapshots from a
video by uniformly sampling the whole runtime at ``FULL_SCAN_FPS``, unlike
``extract_post_meld_hand_candidates.py`` which only scans windows around
detected meld overlays. It performs no classification: candidate images are
saved as-is for a later, separate classification/review step.

For videos that already have a prior meld-anchored extraction run
(``extract_post_meld_hand_candidates.py`` / ``batch_extract_post_meld_candidates.py``),
this tool skips the time windows that run already covered (so it does not
regenerate near-duplicate candidates for those windows) and additionally
refuses to write a candidate whose SHA-256 matches an already-extracted
output image from that prior run.

Output follows the existing ``tmp/post_meld_hand_candidates/`` convention
(date-named batch-run folder, e.g. ``20260810``/``20260811``, each holding one
subfolder per video keyed by ``<date>_<time>``, with a ``predictions.json``
manifest and ``hand-shot-NNNN.jpg`` candidate images per video) rather than a
new directory of its own. Unlike the existing meld-anchored tools it performs
no classification, so there are no per-band subfolders.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from mleague_haihu_creator.round_observation import (  # noqa: E402
    observe_hand_frame,
    segment_hand_shots,
)


FULL_SCAN_FPS = 1.0
FRAME_WIDTH = 480
OBSERVATION_MINIMUM_SCORE = 20.0
DEFAULT_VIDEO_DIR = Path(r"D:\OBS\M")
DEFAULT_PRIOR_EXTRACTION_SEARCH_ROOT = REPOSITORY_ROOT / "tmp" / "post_meld_hand_candidates"
# Dated run-root, matching the existing precedent under
# tmp/post_meld_hand_candidates/ (20260810/, 20260811/, 20260811_catalog16/):
# one folder per batch invocation, named by date only.
DEFAULT_RUN_DATE = "20260816"
DEFAULT_OUTPUT_ROOT = DEFAULT_PRIOR_EXTRACTION_SEARCH_ROOT / DEFAULT_RUN_DATE
DEFAULT_RUN_STATE_PATH = DEFAULT_OUTPUT_ROOT / "full_scan_run_state.json"
ARTIFACT_TYPE = "hand_band_full_scan_candidates"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _run(command: list[str], failure: str) -> None:
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(f"{failure}: {completed.stderr.strip()}")


def video_duration_seconds(video_path: Path) -> float:
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {completed.stderr.strip()}")
    try:
        duration = float(completed.stdout.strip())
    except ValueError as exc:
        raise RuntimeError("ffprobe returned an invalid duration") from exc
    if duration <= 0:
        raise RuntimeError("video duration must be positive")
    return duration


def _extract_full_scan(video_path: Path, output_dir: Path) -> tuple[Path, ...]:
    output_dir.mkdir(parents=True, exist_ok=False)
    _run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-vf",
            f"fps={FULL_SCAN_FPS:g},scale={FRAME_WIDTH}:-2",
            "-q:v",
            "3",
            str(output_dir / "frame_%06d.jpg"),
        ],
        "1fps full scan extraction failed",
    )
    paths = tuple(sorted(output_dir.glob("frame_*.jpg")))
    if not paths:
        raise RuntimeError("1fps full scan produced no frames")
    return paths


def merge_windows(windows: list[tuple[float, float]]) -> list[tuple[float, float]]:
    ordered = sorted((float(start), float(end)) for start, end in windows if end > start)
    merged: list[tuple[float, float]] = []
    for start, end in ordered:
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
            continue
        merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return merged


def timestamp_in_windows(timestamp: float, windows: list[tuple[float, float]]) -> bool:
    return any(start <= timestamp < end for start, end in windows)


@dataclass(frozen=True)
class PriorExtraction:
    """What an earlier meld-anchored run already covers for one video."""

    matched_manifest_paths: tuple[str, ...]
    skip_windows: tuple[tuple[float, float], ...]
    existing_output_hashes: frozenset[str]


def _iter_prior_manifests(search_root: Path):
    if not search_root.is_dir():
        return
    yield from search_root.glob("*/predictions.json")
    yield from search_root.glob("*/_raw/*/predictions.json")


def find_prior_meld_extraction(
    video_path: Path,
    *,
    search_root: Path = DEFAULT_PRIOR_EXTRACTION_SEARCH_ROOT,
) -> PriorExtraction:
    """Find prior ``extract_post_meld_hand_candidates`` runs for this video.

    Matches by the source video's resolved absolute path (case-insensitive),
    not by directory naming convention, so it is robust to ad hoc runs whose
    output directory does not follow the ``<date>_<time>`` naming pattern.
    """
    resolved_target = str(video_path.resolve()).lower()
    matched_paths: list[str] = []
    windows: list[tuple[float, float]] = []
    hashes: set[str] = set()
    for manifest_path in _iter_prior_manifests(search_root):
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if payload.get("artifactType") == ARTIFACT_TYPE:
            # Do not treat this tool's own prior output as a meld-anchored
            # extraction to skip-window against; that would just mean each
            # re-run silently shrinks its own coverage for no reason.
            continue
        source_video = payload.get("sourceVideo")
        if not isinstance(source_video, dict):
            continue
        source_path = source_video.get("path")
        if not isinstance(source_path, str):
            continue
        if str(Path(source_path).resolve()).lower() != resolved_target:
            continue
        matched_paths.append(manifest_path.resolve().as_posix())
        for window in payload.get("meldWindows", []):
            try:
                start = float(window["startSeconds"])
                end = float(window["endSeconds"])
            except (KeyError, TypeError, ValueError):
                continue
            windows.append((start, end))
        for record in payload.get("records", []):
            output_image = record.get("outputImage")
            if not isinstance(output_image, str):
                continue
            image_path = Path(output_image)
            if image_path.is_file():
                hashes.add(_sha256_file(image_path))
    return PriorExtraction(
        matched_manifest_paths=tuple(matched_paths),
        skip_windows=tuple(merge_windows(windows)),
        existing_output_hashes=frozenset(hashes),
    )


def full_scan_video(
    *,
    video_path: Path,
    output_root: Path,
    prior: PriorExtraction | None = None,
) -> dict[str, object]:
    if not video_path.is_file():
        raise FileNotFoundError(f"video does not exist: {video_path}")
    if output_root.exists():
        raise FileExistsError(f"output already exists: {output_root}")
    prior = prior or PriorExtraction((), (), frozenset())
    duration = video_duration_seconds(video_path)

    with TemporaryDirectory(prefix="hand_band_full_scan_", dir=REPOSITORY_ROOT / "tmp") as temp:
        frame_paths = _extract_full_scan(video_path, Path(temp) / "frames")

        observations = []
        frames_skipped_by_prior_window = 0
        for frame_index, path in enumerate(frame_paths):
            timestamp = frame_index / FULL_SCAN_FPS
            if timestamp_in_windows(timestamp, list(prior.skip_windows)):
                frames_skipped_by_prior_window += 1
                continue
            observation = observe_hand_frame(
                path,
                frame_index=frame_index,
                timestamp_seconds=timestamp,
                minimum_score=OBSERVATION_MINIMUM_SCORE,
            )
            if observation is not None:
                observations.append(observation)
        shots = segment_hand_shots(observations)

        output_root.mkdir(parents=True)
        records: list[dict[str, object]] = []
        shots_skipped_as_duplicate = 0
        for shot_index, shot in enumerate(shots, start=1):
            representative = shot.recognition_frames[0]
            image_bytes = representative.image_path.read_bytes()
            output_hash = _sha256_bytes(image_bytes)
            if output_hash in prior.existing_output_hashes:
                shots_skipped_as_duplicate += 1
                continue
            output_name = f"hand-shot-{shot_index:04d}.jpg"
            output_image = output_root / output_name
            shutil.copy2(representative.image_path, output_image)
            records.append(
                {
                    "shotId": f"hand-shot-{shot_index:04d}",
                    "startSeconds": round(shot.start_seconds, 6),
                    "endSeconds": round(shot.end_seconds, 6),
                    "representativeSourceFrame": representative.image_path.name,
                    "representativePolicy": "first_recognition_frame",
                    "outputImage": output_image.resolve().as_posix(),
                    "outputSha256": output_hash,
                }
            )

    payload: dict[str, object] = {
        "schemaVersion": 1,
        "artifactType": ARTIFACT_TYPE,
        "classified": False,
        "manualLabelsUsed": False,
        "automaticEvaluationEligible": False,
        "goalDecisionEligible": False,
        "sourceVideo": {
            "path": video_path.resolve().as_posix(),
            "sizeBytes": video_path.stat().st_size,
            "durationSeconds": round(duration, 6),
        },
        "sampling": {
            "fullScanFps": FULL_SCAN_FPS,
            "frameWidth": FRAME_WIDTH,
            "minimumHandScore": OBSERVATION_MINIMUM_SCORE,
            "representativePolicy": "first_recognition_frame",
        },
        "priorMeldExtraction": {
            "matchedManifestPaths": list(prior.matched_manifest_paths),
            "skipWindows": [list(window) for window in prior.skip_windows],
            "existingOutputHashCount": len(prior.existing_output_hashes),
        },
        "framesScanned": len(frame_paths),
        "framesSkippedByPriorWindow": frames_skipped_by_prior_window,
        "framesRejectedByScoreGate": (
            len(frame_paths) - frames_skipped_by_prior_window - len(observations)
        ),
        "shotCount": len(records),
        "shotsSkippedAsDuplicate": shots_skipped_as_duplicate,
        "records": records,
        "limitations": [
            "no classification was performed; every record is an unlabeled candidate",
            "duplicate suppression against prior meld-anchored runs is best-effort "
            "(time-window skip is primary; SHA-256 match is a safety net that will "
            "not catch near-duplicate frames sampled at a different fps)",
        ],
    }
    manifest_path = output_root / "predictions.json"
    manifest_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return payload


# --- Batch driver: dynamic discovery + resumable run-state ledger ---------


def _video_key(video_path: Path) -> str:
    return video_path.stem.replace(" ", "_").replace(":", "-")


def load_run_state(run_state_path: Path) -> dict[str, object]:
    if not run_state_path.is_file():
        return {"schemaVersion": 1, "artifactType": "hand_band_full_scan_run_state", "videos": {}}
    try:
        state = json.loads(run_state_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {"schemaVersion": 1, "artifactType": "hand_band_full_scan_run_state", "videos": {}}
    if not isinstance(state, dict) or not isinstance(state.get("videos"), dict):
        return {"schemaVersion": 1, "artifactType": "hand_band_full_scan_run_state", "videos": {}}
    return state


def save_run_state(run_state_path: Path, state: dict[str, object]) -> None:
    run_state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = run_state_path.with_suffix(".json.tmp")
    tmp_path.write_text(
        json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    tmp_path.replace(run_state_path)


def run_batch(
    *,
    video_dir: Path,
    output_root: Path,
    run_state_path: Path,
    prior_search_root: Path = DEFAULT_PRIOR_EXTRACTION_SEARCH_ROOT,
    limit: int | None = None,
    only: str | None = None,
    scanner: Callable[..., dict[str, object]] = full_scan_video,
    prior_finder: Callable[..., "PriorExtraction"] = find_prior_meld_extraction,
) -> dict[str, object]:
    state = load_run_state(run_state_path)
    videos_state: dict[str, object] = state["videos"]  # type: ignore[assignment]

    all_videos = sorted(video_dir.glob("*.mp4"))
    if only is not None:
        all_videos = [path for path in all_videos if path.name == only]
        if not all_videos:
            raise FileNotFoundError(f"--only did not match any video in {video_dir}: {only}")

    pending = [
        path
        for path in all_videos
        if videos_state.get(path.name, {}).get("status") != "completed"
    ]
    if limit is not None:
        pending = pending[:limit]

    processed: list[dict[str, object]] = []
    for video_path in pending:
        key = _video_key(video_path)
        video_output_root = output_root / key
        started_at = time.time()
        videos_state[video_path.name] = {
            "status": "in_progress",
            "startedAt": started_at,
        }
        save_run_state(run_state_path, state)
        try:
            prior = prior_finder(video_path, search_root=prior_search_root)
            if video_output_root.exists():
                shutil.rmtree(video_output_root)
            payload = scanner(
                video_path=video_path,
                output_root=video_output_root,
                prior=prior,
            )
            finished_at = time.time()
            videos_state[video_path.name] = {
                "status": "completed",
                "startedAt": started_at,
                "finishedAt": finished_at,
                "elapsedSeconds": round(finished_at - started_at, 3),
                "outputDir": video_output_root.resolve().as_posix(),
                "dedupMode": bool(prior.matched_manifest_paths),
                "shotCount": payload["shotCount"],
                "shotsSkippedAsDuplicate": payload["shotsSkippedAsDuplicate"],
                "framesScanned": payload["framesScanned"],
            }
            processed.append({"video": video_path.name, "status": "completed", **videos_state[video_path.name]})
        except Exception as exc:  # noqa: BLE001 - continue the batch on any failure
            finished_at = time.time()
            videos_state[video_path.name] = {
                "status": "failed",
                "startedAt": started_at,
                "finishedAt": finished_at,
                "elapsedSeconds": round(finished_at - started_at, 3),
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
            processed.append({"video": video_path.name, "status": "failed", "error": str(exc)})
        save_run_state(run_state_path, state)

    return {
        "totalVideosFound": len(all_videos),
        "pendingAtStart": len(pending),
        "processedThisRun": len(processed),
        "results": processed,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-dir", type=Path, default=DEFAULT_VIDEO_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-state", type=Path, default=DEFAULT_RUN_STATE_PATH)
    parser.add_argument(
        "--prior-search-root", type=Path, default=DEFAULT_PRIOR_EXTRACTION_SEARCH_ROOT
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--only", default=None, help="process only this video filename")
    args = parser.parse_args()
    summary = run_batch(
        video_dir=args.video_dir,
        output_root=args.output_root.resolve(),
        run_state_path=args.run_state.resolve(),
        prior_search_root=args.prior_search_root,
        limit=args.limit,
        only=args.only,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
