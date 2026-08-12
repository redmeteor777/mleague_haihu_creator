from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterable

import joblib


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))
sys.path.insert(0, str(REPOSITORY_ROOT / "tools"))

from mleague_haihu_creator.meld_overlay import (  # noqa: E402
    scan_meld_inset_directory,
)
from mleague_haihu_creator.round_observation import (  # noqa: E402
    observe_hand_frame,
    segment_hand_shots,
)
from train_hand_band_classifier import (  # noqa: E402
    BAND_CLASSES,
    detected_row_rgb,
    predict_probabilities,
    row_feature,
)


FULL_SCAN_FPS = 1.0
WINDOW_SCAN_FPS = 2.0
FRAME_WIDTH = 480
OBSERVATION_MINIMUM_SCORE = 20.0
MELD_CLUSTER_GAP_SECONDS = 10.0
POST_MELD_WINDOW_SECONDS = 120.0
OUTPUT_PREFIX = "pilotmeld0720_"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run(command: list[str], failure: str) -> None:
    completed = subprocess.run(
        command, check=False, capture_output=True, text=True
    )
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


def _extract_window(
    video_path: Path,
    output_dir: Path,
    *,
    start_seconds: float,
    end_seconds: float,
) -> tuple[Path, ...]:
    output_dir.mkdir(parents=True, exist_ok=False)
    # -ss and -to are deliberately absolute input timestamps and must precede -i.
    _run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{start_seconds:.6f}",
            "-to",
            f"{end_seconds:.6f}",
            "-i",
            str(video_path),
            "-vf",
            f"fps={WINDOW_SCAN_FPS:g},scale={FRAME_WIDTH}:-2",
            "-q:v",
            "3",
            str(output_dir / "frame_%06d.jpg"),
        ],
        "2fps post-meld extraction failed",
    )
    paths = tuple(sorted(output_dir.glob("frame_*.jpg")))
    if not paths:
        raise RuntimeError(
            f"2fps post-meld window produced no frames: {start_seconds}-{end_seconds}"
        )
    return paths


def cluster_meld_timestamps(
    timestamps: Iterable[float],
    *,
    maximum_gap_seconds: float = MELD_CLUSTER_GAP_SECONDS,
) -> list[list[float]]:
    if maximum_gap_seconds <= 0:
        raise ValueError("maximum_gap_seconds must be positive")
    ordered = sorted(float(value) for value in timestamps)
    clusters: list[list[float]] = []
    for timestamp in ordered:
        if not clusters or timestamp - clusters[-1][-1] >= maximum_gap_seconds:
            clusters.append([timestamp])
        else:
            clusters[-1].append(timestamp)
    return clusters


def merge_windows(windows: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    ordered = sorted((float(start), float(end)) for start, end in windows)
    merged: list[tuple[float, float]] = []
    for start, end in ordered:
        if start < 0 or end < start:
            raise ValueError("invalid post-meld window")
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
            continue
        merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return merged


def build_post_meld_windows(
    representative_timestamps: Iterable[float],
    *,
    duration_seconds: float,
    window_seconds: float = POST_MELD_WINDOW_SECONDS,
) -> list[tuple[float, float]]:
    if duration_seconds <= 0 or window_seconds <= 0:
        raise ValueError("duration_seconds and window_seconds must be positive")
    raw = [
        (timestamp, min(timestamp + window_seconds, duration_seconds))
        for timestamp in sorted(float(value) for value in representative_timestamps)
        if 0 <= timestamp < duration_seconds
    ]
    return merge_windows(raw)


def _load_model(model_path: Path) -> dict[str, object]:
    artifact = joblib.load(model_path)
    if not isinstance(artifact, dict):
        raise ValueError("model artifact must be a dictionary")
    if artifact.get("artifactType") != "hand_band_classifier_prototype":
        raise ValueError("unexpected model artifact type")
    if tuple(artifact.get("classes", ())) != BAND_CLASSES:
        raise ValueError("model artifact has a different six-class structure")
    if "model" not in artifact:
        raise ValueError("model artifact has no fitted model")
    return artifact


def extract_post_meld_candidates(
    *,
    video_path: Path,
    model_path: Path,
    output_root: Path,
    output_prefix: str = OUTPUT_PREFIX,
) -> dict[str, object]:
    if not video_path.is_file():
        raise FileNotFoundError(f"video does not exist: {video_path}")
    if output_root.exists():
        raise FileExistsError(f"output already exists: {output_root}")
    artifact = _load_model(model_path)
    duration = video_duration_seconds(video_path)

    with TemporaryDirectory(prefix="post_meld_scan_", dir=REPOSITORY_ROOT / "tmp") as temp:
        temporary_root = Path(temp)
        full_frames = _extract_full_scan(video_path, temporary_root / "full_1fps")
        meld_result = scan_meld_inset_directory(
            full_frames, start_seconds=0.0, fps=FULL_SCAN_FPS
        )
        timestamps = [
            float(value["timestampSeconds"])
            for value in meld_result["observations"]
        ]
        timestamp_clusters = cluster_meld_timestamps(timestamps)
        representatives = [values[0] for values in timestamp_clusters]
        windows = build_post_meld_windows(
            representatives, duration_seconds=duration
        )

        output_root.mkdir(parents=True)
        for band in BAND_CLASSES:
            (output_root / band).mkdir()

        band_counts = {band: 0 for band in BAND_CLASSES}
        window_records: list[dict[str, object]] = []
        prediction_records: list[dict[str, object]] = []
        for window_index, (start, end) in enumerate(windows, start=1):
            frame_paths = _extract_window(
                video_path,
                temporary_root / f"window_{window_index:03d}",
                start_seconds=start,
                end_seconds=end,
            )
            observations = []
            for frame_index, path in enumerate(frame_paths):
                observation = observe_hand_frame(
                    path,
                    frame_index=frame_index,
                    timestamp_seconds=start + frame_index / WINDOW_SCAN_FPS,
                    minimum_score=OBSERVATION_MINIMUM_SCORE,
                )
                if observation is not None:
                    observations.append(observation)
            shots = segment_hand_shots(observations)
            window_records.append(
                {
                    "windowIndex": window_index,
                    "startSeconds": round(start, 6),
                    "endSeconds": round(end, 6),
                    "extractedFrameCount": len(frame_paths),
                    "framesRejectedByScoreGate": len(frame_paths) - len(observations),
                    "shotCount": len(shots),
                }
            )
            for shot_index, shot in enumerate(shots, start=1):
                representative = shot.recognition_frames[0]
                probabilities = predict_probabilities(
                    artifact,
                    row_feature(detected_row_rgb(representative.image_path)),
                )
                predicted_band = max(
                    BAND_CLASSES, key=lambda band: probabilities[band]
                )
                output_name = (
                    f"{output_prefix}w{window_index:03d}_"
                    f"hand-shot-{shot_index:04d}.jpg"
                )
                output_image = output_root / predicted_band / output_name
                shutil.copy2(representative.image_path, output_image)
                band_counts[predicted_band] += 1
                prediction_records.append(
                    {
                        "observationRef": output_name.removesuffix(".jpg"),
                        "windowIndex": window_index,
                        "shotIndex": shot_index,
                        "startSeconds": round(shot.start_seconds, 6),
                        "endSeconds": round(shot.end_seconds, 6),
                        "representativeSourceFrame": representative.image_path.name,
                        "representativePolicy": "first_recognition_frame",
                        "predictedBand": predicted_band,
                        "probabilities": {
                            band: round(probabilities[band], 8)
                            for band in BAND_CLASSES
                        },
                        "outputImage": output_image.resolve().as_posix(),
                    }
                )

    payload: dict[str, object] = {
        "schemaVersion": 1,
        "artifactType": "post_meld_hand_band_predictions_prototype",
        "manualLabelsUsed": True,
        "automaticEvaluationEligible": False,
        "goalDecisionEligible": False,
        "sourceVideo": {
            "path": video_path.resolve().as_posix(),
            "sizeBytes": video_path.stat().st_size,
            "sha256": _sha256(video_path),
            "durationSeconds": round(duration, 6),
        },
        "model": {
            "path": model_path.resolve().as_posix(),
            "sha256": _sha256(model_path),
            "classes": list(BAND_CLASSES),
        },
        "sampling": {
            "fullScanFps": FULL_SCAN_FPS,
            "windowScanFps": WINDOW_SCAN_FPS,
            "frameWidth": FRAME_WIDTH,
            "minimumHandScore": OBSERVATION_MINIMUM_SCORE,
            "meldClusterMaximumGapSecondsExclusive": MELD_CLUSTER_GAP_SECONDS,
            "postMeldWindowSeconds": POST_MELD_WINDOW_SECONDS,
            "representativePolicy": "first_recognition_frame",
        },
        "meldObservationCount": len(timestamps),
        "meldTimestampClusters": [
            {
                "clusterIndex": index,
                "representativeTimestampSeconds": round(values[0], 6),
                "observationCount": len(values),
                "firstTimestampSeconds": round(values[0], 6),
                "lastTimestampSeconds": round(values[-1], 6),
            }
            for index, values in enumerate(timestamp_clusters, start=1)
        ],
        "meldWindowCount": len(window_records),
        "meldWindows": window_records,
        "shotCount": len(prediction_records),
        "bandCounts": band_counts,
        "records": prediction_records,
        "limitations": [
            "meld inset observations are broadcast-overlay detections, not confirmed call events",
            "prediction accuracy has not been evaluated",
            "count_1_2 has no training samples and its probability is fixed at 0.0",
        ],
    }
    prediction_path = output_root / "predictions.json"
    prediction_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--video",
        type=Path,
        default=Path(r"D:\OBS\M\2026-07-20 09-18-39.mp4"),
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=REPOSITORY_ROOT
        / "tmp/hand_band_classifier/hand_band_classifier.joblib",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPOSITORY_ROOT
        / "tmp/post_meld_hand_candidates/pilotmeld0720",
    )
    parser.add_argument("--output-prefix", default=OUTPUT_PREFIX)
    args = parser.parse_args()
    payload = extract_post_meld_candidates(
        video_path=args.video.resolve(),
        model_path=args.model.resolve(),
        output_root=args.output_root.resolve(),
        output_prefix=args.output_prefix,
    )
    print(
        json.dumps(
            {
                "output": args.output_root.resolve().as_posix(),
                "meldObservationCount": payload["meldObservationCount"],
                "meldWindowCount": payload["meldWindowCount"],
                "meldWindows": payload["meldWindows"],
                "shotCount": payload["shotCount"],
                "bandCounts": payload["bandCounts"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
