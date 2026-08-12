from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
from PIL import Image


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))
sys.path.insert(0, str(REPOSITORY_ROOT / "tools"))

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


OBSERVATION_MINIMUM_SCORE = 20.0
SAMPLING_FPS = 1.0
FRAME_WIDTH = 480


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_one_fps(video_path: Path, frame_dir: Path) -> tuple[Path, ...]:
    frame_dir.mkdir(parents=True, exist_ok=False)
    completed = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-vf",
            f"fps={SAMPLING_FPS:g},scale={FRAME_WIDTH}:-2",
            "-q:v",
            "3",
            str(frame_dir / "frame_%06d.jpg"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {completed.stderr.strip()}")
    paths = tuple(sorted(frame_dir.glob("frame_*.jpg")))
    if not paths:
        raise RuntimeError("ffmpeg produced no 1fps frames")
    return paths


def _validate_artifact(artifact: object) -> dict[str, object]:
    if not isinstance(artifact, dict):
        raise ValueError("model artifact must be a dictionary")
    if artifact.get("artifactType") != "hand_band_classifier_prototype":
        raise ValueError("unexpected model artifact type")
    if tuple(artifact.get("classes", ())) != BAND_CLASSES:
        raise ValueError("model artifact has a different six-class structure")
    if "model" not in artifact:
        raise ValueError("model artifact has no fitted model")
    return artifact


def predict_shots(
    *,
    frame_paths: tuple[Path, ...],
    artifact: dict[str, object],
    output_root: Path,
) -> dict[str, object]:
    if output_root.exists():
        raise FileExistsError(f"prediction output already exists: {output_root}")
    output_root.mkdir(parents=True)
    for band in BAND_CLASSES:
        (output_root / band).mkdir()

    observations = []
    for index, path in enumerate(frame_paths):
        observation = observe_hand_frame(
            path,
            frame_index=index,
            timestamp_seconds=index / SAMPLING_FPS,
            minimum_score=OBSERVATION_MINIMUM_SCORE,
        )
        if observation is not None:
            observations.append(observation)
    shots = segment_hand_shots(observations)
    records: list[dict[str, object]] = []
    band_counts = {band: 0 for band in BAND_CLASSES}
    for number, shot in enumerate(shots, start=1):
        # Independent prototype rule: use the first recognition frame only.
        # segment_hand_shots orders recognition_frames by quality, and its first
        # entry is the same object as shot.representative.
        representative = shot.recognition_frames[0]
        probabilities = predict_probabilities(
            artifact, row_feature(detected_row_rgb(representative.image_path))
        )
        predicted_band = max(BAND_CLASSES, key=lambda band: probabilities[band])
        output_name = f"hand-shot-{number:04d}.jpg"
        output_image = output_root / predicted_band / output_name
        shutil.copy2(representative.image_path, output_image)
        band_counts[predicted_band] += 1
        records.append(
            {
                "shotId": f"hand-shot-{number:04d}",
                "startSeconds": round(shot.start_seconds, 6),
                "endSeconds": round(shot.end_seconds, 6),
                # The extracted 1fps directory is temporary.  Persist the stable
                # sampled-frame name and timestamp, never its soon-invalid path.
                "representativeSourceFrame": representative.image_path.name,
                "representativePolicy": "first_recognition_frame",
                "predictedBand": predicted_band,
                "probabilities": {
                    band: round(probabilities[band], 8) for band in BAND_CLASSES
                },
                "outputImage": output_image.as_posix(),
            }
        )
    return {
        "framesScanned": len(frame_paths),
        "framesRejectedByScoreGate": len(frame_paths) - len(observations),
        "shotCount": len(shots),
        "bandCounts": band_counts,
        "records": records,
    }


def predict_video(
    *,
    video_path: Path,
    model_path: Path,
    output_root: Path,
) -> dict[str, object]:
    if not video_path.is_file():
        raise FileNotFoundError(f"video does not exist: {video_path}")
    artifact = _validate_artifact(joblib.load(model_path))
    with TemporaryDirectory(prefix="hand_band_1fps_", dir=REPOSITORY_ROOT / "tmp") as temp:
        frames = _extract_one_fps(video_path, Path(temp) / "frames")
        result = predict_shots(
            frame_paths=frames, artifact=artifact, output_root=output_root
        )
    payload: dict[str, object] = {
        "schemaVersion": 1,
        "artifactType": "hand_band_predictions_prototype",
        "manualLabelsUsed": True,
        "productionInputEligible": False,
        "goalDecisionEligible": False,
        "sourceVideo": {
            "path": video_path.resolve().as_posix(),
            "sizeBytes": video_path.stat().st_size,
            "sha256": _sha256(video_path),
        },
        "model": {
            "path": model_path.resolve().as_posix(),
            "sha256": _sha256(model_path),
            "classes": list(BAND_CLASSES),
        },
        "sampling": {
            "fps": SAMPLING_FPS,
            "frameWidth": FRAME_WIDTH,
            "minimumHandScore": OBSERVATION_MINIMUM_SCORE,
            "representativePolicy": "first_recognition_frame",
        },
        **result,
    }
    prediction_path = output_root / "predictions.json"
    prediction_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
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
        default=REPOSITORY_ROOT / "tmp/hand_band_classifier/hand_band_classifier.joblib",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPOSITORY_ROOT / "tmp/hand_band_prediction/2026-07-20_09-18-39",
    )
    args = parser.parse_args()
    payload = predict_video(
        video_path=args.video.resolve(),
        model_path=args.model.resolve(),
        output_root=args.output_root.resolve(),
    )
    print(
        json.dumps(
            {
                "output": args.output_root.resolve().as_posix(),
                "framesScanned": payload["framesScanned"],
                "shotCount": payload["shotCount"],
                "bandCounts": payload["bandCounts"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
