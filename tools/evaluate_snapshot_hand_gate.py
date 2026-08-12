from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import cv2
import joblib
import numpy as np
from PIL import Image


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))
sys.path.insert(0, str(REPOSITORY_ROOT / "tools"))

from classify_hand_candidates_hierarchical import (  # noqa: E402
    _load_artifact,
    predict_hierarchy,
)
from mleague_haihu_creator.hand_band import (  # noqa: E402
    build_hand_band_model_input,
)
from mleague_haihu_creator.training_candidate_extraction import (  # noqa: E402
    _extract_frame_candidates,
    assess_physical_single_tile_patch,
    assess_single_tile_patch,
)
from mleague_haihu_creator.tile_faces import split_hand_tiles  # noqa: E402


BAND_COUNTS: dict[str, tuple[int, ...]] = {
    "count_13_14": (13, 14),
    "count_10_11": (10, 11),
    "count_7_8": (7, 8),
    "count_4_5": (4, 5),
    "count_1_2": (1, 2),
}
QUALITY_REJECTIONS = frozenset({"exclude", "not_a_hand"})


def choose_count_for_band(
    rectified_shape: tuple[int, ...],
    band: str,
    *,
    expected_tile_aspect: float = 0.64,
) -> tuple[int, float]:
    if band not in BAND_COUNTS:
        raise ValueError(f"band does not contain tile counts: {band}")
    if len(rectified_shape) < 2 or min(rectified_shape[:2]) <= 0:
        raise ValueError("rectified shape must contain positive height and width")
    aspect = rectified_shape[1] / rectified_shape[0]
    count = min(
        BAND_COUNTS[band],
        key=lambda value: abs(aspect - value * expected_tile_aspect),
    )
    return count, abs(aspect - count * expected_tile_aspect)


def gate_decision(prediction: dict[str, object]) -> dict[str, object]:
    band = str(prediction["predictedBand"])
    if band in QUALITY_REJECTIONS:
        return {
            "accepted": False,
            "reason": band,
            "expectedTileCounts": [],
        }
    if band not in BAND_COUNTS:
        raise ValueError(f"unknown predicted band: {band}")
    return {
        "accepted": True,
        "reason": "predicted_hand_band",
        "expectedTileCounts": list(BAND_COUNTS[band]),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _video_dimensions(video: Path, output_width: int) -> tuple[int, int]:
    capture = cv2.VideoCapture(str(video))
    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    if width <= 0 or height <= 0:
        raise ValueError(f"could not read video dimensions: {video}")
    output_height = max(2, round(height * output_width / width))
    output_height += output_height % 2
    return output_width, output_height


def _patch_diagnostics(patches: list[np.ndarray]) -> dict[str, int]:
    return {
        "patchCount": len(patches),
        "legacyAcceptedCount": sum(
            bool(assess_single_tile_patch(patch)["accepted"])
            for patch in patches
        ),
        "physicalAcceptedCount": sum(
            bool(assess_physical_single_tile_patch(patch)["accepted"])
            for patch in patches
        ),
    }


def _save_review_pair(
    root: Path,
    *,
    frame_index: int,
    frame: np.ndarray,
    baseline_row: np.ndarray,
    baseline_patches: list[np.ndarray],
    gated_patches: list[np.ndarray],
    record: dict[str, object],
) -> str:
    pair = root / f"frame_{frame_index:05d}"
    pair.mkdir(parents=True)
    Image.fromarray(frame).save(pair / "snapshot.jpg", quality=88)
    Image.fromarray(baseline_row).save(pair / "rectified_row.jpg", quality=92)
    for index, patch in enumerate(baseline_patches, start=1):
        Image.fromarray(patch).save(pair / f"baseline_{index:02d}.png")
    for index, patch in enumerate(gated_patches, start=1):
        Image.fromarray(patch).save(pair / f"gated_{index:02d}.png")
    (pair / "record.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return pair.resolve().as_posix()


def evaluate_video(
    *,
    video: Path,
    model_path: Path,
    output_root: Path,
    interval_seconds: float = 5.0,
    output_width: int = 960,
    maximum_frames: int | None = None,
) -> dict[str, object]:
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be positive")
    if maximum_frames is not None and maximum_frames < 1:
        raise ValueError("maximum_frames must be positive")
    if not video.is_file():
        raise FileNotFoundError(video)
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    review_root = output_root / "review_pairs"
    review_root.mkdir()

    artifact = _load_artifact(model_path)
    width, height = _video_dimensions(video, output_width)
    frame_bytes = width * height * 3
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-skip_frame",
        "nokey",
        "-i",
        str(video),
        "-vf",
        f"fps=1/{interval_seconds:g},scale={width}:{height}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=frame_bytes * 2,
    )
    if process.stdout is None:
        process.kill()
        raise RuntimeError("ffmpeg stdout pipe was not created")

    records: list[dict[str, object]] = []
    counts: dict[str, int] = {
        "sampledFrames": 0,
        "broadRowsDetected": 0,
        "baselineRectified": 0,
        "qualityRejected": 0,
        "gatedSplitAvailable": 0,
        "countChanged": 0,
        "reviewPairs": 0,
    }
    try:
        while True:
            data = process.stdout.read(frame_bytes)
            if not data:
                break
            if len(data) != frame_bytes:
                process.kill()
                raise RuntimeError("ffmpeg returned a truncated raw frame")
            counts["sampledFrames"] += 1
            frame_index = counts["sampledFrames"]
            if maximum_frames is not None and frame_index > maximum_frames:
                process.kill()
                break
            rgb = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
            try:
                model_input = build_hand_band_model_input(rgb)
            except ValueError:
                continue
            counts["broadRowsDetected"] += 1
            prediction = predict_hierarchy(
                artifact,
                model_input,
            )
            decision = gate_decision(prediction)
            status, baseline = _extract_frame_candidates(
                rgb,
                minimum_hand_score=100.0,
                minimum_geometry_score=50.0,
                maximum_count_residual=0.90,
                minimum_patch_sharpness=20.0,
                minimum_patch_light_fraction=0.22,
            )
            record: dict[str, object] = {
                "frameIndex": frame_index,
                "timestampSeconds": round(
                    (frame_index - 0.5) * interval_seconds, 3
                ),
                "baselineStatus": status,
                "prediction": prediction,
                "gateDecision": decision,
                "reviewPair": None,
            }
            if status != "rectified" or baseline is None:
                records.append(record)
                continue

            counts["baselineRectified"] += 1
            baseline_row = baseline["row"]
            baseline_count = int(baseline["count"])
            baseline_patches = [
                value["patch"] for value in baseline["patches"]
            ]
            record["baseline"] = {
                "count": baseline_count,
                "residual": float(baseline["residual"]),
                **_patch_diagnostics(baseline_patches),
            }
            gated_patches: list[np.ndarray] = []
            if not bool(decision["accepted"]):
                counts["qualityRejected"] += 1
                record["gated"] = {
                    "status": "quality_rejected",
                    "count": None,
                }
            else:
                predicted_band = str(prediction["predictedBand"])
                gated_count, gated_residual = choose_count_for_band(
                    baseline_row.shape, predicted_band
                )
                try:
                    gated_patches = split_hand_tiles(
                        baseline_row, gated_count
                    )
                    gated_status = "split_available"
                    counts["gatedSplitAvailable"] += 1
                except ValueError:
                    gated_status = "split_failed"
                if gated_count != baseline_count:
                    counts["countChanged"] += 1
                record["gated"] = {
                    "status": gated_status,
                    "count": gated_count,
                    "residual": gated_residual,
                    **_patch_diagnostics(gated_patches),
                }

            if (
                not bool(decision["accepted"])
                or (
                    isinstance(record.get("gated"), dict)
                    and record["gated"].get("count") != baseline_count
                )
            ):
                record["reviewPair"] = _save_review_pair(
                    review_root,
                    frame_index=frame_index,
                    frame=rgb,
                    baseline_row=baseline_row,
                    baseline_patches=baseline_patches,
                    gated_patches=gated_patches,
                    record=record,
                )
                counts["reviewPairs"] += 1
            records.append(record)
            if frame_index % 100 == 0:
                print(
                    f"sampled={frame_index} baseline={counts['baselineRectified']} "
                    f"review_pairs={counts['reviewPairs']}",
                    flush=True,
                )
    finally:
        stderr = process.stderr.read() if process.stderr is not None else b""
        return_code = process.wait()
        if return_code not in (0, -9, 1):
            raise RuntimeError(
                f"ffmpeg failed with exit code {return_code}: "
                f"{stderr.decode(errors='replace')}"
            )

    payload: dict[str, object] = {
        "schemaVersion": 1,
        "artifactType": "snapshot_hand_gate_diagnostic",
        "manualLabelsUsed": True,
        "automaticEvaluationEligible": False,
        "goalDecisionEligible": False,
        "video": video.resolve().as_posix(),
        "videoSha256": _sha256(video),
        "model": model_path.resolve().as_posix(),
        "modelSha256": _sha256(model_path),
        "sampling": {
            "intervalSeconds": interval_seconds,
            "outputWidth": width,
            "outputHeight": height,
            "maximumFrames": maximum_frames,
            "ffmpegCommand": command,
        },
        "counts": counts,
        "records": records,
        "limitations": [
            "the hierarchy was trained from manually labelled images",
            "this diagnostic has no independent frozen ground truth",
            "exclude does not yet trigger neighbouring-frame resampling",
            "a changed inferred count is not evidence that the new count is correct",
        ],
    }
    output = output_root / "snapshot_hand_gate_diagnostic.json"
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--interval-seconds", type=float, default=5.0)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--maximum-frames", type=int)
    args = parser.parse_args()
    result = evaluate_video(
        video=args.video,
        model_path=args.model,
        output_root=args.output_root,
        interval_seconds=args.interval_seconds,
        output_width=args.width,
        maximum_frames=args.maximum_frames,
    )
    print(json.dumps(result["counts"], ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
