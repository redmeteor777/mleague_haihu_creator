from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from collections import deque
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .tile_faces import (
    HandRowGeometry,
    VALID_CONCEALED_TILE_COUNTS,
    detect_row_geometry,
    extend_row_geometry,
    rectify_hand_row,
    split_hand_tiles,
)
from .hand_vision import detect_hand_row


TILE_CLASS_FOLDERS = (
    *(f"{rank}m" for rank in range(1, 10)),
    "0m",
    *(f"{rank}p" for rank in range(1, 10)),
    "0p",
    *(f"{rank}s" for rank in range(1, 10)),
    "0s",
    "東",
    "南",
    "西",
    "北",
    "白",
    "發",
    "中",
)

TILE_QUALITY_FOLDERS = ("full", "partial")


def infer_visible_tile_count(
    rectified_shape: tuple[int, ...],
    *,
    expected_tile_aspect: float = 0.64,
) -> tuple[int, float]:
    """Choose the closest legal visible count from rectified row geometry."""
    if len(rectified_shape) < 2 or min(rectified_shape[:2]) <= 0:
        raise ValueError("rectified shape must contain positive height and width")
    if expected_tile_aspect <= 0:
        raise ValueError("expected tile aspect must be positive")
    aspect = rectified_shape[1] / rectified_shape[0]
    count = min(
        VALID_CONCEALED_TILE_COUNTS,
        key=lambda value: abs(aspect - value * expected_tile_aspect),
    )
    residual = abs(aspect - count * expected_tile_aspect)
    return count, residual


def _probe_dimensions(video_path: Path, output_width: int) -> tuple[int, int]:
    capture = cv2.VideoCapture(str(video_path))
    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    if width <= 0 or height <= 0:
        raise ValueError(f"could not probe video dimensions: {video_path}")
    output_height = max(2, round(height * output_width / width))
    output_height += output_height % 2
    return output_width, output_height


def _sharpness(rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def _light_fraction(rgb: np.ndarray) -> float:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return float(np.mean((hsv[:, :, 2] >= 130) & (hsv[:, :, 1] <= 125)))


def assess_single_tile_patch(rgb: np.ndarray) -> dict[str, Any]:
    """Conservatively reject row fragments that do not contain one main tile."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 8:
        return {"accepted": False, "reason": "invalid_shape"}
    height, width = rgb.shape[:2]
    aspect = width / height
    if not 0.28 <= aspect <= 0.72:
        return {
            "accepted": False,
            "reason": "implausible_tile_aspect",
            "aspect": round(aspect, 6),
        }
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    light = (hsv[:, :, 2] >= 130) & (hsv[:, :, 1] <= 125)
    center = light[
        round(height * 0.12) : max(round(height * 0.92), 1),
        round(width * 0.12) : max(round(width * 0.88), 1),
    ]
    center_light_fraction = float(np.mean(center)) if center.size else 0.0
    upper_bottom = max(2, round(height * 0.35))
    cap = (hsv[:upper_bottom, :, 1] >= 50) & (
        hsv[:upper_bottom, :, 2] >= 70
    )
    cap_fraction = float(np.mean(cap))
    hue = hsv[:, :, 0]
    skin = (
        (hue <= 25)
        & (hsv[:, :, 1] >= 25)
        & (hsv[:, :, 1] <= 190)
        & (hsv[:, :, 2] >= 80)
    )
    skin_fraction = float(np.mean(skin))
    ink = (gray < 125) | ((hsv[:, :, 1] > 100) & (hsv[:, :, 2] < 220))
    face = ink[round(height * 0.30) : max(round(height * 0.93), 1)]
    edge_width = max(2, round(width * 0.12))
    edge_ink_fraction = float(
        np.mean(np.concatenate([face[:, :edge_width], face[:, -edge_width:]], axis=1))
    )
    middle = face[:, edge_width:-edge_width]
    middle_ink_fraction = float(np.mean(middle)) if middle.size else 0.0
    accepted = (
        center_light_fraction >= 0.45
        and cap_fraction >= 0.01
        and skin_fraction <= 0.20
        and edge_ink_fraction <= 0.38
        and edge_ink_fraction <= middle_ink_fraction * 1.15 + 0.05
    )
    reason = None
    if center_light_fraction < 0.45:
        reason = "no_dominant_white_face"
    elif cap_fraction < 0.01:
        reason = "no_coloured_tile_cap"
    elif skin_fraction > 0.20:
        reason = "hand_or_skin_dominates_patch"
    elif edge_ink_fraction > 0.38:
        reason = "glyph_or_neighbour_at_crop_edge"
    elif edge_ink_fraction > middle_ink_fraction * 1.15 + 0.05:
        reason = "off_center_glyph"
    return {
        "accepted": accepted,
        "reason": reason,
        "aspect": round(aspect, 6),
        "centerLightFraction": round(center_light_fraction, 6),
        "capFraction": round(cap_fraction, 6),
        "skinFraction": round(skin_fraction, 6),
        "edgeInkFraction": round(edge_ink_fraction, 6),
        "middleInkFraction": round(middle_ink_fraction, 6),
    }


RECOVERABLE_FACE_FILTER_REASONS = frozenset(
    {
        "no_dominant_white_face",
        "glyph_or_neighbour_at_crop_edge",
        "off_center_glyph",
        "hand_or_skin_dominates_patch",
    }
)


def assess_physical_single_tile_patch(rgb: np.ndarray) -> dict[str, Any]:
    """Check physical tile geometry without using face-glyph density."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 8:
        return {
            "accepted": False,
            "reason": "invalid_shape",
            "policy": "physical_geometry",
        }
    height, width = rgb.shape[:2]
    aspect = width / height
    if not 0.28 <= aspect <= 0.72:
        return {
            "accepted": False,
            "reason": "implausible_tile_aspect",
            "aspect": round(aspect, 6),
            "policy": "physical_geometry",
        }
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    upper_bottom = max(2, round(height * 0.35))
    cap = (hsv[:upper_bottom, :, 1] >= 50) & (
        hsv[:upper_bottom, :, 2] >= 70
    )
    cap_fraction = float(np.mean(cap))
    accepted = cap_fraction >= 0.01
    return {
        "accepted": accepted,
        "reason": None if accepted else "no_coloured_tile_cap",
        "aspect": round(aspect, 6),
        "capFraction": round(cap_fraction, 6),
        "policy": "physical_geometry",
    }


def perceptual_hash(rgb: np.ndarray, *, size: int = 8) -> int:
    """Return a compact DCT hash used only for conservative near-duplicate removal."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb must be an HxWx3 image")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (size * 4, size * 4), interpolation=cv2.INTER_AREA)
    coefficients = cv2.dct(np.float32(resized))
    low = coefficients[:size, :size].copy()
    values = low.flatten()
    threshold = float(np.median(values[1:]))
    bits = values > threshold
    result = 0
    for bit in bits:
        result = (result << 1) | int(bit)
    return result


def hash_distance(left: int, right: int) -> int:
    return int((left ^ right).bit_count())


def _video_duration_seconds(capture: cv2.VideoCapture) -> float:
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frames = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or frames <= 0:
        raise ValueError("video duration metadata is unavailable")
    return frames / fps


def _create_curation_folders(
    root: Path,
    *,
    include_classified: bool = True,
) -> None:
    (root / "unclassified").mkdir(parents=True, exist_ok=True)
    (root / "non_hand").mkdir(parents=True, exist_ok=True)
    (root / "ambiguous").mkdir(parents=True, exist_ok=True)
    (root / "reject").mkdir(parents=True, exist_ok=True)
    (root / "context_frames").mkdir(parents=True, exist_ok=True)
    (root / "context_rows").mkdir(parents=True, exist_ok=True)
    if include_classified:
        for quality in TILE_QUALITY_FOLDERS:
            for tile in TILE_CLASS_FOLDERS:
                (root / "classified" / quality / tile).mkdir(
                    parents=True, exist_ok=True
                )


def extract_diverse_tile_training_candidates(
    video_paths: list[str | Path],
    output_dir: str | Path,
    *,
    interval_seconds: float = 30.0,
    output_width: int = 960,
    duplicate_window_seconds: float = 120.0,
    maximum_hash_distance: int = 4,
    maximum_candidates_per_timestamp: int = 6,
    minimum_hand_score: float = 100.0,
    minimum_geometry_score: float = 50.0,
    maximum_count_residual: float = 0.90,
    minimum_patch_sharpness: float = 20.0,
    minimum_patch_light_fraction: float = 0.22,
    lateral_crop_fraction: float = 0.08,
    segment_start_seconds: float = 0.0,
    segment_end_seconds: float | None = None,
    create_classification_folders: bool = True,
    candidate_selection_mode: str = "broad",
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Seek uniformly through multiple videos and emit a de-duplicated curation set."""
    if not video_paths:
        raise ValueError("at least one video is required")
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be positive")
    if duplicate_window_seconds < 0:
        raise ValueError("duplicate_window_seconds must be non-negative")
    if maximum_hash_distance < 0:
        raise ValueError("maximum_hash_distance must be non-negative")
    if maximum_candidates_per_timestamp < 1:
        raise ValueError("maximum_candidates_per_timestamp must be positive")
    if not 0 <= lateral_crop_fraction < 0.25:
        raise ValueError("lateral_crop_fraction must be from 0 to 0.25")
    if segment_start_seconds < 0:
        raise ValueError("segment_start_seconds must be non-negative")
    if (
        segment_end_seconds is not None
        and segment_end_seconds <= segment_start_seconds
    ):
        raise ValueError("segment_end_seconds must exceed segment_start_seconds")
    if candidate_selection_mode not in {
        "broad",
        "standard",
        "face_filter_recovery",
    }:
        raise ValueError(
            "candidate_selection_mode must be broad, standard, "
            "or face_filter_recovery"
        )

    videos = [Path(value) for value in video_paths]
    missing = [str(value) for value in videos if not value.exists()]
    if missing:
        raise FileNotFoundError(", ".join(missing))
    root = Path(output_dir)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"output directory is not empty: {root}")
    _create_curation_folders(
        root,
        include_classified=create_classification_folders,
    )

    manifest_path = root / "manifest.jsonl"
    source_summaries: list[dict[str, Any]] = []
    recent_hashes: dict[str, deque[tuple[float, int]]] = {}
    sampled_frames = 0
    detected_rows = 0
    accepted = 0
    rejected_shape = 0
    rejected_duplicate = 0
    rejected_timestamp_cap = 0
    recovered_by_legacy_reason: dict[str, int] = {}

    with manifest_path.open("w", encoding="utf-8", newline="\n") as manifest:
        for video_index, video_path in enumerate(videos, start=1):
            capture = cv2.VideoCapture(str(video_path))
            if not capture.isOpened():
                raise ValueError(f"could not open video: {video_path}")
            duration = _video_duration_seconds(capture)
            native_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            native_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            capture.release()
            output_height = max(
                2, round(native_height * output_width / native_width)
            )
            output_height += output_height % 2
            frame_bytes = output_width * output_height * 3
            command = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-skip_frame",
                "nokey",
            ]
            if segment_start_seconds:
                command.extend(["-ss", f"{segment_start_seconds:g}"])
            command.extend([
                "-i",
                str(video_path),
            ])
            effective_end = min(
                duration,
                segment_end_seconds
                if segment_end_seconds is not None
                else duration,
            )
            if effective_end <= segment_start_seconds:
                source_summaries.append(
                    {
                        "sourceVideo": str(video_path),
                        "sourceVideoKey": (
                            f"v{video_index:02d}_"
                            f"{sha256(str(video_path).encode('utf-8')).hexdigest()[:8]}"
                        ),
                        "durationSeconds": round(duration, 3),
                        "segmentStartSeconds": segment_start_seconds,
                        "segmentEndSeconds": effective_end,
                        "sampledFrames": 0,
                        "detectedRows": 0,
                        "acceptedCandidates": 0,
                    }
                )
                continue
            command.extend([
                "-t",
                f"{effective_end - segment_start_seconds:g}",
                "-vf",
                f"fps=1/{interval_seconds:g},"
                f"scale={output_width}:{output_height}",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ])
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=frame_bytes * 2,
            )
            if process.stdout is None:
                process.kill()
                raise RuntimeError("ffmpeg stdout pipe was not created")
            try:
                source_key = (
                    f"v{video_index:02d}_"
                    f"{sha256(str(video_path).encode('utf-8')).hexdigest()[:8]}"
                )
                recent = recent_hashes.setdefault(source_key, deque())
                source_sampled = 0
                source_rows = 0
                source_accepted = 0
                while True:
                    data = process.stdout.read(frame_bytes)
                    if not data:
                        break
                    if len(data) != frame_bytes:
                        process.kill()
                        raise RuntimeError("ffmpeg returned a truncated raw frame")
                    source_sampled += 1
                    sampled_frames += 1
                    rgb = np.frombuffer(data, dtype=np.uint8).reshape(
                        output_height, output_width, 3
                    )
                    status, result = _extract_frame_candidates(
                        rgb,
                        minimum_hand_score=minimum_hand_score,
                        minimum_geometry_score=minimum_geometry_score,
                        maximum_count_residual=maximum_count_residual,
                        minimum_patch_sharpness=minimum_patch_sharpness,
                        minimum_patch_light_fraction=minimum_patch_light_fraction,
                    )
                    if status != "rectified" or result is None:
                        if progress and sampled_frames % 100 == 0:
                            progress(sampled_frames, accepted)
                        continue
                    detected_rows += 1
                    source_rows += 1
                    actual_timestamp = (
                        segment_start_seconds
                        + (source_sampled - 0.5) * interval_seconds
                    )
                    while recent and (
                        actual_timestamp - recent[0][0]
                        > duplicate_window_seconds
                    ):
                        recent.popleft()
                    candidates: list[dict[str, Any]] = []
                    for value in result["patches"]:
                        patch = value["patch"]
                        legacy_assessment = assess_single_tile_patch(patch)
                        if (
                            candidate_selection_mode == "standard"
                            or (
                                candidate_selection_mode == "broad"
                                and legacy_assessment["accepted"]
                            )
                        ):
                            assessment = legacy_assessment
                            if not assessment["accepted"]:
                                rejected_shape += 1
                                continue
                        else:
                            legacy_reason = legacy_assessment.get("reason")
                            physical_assessment = (
                                assess_physical_single_tile_patch(patch)
                            )
                            if (
                                legacy_assessment["accepted"]
                                or legacy_reason
                                not in RECOVERABLE_FACE_FILTER_REASONS
                                or not physical_assessment["accepted"]
                            ):
                                rejected_shape += 1
                                continue
                            assessment = {
                                **physical_assessment,
                                "recoveryMode": "face_filter_recovery",
                                "legacyRejectedReason": legacy_reason,
                                "legacyAssessment": legacy_assessment,
                            }
                            recovered_by_legacy_reason[str(legacy_reason)] = (
                                recovered_by_legacy_reason.get(
                                    str(legacy_reason), 0
                                )
                                + 1
                            )
                        trim = round(patch.shape[1] * lateral_crop_fraction)
                        if trim > 0 and patch.shape[1] - trim * 2 >= 8:
                            patch = patch[:, trim:-trim]
                        image_hash = perceptual_hash(patch)
                        if any(
                            hash_distance(image_hash, old_hash)
                            <= maximum_hash_distance
                            for _, old_hash in recent
                        ):
                            rejected_duplicate += 1
                            continue
                        candidates.append(
                            {
                                **value,
                                "patch": patch,
                                "assessment": assessment,
                                "perceptualHash": image_hash,
                            }
                        )
                    candidates.sort(
                        key=lambda value: (
                            float(value["sharpness"]),
                            float(value["lightFraction"]),
                        ),
                        reverse=True,
                    )
                    selected = candidates[:maximum_candidates_per_timestamp]
                    rejected_timestamp_cap += max(0, len(candidates) - len(selected))
                    if not selected:
                        if progress and sampled_frames % 100 == 0:
                            progress(sampled_frames, accepted)
                        continue
                    count = int(result["count"])
                    group_id = (
                        f"{source_key}_t{round(actual_timestamp * 1000):09d}"
                    )
                    frame_path = root / "context_frames" / f"{group_id}.jpg"
                    row_path = root / "context_rows" / f"{group_id}_c{count}.jpg"
                    Image.fromarray(rgb).save(frame_path, quality=88)
                    Image.fromarray(result["row"]).save(row_path, quality=92)
                    for value in selected:
                        tile_index = int(value["tileIndex"])
                        candidate_id = (
                            f"{group_id}_c{count}_p{tile_index + 1:02d}"
                        )
                        relative = Path("unclassified") / f"{candidate_id}.png"
                        target = root / relative
                        Image.fromarray(value["patch"]).save(target)
                        recent.append(
                            (actual_timestamp, int(value["perceptualHash"]))
                        )
                        record = {
                            "schemaVersion": 2,
                            "candidateId": candidate_id,
                            "status": "unclassified",
                            "label": None,
                            "path": relative.as_posix(),
                            "sourceKind": "unknown",
                            "detectorIntent": "hand_row_like_geometry",
                            "sourceVideo": str(video_path),
                            "sourceVideoKey": source_key,
                            "timestampSeconds": round(actual_timestamp, 3),
                            "groupId": group_id,
                            "contextFrame": frame_path.relative_to(root).as_posix(),
                            "contextRow": row_path.relative_to(root).as_posix(),
                            "inferredVisibleTileCount": count,
                            "countInferenceResidual": round(
                                float(result["residual"]), 6
                            ),
                            "tileIndex": tile_index,
                            "rowGeometryScore": round(
                                float(result["geometryScore"]), 6
                            ),
                            "sharpness": round(float(value["sharpness"]), 6),
                            "lightFraction": round(
                                float(value["lightFraction"]), 6
                            ),
                            "singleTileValidation": value["assessment"],
                            "perceptualHash": (
                                f"{int(value['perceptualHash']):016x}"
                            ),
                            "labelPolicy": {
                                "rawUsedForExtraction": False,
                                "tileLabelAssigned": False,
                                "sourceKindAssigned": False,
                                "manualSelectionRequired": True,
                            },
                            "sha256": sha256(target.read_bytes()).hexdigest(),
                        }
                        manifest.write(
                            json.dumps(
                                record,
                                ensure_ascii=False,
                                separators=(",", ":"),
                            )
                            + "\n"
                        )
                        accepted += 1
                        source_accepted += 1
                    if progress and sampled_frames % 100 == 0:
                        progress(sampled_frames, accepted)
                source_summaries.append(
                    {
                        "sourceVideo": str(video_path),
                        "sourceVideoKey": source_key,
                        "durationSeconds": round(duration, 3),
                        "segmentStartSeconds": segment_start_seconds,
                        "segmentEndSeconds": effective_end,
                        "sampledFrames": source_sampled,
                        "detectedRows": source_rows,
                        "acceptedCandidates": source_accepted,
                    }
                )
            finally:
                stderr = b""
                if process.stderr is not None:
                    stderr = process.stderr.read()
                return_code = process.wait()
                if return_code != 0:
                    raise RuntimeError(
                        f"ffmpeg failed for {video_path} with exit code "
                        f"{return_code}: {stderr.decode(errors='replace')}"
                    )

    readme = """# 時間分散・重複除外済み牌教師候補

`unclassified`だけを人手で仕分ける。

候補は全動画を指定間隔で均等走査し、同一動画の近接時刻にある画像近似候補を
機械的に除外している。検出対象は手牌列だが、河・副露・和了形などの
誤検出が混入する可能性がある。

仕分け先:

- `classified/full/{牌種}`: 牌面全体が見える手牌
- `classified/partial/{牌種}`: 見切れているが牌種を確定できる手牌
- 河・副露・和了形など、手牌ではない画像は`non_hand`
- 手牌だが牌種を確定できない画像は`ambiguous`
- 分割不良、複数牌、教師に不適切な画像は`reject`

手牌か判断できない場合は、manifest記載の`contextFrame`または`contextRow`を確認する。
赤5は`0m`、`0p`、`0s`へ分類する。
上下逆・横向きなど、牌の向きによるフォルダ分けは行わない。

候補生成にraw、牌種ラベル、AI目視分類は使用していない。
"""
    (root / "README.md").write_text(readme, encoding="utf-8")
    summary = {
        "schemaVersion": 2,
        "artifactType": "diverse_tile_human_curation_candidates",
        "outputDirectory": str(root),
        "selectionPolicy": {
            "intervalSeconds": interval_seconds,
            "outputWidth": output_width,
            "duplicateWindowSeconds": duplicate_window_seconds,
            "maximumPerceptualHashDistance": maximum_hash_distance,
            "maximumCandidatesPerTimestamp": maximum_candidates_per_timestamp,
            "lateralCropFraction": lateral_crop_fraction,
            "segmentStartSeconds": segment_start_seconds,
            "segmentEndSeconds": segment_end_seconds,
            "classificationFoldersCreated": create_classification_folders,
            "classificationScope": "hand_tile_identity",
            "nonHandSourcesAreSeparatedTogether": True,
            "orientationFoldersCreated": False,
            "sourceKindAutomaticallyAssigned": False,
            "rawUsed": False,
            "manualSelectionRequired": True,
            "candidateSelectionMode": candidate_selection_mode,
            "legacyAcceptedCandidatesExcluded": (
                candidate_selection_mode == "face_filter_recovery"
            ),
            "legacyAcceptedCandidatesIncluded": (
                candidate_selection_mode != "face_filter_recovery"
            ),
        },
        "counts": {
            "sourceVideos": len(videos),
            "sampledFrames": sampled_frames,
            "detectedRows": detected_rows,
            "acceptedCandidates": accepted,
            "rejectedBySingleTileShape": rejected_shape,
            "rejectedAsNearDuplicate": rejected_duplicate,
            "rejectedByTimestampCap": rejected_timestamp_cap,
            "recoveredByLegacyReason": recovered_by_legacy_reason,
        },
        "sources": source_summaries,
        "manifest": str(manifest_path),
    }
    (root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def extract_diverse_tile_segment_wave(
    video_paths: list[str | Path],
    staging_dir: str | Path,
    *,
    segment_seconds: float = 600.0,
    workers: int = 2,
    **extraction_options: Any,
) -> dict[str, Any]:
    """Run the next resumable wave of bounded video segments."""
    if segment_seconds <= 0:
        raise ValueError("segment_seconds must be positive")
    if workers < 1:
        raise ValueError("workers must be positive")
    videos = [Path(value) for value in video_paths]
    staging = Path(staging_dir)
    staging.mkdir(parents=True, exist_ok=True)
    tasks: list[dict[str, Any]] = []
    completed = 0
    for video_index, video_path in enumerate(videos, start=1):
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise ValueError(f"could not open video: {video_path}")
        try:
            duration = _video_duration_seconds(capture)
        finally:
            capture.release()
        segment_index = 1
        start = 0.0
        while start < duration:
            end = min(duration, start + segment_seconds)
            output = (
                staging
                / f"source{video_index:02d}_segment{segment_index:02d}"
            )
            if (output / "summary.json").exists():
                completed += 1
            else:
                tasks.append(
                    {
                        "video": video_path,
                        "videoIndex": video_index,
                        "segmentIndex": segment_index,
                        "start": start,
                        "end": end,
                        "output": output,
                    }
                )
            start = end
            segment_index += 1
    selected = tasks[:workers]

    def run_task(task: dict[str, Any]) -> dict[str, Any]:
        output = Path(task["output"])
        if output.exists():
            shutil.rmtree(output)
        summary = extract_diverse_tile_training_candidates(
            [task["video"]],
            output,
            segment_start_seconds=float(task["start"]),
            segment_end_seconds=float(task["end"]),
            create_classification_folders=False,
            **extraction_options,
        )
        return {
            "video": str(task["video"]),
            "videoIndex": int(task["videoIndex"]),
            "segmentIndex": int(task["segmentIndex"]),
            "startSeconds": float(task["start"]),
            "endSeconds": float(task["end"]),
            "outputDirectory": str(output),
            "acceptedCandidates": int(
                summary["counts"]["acceptedCandidates"]
            ),
        }

    completed_tasks: list[dict[str, Any]] = []
    if selected:
        with ThreadPoolExecutor(max_workers=len(selected)) as executor:
            completed_tasks = list(executor.map(run_task, selected))
    remaining = len(tasks) - len(selected)
    return {
        "completedBeforeWave": completed,
        "completedThisWave": completed_tasks,
        "remainingSegments": remaining,
        "allComplete": remaining == 0,
        "stagingDirectory": str(staging),
    }


def merge_diverse_tile_training_candidate_sets(
    source_dirs: list[str | Path],
    output_dir: str | Path,
) -> dict[str, Any]:
    """Merge batches and remove near duplicates across segment boundaries."""
    if not source_dirs:
        raise ValueError("at least one source directory is required")
    sources = [Path(value) for value in source_dirs]
    root = Path(output_dir)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"output directory is not empty: {root}")
    _create_curation_folders(root)
    seen_ids: set[str] = set()
    combined_records: list[dict[str, Any]] = []
    combined_summaries: list[dict[str, Any]] = []
    for source in sources:
        manifest_path = source / "manifest.jsonl"
        summary_path = source / "summary.json"
        if not manifest_path.exists() or not summary_path.exists():
            raise FileNotFoundError(f"incomplete source set: {source}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        combined_summaries.append(summary)
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            candidate_id = str(record["candidateId"])
            if candidate_id in seen_ids:
                raise ValueError(f"duplicate candidate id: {candidate_id}")
            seen_ids.add(candidate_id)
            record["_sourceDirectory"] = str(source)
            combined_records.append(record)
    combined_records.sort(
        key=lambda value: (
            str(value["sourceVideo"]),
            float(value["timestampSeconds"]),
            str(value["candidateId"]),
        )
    )
    policy = combined_summaries[0]["selectionPolicy"]
    duplicate_window_seconds = float(policy["duplicateWindowSeconds"])
    maximum_hash_distance = int(policy["maximumPerceptualHashDistance"])
    recent_by_video: dict[str, deque[tuple[float, int]]] = {}
    retained_records: list[dict[str, Any]] = []
    rejected_cross_segment_duplicates = 0
    for record in combined_records:
        source_video = str(record["sourceVideo"])
        timestamp = float(record["timestampSeconds"])
        image_hash = int(str(record["perceptualHash"]), 16)
        recent = recent_by_video.setdefault(source_video, deque())
        while recent and timestamp - recent[0][0] > duplicate_window_seconds:
            recent.popleft()
        if any(
            hash_distance(image_hash, old_hash) <= maximum_hash_distance
            for _, old_hash in recent
        ):
            rejected_cross_segment_duplicates += 1
            continue
        recent.append((timestamp, image_hash))
        retained_records.append(record)

    copied_paths: set[Path] = set()
    for record in retained_records:
        source = Path(str(record.pop("_sourceDirectory")))
        for key in ("path", "contextFrame", "contextRow"):
            relative = Path(str(record[key]))
            if relative in copied_paths:
                continue
            source_path = source / relative
            target_path = root / relative
            target_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, target_path)
            copied_paths.add(relative)

    manifest_path = root / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as output:
        for record in retained_records:
            output.write(
                json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                + "\n"
            )
    shutil.copy2(sources[0] / "README.md", root / "README.md")
    count_keys = (
        "sampledFrames",
        "detectedRows",
        "rejectedBySingleTileShape",
        "rejectedAsNearDuplicate",
        "rejectedByTimestampCap",
    )
    counts = {
        key: sum(int(value["counts"][key]) for value in combined_summaries)
        for key in count_keys
    }
    counts["sourceVideos"] = len(
        {str(value["sourceVideo"]) for value in retained_records}
    )
    counts["acceptedCandidates"] = len(retained_records)
    counts["rejectedAsNearDuplicate"] += rejected_cross_segment_duplicates
    counts["rejectedAcrossSegmentBoundaries"] = (
        rejected_cross_segment_duplicates
    )
    merged_policy = {
        **policy,
        "crossSegmentNearDuplicateRemoval": True,
    }
    summary = {
        "schemaVersion": 2,
        "artifactType": "diverse_tile_human_curation_candidates",
        "outputDirectory": str(root),
        "selectionPolicy": merged_policy,
        "counts": counts,
        "sources": [
            source
            for summary_value in combined_summaries
            for source in summary_value["sources"]
        ],
        "mergedFrom": [str(value) for value in sources],
        "manifest": str(manifest_path),
    }
    (root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def filter_single_tile_training_candidates(
    source_dir: str | Path,
    output_dir: str | Path,
    *,
    minimum_timestamp_seconds: float = 0.0,
    lateral_crop_fraction: float = 0.08,
) -> dict[str, Any]:
    """Create a human-curation set containing one dominant tile per file."""
    source = Path(source_dir)
    root = Path(output_dir)
    if not 0 <= lateral_crop_fraction < 0.25:
        raise ValueError("lateral_crop_fraction must be from 0 to 0.25")
    if minimum_timestamp_seconds < 0:
        raise ValueError("minimum_timestamp_seconds must be non-negative")
    manifest_path = source / "manifest.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    unclassified = root / "unclassified"
    classes = root / "classes"
    unclassified.mkdir(parents=True, exist_ok=True)
    (root / "reject").mkdir(parents=True, exist_ok=True)
    (root / "ambiguous").mkdir(parents=True, exist_ok=True)
    for value in TILE_CLASS_FOLDERS:
        (classes / value).mkdir(parents=True, exist_ok=True)

    records = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    accepted = 0
    rejected = 0
    target_manifest = root / "manifest.jsonl"
    with target_manifest.open("w", encoding="utf-8", newline="\n") as output:
        for record in records:
            if float(record["timestampSeconds"]) < minimum_timestamp_seconds:
                rejected += 1
                continue
            source_path = source / str(record["path"])
            with Image.open(source_path) as image:
                rgb = np.asarray(image.convert("RGB"))
            assessment = assess_single_tile_patch(rgb)
            if not assessment["accepted"]:
                rejected += 1
                continue
            trim = round(rgb.shape[1] * lateral_crop_fraction)
            if trim > 0 and rgb.shape[1] - trim * 2 >= 8:
                rgb = rgb[:, trim:-trim]
            relative = Path("unclassified") / source_path.name
            target = root / relative
            Image.fromarray(rgb).save(target)
            updated = {
                **record,
                "path": relative.as_posix(),
                "sha256": sha256(target.read_bytes()).hexdigest(),
                "singleTileValidation": assessment,
                "lateralCropFraction": lateral_crop_fraction,
            }
            output.write(
                json.dumps(updated, ensure_ascii=False, separators=(",", ":"))
                + "\n"
            )
            accepted += 1
    readme = f"""# 1枚単位の牌教師候補

`unclassified`には、牌列から分離したうえで、縦横比、中央白牌面、
上端の牌背色、左右端の字形混入検査を通過した候補だけを置いている。

各ファイルは中央に物理牌1枚があることを狙った候補であり、牌種は未分類。
明瞭な画像だけを`classes`の該当牌種へ移動する。
不明瞭なら`ambiguous`、牌以外または分割不良なら`reject`へ移動する。

赤5は`0m`、`0p`、`0s`、通常5は`5m`、`5p`、`5s`へ分類する。

raw、牌種ラベル、AI目視分類は候補生成に使用していない。
"""
    (root / "README.md").write_text(readme, encoding="utf-8")
    summary = {
        "schemaVersion": 1,
        "artifactType": "single_tile_human_curation_candidates",
        "sourceDirectory": str(source),
        "outputDirectory": str(root),
        "policy": {
            "minimumTimestampSeconds": minimum_timestamp_seconds,
            "lateralCropFraction": lateral_crop_fraction,
            "rawUsed": False,
            "tileLabelsAssigned": False,
            "manualSelectionRequired": True,
        },
        "counts": {
            "sourceFragments": len(records),
            "acceptedSingleTileCandidates": accepted,
            "rejectedFragments": rejected,
            "classFolders": len(TILE_CLASS_FOLDERS),
        },
    }
    (root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def _extract_frame_candidates(
    rgb: np.ndarray,
    *,
    minimum_hand_score: float,
    minimum_geometry_score: float,
    maximum_count_residual: float,
    minimum_patch_sharpness: float,
    minimum_patch_light_fraction: float,
    maximum_line_candidates: int = 30,
    detection_width: int = 480,
) -> tuple[str, dict[str, Any] | None]:
    if detection_width < 160:
        raise ValueError("detection_width must be at least 160")
    scale = min(1.0, detection_width / rgb.shape[1])
    detection_rgb = rgb
    if scale < 1.0:
        detection_rgb = cv2.resize(
            rgb,
            (round(rgb.shape[1] * scale), round(rgb.shape[0] * scale)),
            interpolation=cv2.INTER_AREA,
        )
    broad = detect_hand_row(detection_rgb)
    if broad is None or broad.score < minimum_hand_score * scale:
        return "no_broad_row", None
    geometry = detect_row_geometry(
        detection_rgb, maximum_line_candidates=maximum_line_candidates
    )
    if geometry is None or geometry.score < minimum_geometry_score * scale:
        return "no_geometry", None
    if scale < 1.0:
        geometry = HandRowGeometry(
            corners=tuple(
                (x / scale, y / scale) for x, y in geometry.corners
            ),
            score=geometry.score / scale,
            light_fraction=geometry.light_fraction,
        )
        broad_bounds = (
            round(broad.box[0] / scale),
            round(broad.box[2] / scale),
        )
    else:
        broad_bounds = (broad.box[0], broad.box[2])
    geometry = extend_row_geometry(
        geometry, horizontal_bounds=broad_bounds
    )
    row = rectify_hand_row(rgb, geometry)
    count, residual = infer_visible_tile_count(row.shape)
    if residual > maximum_count_residual:
        return "count_residual", None
    try:
        patches = split_hand_tiles(row, count)
    except ValueError:
        return "split_failed", None
    accepted = []
    for tile_index, patch in enumerate(patches):
        if patch.size == 0 or min(patch.shape[:2]) < 8:
            continue
        sharpness = _sharpness(patch)
        light_fraction = _light_fraction(patch)
        if (
            sharpness < minimum_patch_sharpness
            or light_fraction < minimum_patch_light_fraction
        ):
            continue
        accepted.append(
            {
                "tileIndex": tile_index,
                "patch": patch,
                "sharpness": sharpness,
                "lightFraction": light_fraction,
            }
        )
    return "rectified", {
        "row": row,
        "count": count,
        "residual": residual,
        "geometryScore": float(geometry.score),
        "patches": accepted,
    }


def _write_readme(root: Path, video_path: Path, sample_fps: float) -> None:
    content = f"""# 牌画像・教師データ候補

抽出元: `{video_path}`

抽出間隔: `{sample_fps:g} fps`

## 選別方法

1. `unclassified/hand`の個別牌候補を確認する。
2. 牌全体が一枚だけ明瞭に入っている画像を、`classes`配下の対応する牌種へ移動する。
3. 牌種を断定できない画像は`ambiguous`へ移動する。
4. 牌以外、境界ずれ、複数牌、手や反射で主要字形が隠れた画像は`reject`へ移動する。
5. 必要に応じて同じ`groupId`の`context_rows`を見て切り出し境界を確認する。

赤5は`0m`、`0p`、`0s`へ分類する。

`manifest.jsonl`には抽出元時刻、牌列、位置、画質指標を保存している。
この候補抽出ではraw、牌種ラベル、AIによる目視分類を使用していない。
"""
    (root / "README.md").write_text(content, encoding="utf-8")


def extract_hand_tile_training_candidates(
    video_path: str | Path,
    output_dir: str | Path,
    *,
    sample_fps: float = 1.0,
    output_width: int = 960,
    minimum_hand_score: float = 100.0,
    minimum_geometry_score: float = 50.0,
    maximum_count_residual: float = 0.90,
    minimum_patch_sharpness: float = 20.0,
    minimum_patch_light_fraction: float = 0.22,
    workers: int = 4,
    start_seconds: float = 0.0,
    append: bool = False,
    ffmpeg: str = "ffmpeg",
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Extract unlabelled, rectified hand-tile candidates from a full video."""
    video_path = Path(video_path)
    root = Path(output_dir)
    if not video_path.exists():
        raise FileNotFoundError(video_path)
    if sample_fps <= 0:
        raise ValueError("sample_fps must be positive")
    if output_width < 320:
        raise ValueError("output_width must be at least 320")
    if workers < 1:
        raise ValueError("workers must be positive")
    if start_seconds < 0:
        raise ValueError("start_seconds must be non-negative")

    unclassified = root / "unclassified" / "hand"
    context_rows = root / "context_rows"
    classes = root / "classes"
    unclassified.mkdir(parents=True, exist_ok=True)
    context_rows.mkdir(parents=True, exist_ok=True)
    (root / "reject").mkdir(parents=True, exist_ok=True)
    (root / "ambiguous").mkdir(parents=True, exist_ok=True)
    for value in TILE_CLASS_FOLDERS:
        (classes / value).mkdir(parents=True, exist_ok=True)
    _write_readme(root, video_path, sample_fps)

    width, height = _probe_dimensions(video_path, output_width)
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start_seconds:g}",
        "-i",
        str(video_path),
        "-vf",
        f"fps={sample_fps:g},scale={width}:{height}",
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
        bufsize=width * height * 3 * 2,
    )
    if process.stdout is None:
        raise RuntimeError("ffmpeg stdout pipe was not created")

    manifest_path = root / "manifest.jsonl"
    sampled_frames = 0
    broad_rows = 0
    rectified_rows = 0
    candidate_count = 0
    sample_index_offset = round(start_seconds * sample_fps)
    frame_bytes = width * height * 3
    def write_result(
        manifest: Any,
        sample_index: int,
        status: str,
        result: dict[str, Any] | None,
    ) -> tuple[int, int, int]:
        if status == "no_broad_row":
            return 0, 0, 0
        if result is None:
            return 1, 0, 0
        timestamp = sample_index / sample_fps
        row = result["row"]
        count = int(result["count"])
        residual = float(result["residual"])
        group_id = f"t{round(timestamp * 1000):09d}_n{sample_index:06d}"
        context_path = context_rows / f"{group_id}_c{count}.jpg"
        Image.fromarray(row).save(context_path, quality=94)
        written = 0
        for value in result["patches"]:
                tile_index = int(value["tileIndex"])
                patch = value["patch"]
                sharpness = float(value["sharpness"])
                light_fraction = float(value["lightFraction"])
                candidate_id = f"{group_id}_c{count}_p{tile_index + 1:02d}"
                relative_path = (
                    Path("unclassified") / "hand" / f"{candidate_id}.png"
                )
                target = root / relative_path
                Image.fromarray(patch).save(target)
                digest = sha256(target.read_bytes()).hexdigest()
                record = {
                    "schemaVersion": 1,
                    "candidateId": candidate_id,
                    "status": "unclassified",
                    "label": None,
                    "path": relative_path.as_posix(),
                    "sourceKind": "concealed_hand",
                    "sourceVideo": str(video_path),
                    "sampleIndex": sample_index,
                    "timestampSeconds": round(timestamp, 3),
                    "groupId": group_id,
                    "contextRow": context_path.relative_to(root).as_posix(),
                    "inferredVisibleTileCount": count,
                    "countInferenceResidual": round(residual, 6),
                    "tileIndex": tile_index,
                    "rowGeometryScore": round(float(result["geometryScore"]), 6),
                    "patchWidth": int(patch.shape[1]),
                    "patchHeight": int(patch.shape[0]),
                    "sharpness": round(sharpness, 6),
                    "lightFraction": round(light_fraction, 6),
                    "sha256": digest,
                    "labelPolicy": {
                        "rawUsedForExtraction": False,
                        "tileLabelAssigned": False,
                        "manualSelectionRequired": True,
                    },
                }
                manifest.write(
                    json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                    + "\n"
                )
                written += 1
        return 1, 1, written

    pending: deque[
        tuple[int, Future[tuple[str, dict[str, Any] | None]]]
    ] = deque()
    completed_frames = 0
    if append and not manifest_path.exists():
        raise FileNotFoundError(
            f"cannot append because manifest does not exist: {manifest_path}"
        )
    with (
        manifest_path.open(
            "a" if append else "w", encoding="utf-8", newline="\n"
        ) as manifest,
        ThreadPoolExecutor(max_workers=workers) as executor,
    ):
        while True:
            data = process.stdout.read(frame_bytes)
            if not data:
                break
            if len(data) != frame_bytes:
                process.kill()
                raise RuntimeError("ffmpeg returned a truncated raw frame")
            rgb = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
            sample_index = sample_index_offset + sampled_frames
            sampled_frames += 1
            pending.append(
                (
                    sample_index,
                    executor.submit(
                        _extract_frame_candidates,
                        rgb,
                        minimum_hand_score=minimum_hand_score,
                        minimum_geometry_score=minimum_geometry_score,
                        maximum_count_residual=maximum_count_residual,
                        minimum_patch_sharpness=minimum_patch_sharpness,
                        minimum_patch_light_fraction=minimum_patch_light_fraction,
                    ),
                )
            )
            if len(pending) < workers * 3:
                continue
            index, future = pending.popleft()
            status, result = future.result()
            broad_delta, row_delta, candidate_delta = write_result(
                manifest, index, status, result
            )
            broad_rows += broad_delta
            rectified_rows += row_delta
            candidate_count += candidate_delta
            completed_frames += 1
            if progress and completed_frames % 100 == 0:
                progress(completed_frames, candidate_count)
        while pending:
            index, future = pending.popleft()
            status, result = future.result()
            broad_delta, row_delta, candidate_delta = write_result(
                manifest, index, status, result
            )
            broad_rows += broad_delta
            rectified_rows += row_delta
            candidate_count += candidate_delta
            completed_frames += 1
            if progress and completed_frames % 100 == 0:
                progress(completed_frames, candidate_count)

    stderr = b""
    if process.stderr is not None:
        stderr = process.stderr.read()
    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(
            f"ffmpeg failed with exit code {return_code}: "
            f"{stderr.decode(errors='replace')}"
        )
    total_candidates = sum(
        1
        for value in unclassified.iterdir()
        if value.is_file() and value.suffix.lower() == ".png"
    )
    total_rows = sum(
        1
        for value in context_rows.iterdir()
        if value.is_file() and value.suffix.lower() in {".jpg", ".png"}
    )
    summary = {
        "schemaVersion": 1,
        "artifactType": "unlabelled_tile_training_candidates",
        "sourceVideo": str(video_path),
        "outputDirectory": str(root),
        "extractionPolicy": {
            "sampleFps": sample_fps,
            "outputWidth": width,
            "outputHeight": height,
            "workers": workers,
            "startSeconds": start_seconds,
            "append": append,
            "rawUsedForExtraction": False,
            "tileLabelsAssigned": False,
            "manualSelectionRequired": True,
        },
        "counts": {
            "sampledFramesThisRun": sampled_frames,
            "broadHandRowsThisRun": broad_rows,
            "rectifiedHandRowsThisRun": rectified_rows,
            "individualTileCandidatesThisRun": candidate_count,
            "rectifiedHandRows": total_rows,
            "individualTileCandidates": total_candidates,
            "classFolders": len(TILE_CLASS_FOLDERS),
        },
        "manifest": str(manifest_path),
    }
    (root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary
