from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image

from .action_scan import (
    _signature,
    camera_visual_distance,
    extract_action_interval_frames,
)
from .artifacts import write_json_atomic
from .river_tracking import (
    RiverActionObservation,
    RiverFrame,
    RiverLayout,
    scan_river_action_sequence,
)


def split_camera_segments(
    frames: list[RiverFrame],
    *,
    cut_threshold: float,
) -> list[list[RiverFrame]]:
    """Split a fine-scan window without treating local hand motion as a cut."""

    if not 0.0 < cut_threshold <= 1.0:
        raise ValueError("cut_threshold must be between zero and one")
    if not frames:
        return []
    signatures = [_signature(frame.rgb) for frame in frames]
    result: list[list[RiverFrame]] = [[frames[0]]]
    for index in range(1, len(frames)):
        if (
            camera_visual_distance(signatures[index - 1], signatures[index])
            > cut_threshold
        ):
            result.append([frames[index]])
        else:
            result[-1].append(frames[index])
    return result


def choose_refined_observation(
    observations: list[RiverActionObservation],
    *,
    coarse_timestamp_seconds: float,
) -> RiverActionObservation | None:
    if not observations:
        return None
    return min(
        observations,
        key=lambda value: (
            abs(value.action.timestamp_seconds - coarse_timestamp_seconds),
            0 if value.has_complete_evidence else 1,
            0 if value.change_candidate is not None else 1,
        ),
    )


def _segment_near_timestamp(
    segments: list[list[RiverFrame]],
    timestamp_seconds: float,
) -> list[RiverFrame]:
    if not segments:
        return []
    containing = [
        value
        for value in segments
        if value[0].timestamp_seconds
        <= timestamp_seconds
        <= value[-1].timestamp_seconds
    ]
    if containing:
        return max(containing, key=len)
    return min(
        segments,
        key=lambda value: min(
            abs(value[0].timestamp_seconds - timestamp_seconds),
            abs(value[-1].timestamp_seconds - timestamp_seconds),
        ),
    )


def _evidence(
    observation: RiverActionObservation,
    *,
    output_root: Path,
    path_by_index: Mapping[int, Path],
) -> list[dict[str, Any]]:
    values = (
        ("before", observation.before),
        ("action", observation.action),
        ("after", observation.confirmation),
    )
    result = []
    for role, frame in values:
        if frame is None:
            continue
        path = path_by_index[frame.frame_index]
        result.append(
            {
                "role": role,
                "image": path.relative_to(output_root).as_posix(),
                "timestampSeconds": round(frame.timestamp_seconds, 6),
            }
        )
    return result


def refresh_refinement_summary(result: dict[str, Any]) -> None:
    """Synchronize aggregate evidence counts with the refined event list."""

    events = list(result.get("events", []))
    required_roles = {"before", "action", "after"}
    summary = result.setdefault("summary", {})
    summary["candidateCount"] = len(events)
    summary["completeEvidenceCount"] = sum(
        value.get("evidenceComplete") is True for value in events
    )
    summary["threeRoleEvidenceCount"] = sum(
        required_roles
        <= {
            evidence.get("role")
            for evidence in value.get("evidence", [])
        }
        for value in events
    )


def prefer_richer_partial_evidence(
    event: dict[str, Any],
    *,
    evidence: list[dict[str, Any]],
    timestamp_seconds: float,
    detection_mode: str,
) -> bool:
    """Keep a fine-scan partial result when it adds physical action roles."""

    core_roles = {"before", "action", "after"}
    current_roles = {
        value.get("role") for value in event.get("evidence", [])
    } & core_roles
    refined_roles = {value.get("role") for value in evidence} & core_roles
    if len(refined_roles) <= len(current_roles):
        return False
    event["timestampSeconds"] = round(timestamp_seconds, 6)
    refined_roles_all = {value.get("role") for value in evidence}
    carried = [
        value
        for value in event.get("evidence", [])
        if value.get("role") not in refined_roles_all
    ]
    event["evidence"] = [*evidence, *carried]
    event["detectionMode"] = detection_mode
    event["observationStatus"] = "needs_review"
    return True


def refine_boundary_action_candidates(
    video_path: str | Path,
    coarse_artifact: Mapping[str, Any],
    *,
    layouts: Mapping[int, RiverLayout],
    output_dir: str | Path,
    fps: float = 30.0,
    width: int = 640,
    padding_seconds: float = 0.75,
    cut_threshold: float = 0.20,
    motion_threshold: float = 0.004,
    maximum_quiet_gap: int = 15,
    minimum_changed_pixels: int = 80,
    force: bool = False,
) -> dict[str, Any]:
    """Fine-scan incomplete coarse events and upgrade only complete evidence.

    The coarse event is never deleted when refinement fails.  This makes
    missing post-action evidence explicit and prevents a called discard or a
    cut-at-placement from disappearing merely because a stable tile was not
    available at 8 fps.
    """

    if fps <= 0 or fps > 60:
        raise ValueError("refinement fps must be between zero and 60")
    if padding_seconds <= 0:
        raise ValueError("padding_seconds must be positive")

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    result = deepcopy(dict(coarse_artifact))
    refined_count = 0
    upgraded_count = 0
    unresolved_count = 0
    partial_evidence_upgraded_count = 0

    for event in result.get("events", []):
        if event.get("evidenceComplete", False):
            continue
        camera_class = int(event["cameraClass"])
        layout = layouts.get(camera_class)
        if layout is None:
            event["refinement"] = {
                "status": "unmapped_camera_class",
                "cameraClass": camera_class,
            }
            unresolved_count += 1
            continue

        refined_count += 1
        timestamp = float(event["timestampSeconds"])
        start = max(0.0, timestamp - padding_seconds)
        end = timestamp + padding_seconds
        event_root = root / str(event["eventRef"])
        paths, _ = extract_action_interval_frames(
            video_path,
            event_root / "frames",
            start_seconds=start,
            end_seconds=end,
            fps=fps,
            width=width,
            force=force,
        )
        frames = []
        path_by_index: dict[int, Path] = {}
        for index, path in enumerate(paths):
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB"))
            frame = RiverFrame(index, start + index / fps, rgb)
            frames.append(frame)
            path_by_index[index] = path

        segment = _segment_near_timestamp(
            split_camera_segments(frames, cut_threshold=cut_threshold),
            timestamp,
        )
        observations = scan_river_action_sequence(
            segment,
            layout,
            motion_threshold=motion_threshold,
            maximum_quiet_gap=maximum_quiet_gap,
            minimum_changed_pixels=minimum_changed_pixels,
            retain_motion_only=True,
            retain_boundary_motion=True,
        )
        selected = choose_refined_observation(
            observations,
            coarse_timestamp_seconds=timestamp,
        )
        if selected is None:
            event["refinement"] = {
                "status": "no_motion_episode",
                "fps": fps,
                "window": [round(start, 6), round(end, 6)],
            }
            unresolved_count += 1
            continue

        event["refinement"] = {
            "status": (
                "complete"
                if selected.has_complete_evidence
                else "boundary_incomplete"
            ),
            "fps": fps,
            "window": [round(start, 6), round(end, 6)],
            "detectionMode": selected.detection_mode,
            "peakMotionScore": round(selected.peak_motion_score, 6),
        }
        selected_evidence = _evidence(
            selected,
            output_root=root,
            path_by_index=path_by_index,
        )
        if not selected.has_complete_evidence:
            event["refinement"]["evidence"] = selected_evidence
            if prefer_richer_partial_evidence(
                event,
                evidence=selected_evidence,
                timestamp_seconds=selected.action.timestamp_seconds,
                detection_mode=selected.detection_mode,
            ):
                partial_evidence_upgraded_count += 1
            unresolved_count += 1
            continue

        event["timestampSeconds"] = round(
            selected.action.timestamp_seconds, 6
        )
        event["evidence"] = selected_evidence
        event["evidenceComplete"] = True
        event["detectionMode"] = selected.detection_mode
        event["changeCandidate"] = (
            selected.change_candidate.to_dict()
            if selected.change_candidate is not None
            else None
        )
        event["observationStatus"] = (
            "observed"
            if selected.change_candidate is not None
            else "needs_review"
        )
        upgraded_count += 1

    result["artifactType"] = "refined_river_action_candidates"
    result["sourceCoarseArtifactType"] = coarse_artifact.get("artifactType")
    result["refinementConfiguration"] = {
        "fps": fps,
        "width": width,
        "paddingSeconds": padding_seconds,
        "cutThreshold": cut_threshold,
        "motionThreshold": motion_threshold,
        "maximumQuietGapFrames": maximum_quiet_gap,
        "minimumChangedPixels": minimum_changed_pixels,
        "cameraClasses": sorted(layouts),
    }
    result["refinementSummary"] = {
        "requestedCount": refined_count,
        "upgradedToCompleteEvidenceCount": upgraded_count,
        "unresolvedCount": unresolved_count,
        "partialEvidenceUpgradedCount": partial_evidence_upgraded_count,
    }
    refresh_refinement_summary(result)
    return result


def write_refined_boundary_action_candidates(
    video_path: str | Path,
    coarse_artifact: Mapping[str, Any],
    *,
    layouts: Mapping[int, RiverLayout],
    output_dir: str | Path,
    output_path: str | Path,
    **kwargs: Any,
) -> Path:
    payload = refine_boundary_action_candidates(
        video_path,
        coarse_artifact,
        layouts=layouts,
        output_dir=output_dir,
        **kwargs,
    )
    return write_json_atomic(output_path, payload)
