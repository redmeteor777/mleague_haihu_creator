from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import cv2
from PIL import Image

from .artifacts import write_json_atomic
from .river_tracking import RiverLayout, detect_river_changes_for_layout


def _read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def _resolve_evidence_path(
    value: str,
    *,
    artifact_root: Path,
    action_root: Path,
) -> Path | None:
    path = Path(value)
    candidates = (
        path,
        artifact_root / path,
        action_root / path,
        Path.cwd() / path,
    )
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def _stable_pair(
    frames: list[Mapping[str, Any]],
    *,
    action_root: Path,
) -> tuple[Mapping[str, Any], Mapping[str, Any], np.ndarray, np.ndarray] | None:
    if len(frames) < 2:
        return None
    initial = frames[: max(2, (len(frames) + 1) // 2)]
    loaded = []
    for frame in initial:
        path = action_root / str(frame["image"])
        if path.is_file():
            loaded.append((frame, _read_rgb(path)))
    if len(loaded) < 2:
        return None
    pairs = []
    for left, right in zip(loaded, loaded[1:]):
        if left[1].shape != right[1].shape:
            continue
        distance = float(
            np.mean(
                np.abs(left[1].astype(np.int16) - right[1].astype(np.int16))
            )
        )
        pairs.append((distance, left, right))
    if not pairs:
        return None
    _, left, right = min(pairs, key=lambda value: value[0])
    return left[0], right[0], left[1], right[1]


def register_to_reference(
    reference_rgb: np.ndarray,
    moving_rgb: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Affine-register a later same-camera frame to the earlier geometry."""

    resized = cv2.resize(
        moving_rgb,
        (reference_rgb.shape[1], reference_rgb.shape[0]),
        interpolation=cv2.INTER_LINEAR,
    )
    reference_gray = (
        cv2.cvtColor(reference_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    )
    moving_gray = (
        cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    )
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        score, warp = cv2.findTransformECC(
            reference_gray,
            moving_gray,
            warp,
            cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5),
        )
        registered = cv2.warpAffine(
            resized,
            warp,
            (reference_rgb.shape[1], reference_rgb.shape[0]),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
    except cv2.error:
        return resized, 0.0
    return registered, float(score)


def find_later_same_camera_river_changes(
    discard_artifact: Mapping[str, Any],
    action_index: Mapping[str, Any],
    *,
    discard_artifact_path: str | Path,
    action_index_path: str | Path,
    layout: RiverLayout,
    minimum_changed_pixels: int = 80,
    maximum_revisit_seconds: float = 30.0,
    minimum_registration_score: float = 0.75,
) -> dict[str, Any]:
    """Find persistent river changes when the same camera view reappears.

    A single visual change is emitted only as a candidate.  It is not promoted
    to a resolved discard outcome here because a later revisit may include
    more than one intervening turn or small geometry drift.
    """

    if discard_artifact.get("manualLabelsUsed") is not False:
        raise ValueError("discard artifact must forbid manual labels")
    artifact_root = Path(discard_artifact_path).parent
    action_root = Path(action_index_path).parent

    by_camera_shot: dict[tuple[int, int], list[Mapping[str, Any]]] = defaultdict(list)
    for frame in action_index.get("frames", []):
        if (
            frame.get("sceneClass") == "table"
            and frame.get("cameraClass") is not None
            and frame.get("shotId") is not None
            and frame.get("timestampSeconds") is not None
            and frame.get("image") is not None
        ):
            by_camera_shot[(int(frame["cameraClass"]), int(frame["shotId"]))].append(frame)
    for frames in by_camera_shot.values():
        frames.sort(key=lambda value: float(value["timestampSeconds"]))

    observations = []
    for event in discard_artifact.get("events", []):
        if event.get("postDiscardOutcome", {}).get("kind") != "unresolved_after_context":
            continue
        camera_class = int(event["cameraClass"])
        shot_id = int(event["shotId"])
        timestamp = float(event["timestampSeconds"])
        before_value = next(
            (
                value
                for value in event.get("evidence", [])
                if value.get("role") == "before"
            ),
            None,
        )
        if before_value is None:
            continue
        before_path = _resolve_evidence_path(
            str(before_value["image"]),
            artifact_root=artifact_root,
            action_root=action_root,
        )
        if before_path is None:
            continue

        later_shots = [
            frames
            for (candidate_camera, candidate_shot), frames in by_camera_shot.items()
            if candidate_camera == camera_class
            and candidate_shot != shot_id
            and float(frames[0]["timestampSeconds"]) > timestamp
            and float(frames[0]["timestampSeconds"]) - timestamp
            <= maximum_revisit_seconds
        ]
        later_shots.sort(key=lambda frames: float(frames[0]["timestampSeconds"]))
        selected = None
        for frames in later_shots:
            selected = _stable_pair(frames, action_root=action_root)
            if selected is not None:
                break
        if selected is None:
            observations.append(
                {
                    "eventRef": event["eventRef"],
                    "status": "no_later_stable_same_camera_pair",
                    "changeCandidates": [],
                }
            )
            continue

        after_frame, confirmation_frame, after_rgb, confirmation_rgb = selected
        before_rgb = _read_rgb(before_path)
        registered_after, after_registration_score = register_to_reference(
            before_rgb, after_rgb
        )
        registered_confirmation, confirmation_registration_score = (
            register_to_reference(before_rgb, confirmation_rgb)
        )
        registration_passed = (
            after_registration_score >= minimum_registration_score
            and confirmation_registration_score >= minimum_registration_score
        )
        candidates = (
            detect_river_changes_for_layout(
            before_rgb,
            registered_after,
            layout,
            confirmation_rgb=registered_confirmation,
            minimum_changed_pixels=minimum_changed_pixels,
            )
            if registration_passed
            else []
        )
        observations.append(
            {
                "eventRef": event["eventRef"],
                "cameraClass": camera_class,
                "sourceShotId": shot_id,
                "laterShotId": int(after_frame["shotId"]),
                "revisitDelaySeconds": round(
                    float(after_frame["timestampSeconds"]) - timestamp, 6
                ),
                "beforeImage": str(before_value["image"]),
                "afterImage": str(after_frame["image"]),
                "confirmationImage": str(confirmation_frame["image"]),
                "registration": {
                    "method": "ecc_affine",
                    "afterScore": round(after_registration_score, 6),
                    "confirmationScore": round(
                        confirmation_registration_score, 6
                    ),
                    "minimumScore": minimum_registration_score,
                    "passed": registration_passed,
                },
                "changeCandidates": [value.to_dict() for value in candidates],
                "status": (
                    "registration_failed"
                    if not registration_passed
                    else (
                        "single_change_candidate"
                        if len(candidates) == 1
                        else "ambiguous_change_count"
                    )
                ),
            }
        )

    single_count = sum(
        value["status"] == "single_change_candidate" for value in observations
    )
    return {
        "schemaVersion": 1,
        "artifactType": "later_same_camera_river_change_candidates",
        "roundId": discard_artifact.get("roundId"),
        "observations": observations,
        "summary": {
            "inputUnresolvedCount": len(observations),
            "singleChangeCandidateCount": single_count,
            "notSingleCount": len(observations) - single_count,
            "status": "diagnostic_candidates_only",
        },
        "promotionPolicy": {
            "automaticallyPromoted": False,
            "reason": (
                "later camera revisit may contain intervening discards or geometry drift"
            ),
        },
        "registrationConfiguration": {
            "method": "ecc_affine",
            "minimumScore": minimum_registration_score,
        },
        "manualLabelsUsed": False,
    }


def write_later_same_camera_river_changes(
    discard_artifact: Mapping[str, Any],
    action_index: Mapping[str, Any],
    *,
    discard_artifact_path: str | Path,
    action_index_path: str | Path,
    layout: RiverLayout,
    output_path: str | Path,
    minimum_changed_pixels: int = 80,
    maximum_revisit_seconds: float = 30.0,
    minimum_registration_score: float = 0.75,
) -> Path:
    return write_json_atomic(
        output_path,
        find_later_same_camera_river_changes(
            discard_artifact,
            action_index,
            discard_artifact_path=discard_artifact_path,
            action_index_path=action_index_path,
            layout=layout,
            minimum_changed_pixels=minimum_changed_pixels,
            maximum_revisit_seconds=maximum_revisit_seconds,
            minimum_registration_score=minimum_registration_score,
        ),
    )
