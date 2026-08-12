from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np
from PIL import Image

from .artifacts import write_json_atomic
from .river_tracking import (
    NewRiverTileCandidate,
    RiverLayout,
    river_tile_patch_boxes,
)


def _read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def _resolve_path(value: str, *roots: Path) -> Path | None:
    path = Path(value)
    candidates = (path, *(root / path for root in roots), Path.cwd() / path)
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def _light_fraction(rgb: np.ndarray, box: tuple[int, int, int, int]) -> float:
    left, top, right, bottom = box
    crop = rgb[top:bottom, left:right]
    if crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    mask = (hsv[:, :, 2] >= 145) & (hsv[:, :, 1] <= 120)
    return float(np.mean(mask))


def _normalized_box(
    box: tuple[int, int, int, int], shape: tuple[int, ...]
) -> tuple[float, float, float, float]:
    height, width = shape[:2]
    return (
        box[0] / width,
        box[1] / height,
        box[2] / width,
        box[3] / height,
    )


def _pixel_box(
    box: tuple[float, float, float, float], shape: tuple[int, ...]
) -> tuple[int, int, int, int]:
    height, width = shape[:2]
    left = max(0, min(width - 1, round(box[0] * width)))
    top = max(0, min(height - 1, round(box[1] * height)))
    right = max(left + 1, min(width, round(box[2] * width)))
    bottom = max(top + 1, min(height, round(box[3] * height)))
    return left, top, right, bottom


def _center_distance(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> float:
    left_center = ((left[0] + left[2]) / 2, (left[1] + left[3]) / 2)
    right_center = ((right[0] + right[2]) / 2, (right[1] + right[3]) / 2)
    return float(np.hypot(left_center[0] - right_center[0], left_center[1] - right_center[1]))


def _event_slot_box(
    event: Mapping[str, Any],
    *,
    artifact_root: Path,
    action_root: Path,
    layout: RiverLayout,
) -> tuple[float, float, float, float] | None:
    candidate_value = event.get("changeCandidate")
    if not isinstance(candidate_value, Mapping):
        return None
    raw_box = candidate_value.get("box")
    if not isinstance(raw_box, list) or len(raw_box) != 4:
        return None
    evidence = next(
        (
            value
            for value in event.get("evidence", [])
            if value.get("role") in {"after", "action", "before"}
            and value.get("image")
        ),
        None,
    )
    if evidence is None:
        return None
    image_path = _resolve_path(
        str(evidence["image"]), artifact_root, action_root
    )
    if image_path is None:
        return None
    rgb = _read_rgb(image_path)
    candidate = NewRiverTileCandidate(
        box=tuple(int(value) for value in raw_box),
        changed_pixels=int(candidate_value.get("changedPixels", 0)),
        fill_ratio=float(candidate_value.get("fillRatio", 0.0)),
        score=float(candidate_value.get("score", 0.0)),
    )
    patch_boxes = river_tile_patch_boxes(candidate, rgb.shape, layout)
    normalized = _normalized_box(patch_boxes[0], rgb.shape)
    width = normalized[2] - normalized[0]
    height = normalized[3] - normalized[1]
    if not (0.01 <= width <= 0.12 and 0.01 <= height <= 0.12):
        return None
    return normalized


def _slot_assignments(
    events: list[Mapping[str, Any]],
    *,
    artifact_root: Path,
    action_root: Path,
    layout: RiverLayout,
    maximum_center_distance: float,
) -> tuple[dict[str, str], dict[str, tuple[float, float, float, float]]]:
    assignments: dict[str, str] = {}
    slots: dict[str, tuple[float, float, float, float]] = {}
    by_camera: dict[int, list[str]] = defaultdict(list)
    for event in sorted(events, key=lambda value: float(value["timestampSeconds"])):
        box = _event_slot_box(
            event,
            artifact_root=artifact_root,
            action_root=action_root,
            layout=layout,
        )
        if box is None or event.get("cameraClass") is None:
            continue
        camera = int(event["cameraClass"])
        candidates = [
            (_center_distance(box, slots[slot_ref]), slot_ref)
            for slot_ref in by_camera[camera]
        ]
        if candidates and min(candidates)[0] <= maximum_center_distance:
            slot_ref = min(candidates)[1]
        else:
            slot_ref = f"camera-{camera}-slot-{len(by_camera[camera]) + 1:02d}"
            by_camera[camera].append(slot_ref)
            slots[slot_ref] = box
        assignments[str(event["eventRef"])] = slot_ref
    return assignments, slots


def _stable_slot_observations(
    frames: list[Mapping[str, Any]],
    *,
    action_root: Path,
    slot_box: tuple[float, float, float, float],
    timestamp: float,
    before: bool,
    maximum_seconds: float,
    maximum_pair_difference: float,
) -> list[dict[str, Any]]:
    by_shot: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for frame in frames:
        value = float(frame["timestampSeconds"])
        distance = timestamp - value if before else value - timestamp
        if 0.20 <= distance <= maximum_seconds:
            by_shot[int(frame["shotId"])].append(frame)
    observations = []
    for shot_frames in by_shot.values():
        shot_frames.sort(key=lambda value: float(value["timestampSeconds"]))
        loaded = []
        for frame in shot_frames:
            path = action_root / str(frame["image"])
            if path.is_file():
                loaded.append((frame, path, _read_rgb(path)))
        best = None
        for left, right in zip(loaded, loaded[1:]):
            if left[2].shape != right[2].shape:
                continue
            pixel_box = _pixel_box(slot_box, left[2].shape)
            left_crop = left[2][pixel_box[1] : pixel_box[3], pixel_box[0] : pixel_box[2]]
            right_crop = right[2][pixel_box[1] : pixel_box[3], pixel_box[0] : pixel_box[2]]
            difference = float(
                np.mean(
                    np.abs(
                        left_crop.astype(np.int16) - right_crop.astype(np.int16)
                    )
                )
            )
            if difference > maximum_pair_difference:
                continue
            score = min(
                _light_fraction(left[2], pixel_box),
                _light_fraction(right[2], pixel_box),
            )
            candidate = {
                "shotId": int(left[0]["shotId"]),
                "timestampSeconds": float(left[0]["timestampSeconds"]),
                "image": str(left[0]["image"]),
                "confirmationImage": str(right[0]["image"]),
                "lightFraction": round(score, 6),
                "pairDifference": round(difference, 6),
            }
            if best is None or difference < best[0]:
                best = (difference, candidate)
        if best is not None:
            observations.append(best[1])
    observations.sort(key=lambda value: float(value["timestampSeconds"]))
    return observations


def track_unresolved_river_slot_occupancy(
    discard_artifact: Mapping[str, Any],
    action_index: Mapping[str, Any],
    *,
    discard_artifact_path: str | Path,
    action_index_path: str | Path,
    layout: RiverLayout,
    maximum_observation_seconds: float = 30.0,
    empty_maximum_light_fraction: float = 0.18,
    occupied_minimum_light_fraction: float = 0.45,
    maximum_stable_pair_difference: float = 10.0,
    maximum_slot_center_distance: float = 0.035,
) -> dict[str, Any]:
    """Observe per-slot occupancy without treating the event as its own proof.

    A target is promoted only when independently sampled stable frames contain
    an empty observation before it and an occupied observation after it, and no
    other event assigned to the same spatial slot occurs between those two
    observations.  Merely applying the target event to an in-memory state does
    not establish occupancy.
    """

    if discard_artifact.get("manualLabelsUsed") is not False:
        raise ValueError("discard artifact must explicitly forbid manual labels")
    action_manual_labels = action_index.get("manualLabelsUsed")
    if action_manual_labels not in {None, False}:
        raise ValueError("action index must not contain manual labels")
    if action_index.get("artifactType") != "action_scan_index":
        raise ValueError("action index must be an action_scan_index artifact")
    if not 0 <= empty_maximum_light_fraction < occupied_minimum_light_fraction <= 1:
        raise ValueError("empty and occupied thresholds must be ordered")

    artifact_root = Path(discard_artifact_path).parent
    action_root = Path(action_index_path).parent
    events = [dict(value) for value in discard_artifact.get("events", [])]
    resolved_kinds = {"river_persisted", "removed_by_call"}
    fixed = [
        value
        for value in events
        if value.get("postDiscardOutcome", {}).get("kind") in resolved_kinds
    ]
    unresolved = [
        value
        for value in events
        if value.get("postDiscardOutcome", {}).get("kind")
        == "unresolved_after_context"
    ]
    assignments, slots = _slot_assignments(
        events,
        artifact_root=artifact_root,
        action_root=action_root,
        layout=layout,
        maximum_center_distance=maximum_slot_center_distance,
    )
    frames_by_camera: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for frame in action_index.get("frames", []):
        if (
            frame.get("sceneClass") == "table"
            and frame.get("cameraClass") is not None
            and frame.get("shotId") is not None
            and frame.get("timestampSeconds") is not None
            and frame.get("image") is not None
        ):
            frames_by_camera[int(frame["cameraClass"])].append(frame)

    observations = []
    for event in unresolved:
        event_ref = str(event["eventRef"])
        slot_ref = assignments.get(event_ref)
        if slot_ref is None:
            observations.append(
                {
                    "eventRef": event_ref,
                    "status": "unresolved",
                    "reason": "event has no independently observable slot geometry",
                }
            )
            continue
        camera = int(event["cameraClass"])
        timestamp = float(event["timestampSeconds"])
        slot_box = slots[slot_ref]
        frames = frames_by_camera.get(camera, [])
        before_values = _stable_slot_observations(
            frames,
            action_root=action_root,
            slot_box=slot_box,
            timestamp=timestamp,
            before=True,
            maximum_seconds=maximum_observation_seconds,
            maximum_pair_difference=maximum_stable_pair_difference,
        )
        after_values = _stable_slot_observations(
            frames,
            action_root=action_root,
            slot_box=slot_box,
            timestamp=timestamp,
            before=False,
            maximum_seconds=maximum_observation_seconds,
            maximum_pair_difference=maximum_stable_pair_difference,
        )
        empty_before = [
            value
            for value in before_values
            if value["lightFraction"] <= empty_maximum_light_fraction
        ]
        occupied_after = [
            value
            for value in after_values
            if value["lightFraction"] >= occupied_minimum_light_fraction
        ]
        selected_before = empty_before[-1] if empty_before else None
        selected_after = occupied_after[0] if occupied_after else None
        interfering = []
        if selected_before is not None and selected_after is not None:
            start = float(selected_before["timestampSeconds"])
            end = float(selected_after["timestampSeconds"])
            interfering = [
                str(value["eventRef"])
                for value in events
                if str(value["eventRef"]) != event_ref
                and assignments.get(str(value["eventRef"])) == slot_ref
                and start < float(value["timestampSeconds"]) <= end
            ]
        resolved = (
            selected_before is not None
            and selected_after is not None
            and not interfering
        )
        observations.append(
            {
                "eventRef": event_ref,
                "cameraClass": camera,
                "slotRef": slot_ref,
                "slotBoxNormalized": [round(value, 6) for value in slot_box],
                "status": (
                    "slot_occupancy_increase_observed" if resolved else "unresolved"
                ),
                "beforeObservation": selected_before,
                "afterObservation": selected_after,
                "interferingEventRefs": interfering,
                "reason": (
                    "stable single-frame occupancy changed from empty to occupied "
                    "without another event assigned to the slot"
                    if resolved
                    else "independent empty-to-occupied slot observations are insufficient or ambiguous"
                ),
            }
        )

    observed_count = sum(
        value["status"] == "slot_occupancy_increase_observed"
        for value in observations
    )
    return {
        "schemaVersion": 1,
        "artifactType": "river_slot_occupancy_sequence",
        "roundId": discard_artifact.get("roundId"),
        "sourceDiscardArtifact": str(discard_artifact_path),
        "sourceActionIndex": str(action_index_path),
        "inputProvenance": {
            "actionIndexManualLabelsUsed": action_manual_labels,
            "legacyActionIndexWithoutManualLabelsField": (
                action_manual_labels is None
            ),
        },
        "fixedResolvedEventRefs": [str(value["eventRef"]) for value in fixed],
        "slots": [
            {
                "slotRef": slot_ref,
                "normalizedBox": [round(value, 6) for value in box],
            }
            for slot_ref, box in sorted(slots.items())
        ],
        "observations": observations,
        "summary": {
            "inputEventCount": len(events),
            "fixedResolvedCount": len(fixed),
            "inputUnresolvedCount": len(unresolved),
            "slotOccupancyIncreaseObservedCount": observed_count,
            "stillUnresolvedCount": len(unresolved) - observed_count,
            "fixedEventsModifiedCount": 0,
            "status": "observed",
        },
        "configuration": {
            "maximumObservationSeconds": maximum_observation_seconds,
            "emptyMaximumLightFraction": empty_maximum_light_fraction,
            "occupiedMinimumLightFraction": occupied_minimum_light_fraction,
            "maximumStablePairDifference": maximum_stable_pair_difference,
            "maximumSlotCenterDistance": maximum_slot_center_distance,
        },
        "promotionPolicy": {
            "eventSelfApplicationIsEvidence": False,
            "requiresIndependentBeforeAndAfterOccupancy": True,
            "requiresNoInterveningSameSlotEvent": True,
        },
        "manualLabelsUsed": False,
        "automaticEvaluationEligible": True,
        "goalDecisionEligible": False,
    }


def write_unresolved_river_slot_occupancy(
    discard_artifact: Mapping[str, Any],
    action_index: Mapping[str, Any],
    *,
    discard_artifact_path: str | Path,
    action_index_path: str | Path,
    layout: RiverLayout,
    output_path: str | Path,
) -> Path:
    return write_json_atomic(
        output_path,
        track_unresolved_river_slot_occupancy(
            discard_artifact,
            action_index,
            discard_artifact_path=discard_artifact_path,
            action_index_path=action_index_path,
            layout=layout,
        ),
    )
