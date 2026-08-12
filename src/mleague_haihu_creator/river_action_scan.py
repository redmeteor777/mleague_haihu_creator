from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

from PIL import Image
import numpy as np

from .artifacts import write_json_atomic
from .river_tracking import RiverFrame, RiverLayout, scan_river_action_sequence


def _read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def detect_discard_action_candidates(
    action_index: Mapping[str, Any],
    *,
    action_index_path: str | Path,
    layouts: Mapping[int, RiverLayout],
    minimum_changed_pixels: int = 80,
    maximum_frame_gap: int = 4,
    motion_threshold: float = 0.025,
    one_candidate_per_shot: bool = True,
    retain_motion_only: bool = True,
    retain_boundary_motion: bool = True,
) -> dict[str, Any]:
    """Detect discard placement candidates within stable indexed camera shots.

    Camera classes without a reviewed layout are skipped, not guessed.  Output
    events remain ``needs_review`` until action count, actor and tile evidence
    agree; they are nevertheless shaped for direct inclusion in a
    ``physicalTimeline`` after that review.
    """

    root = Path(action_index_path).parent
    groups: dict[tuple[int, int], list[Mapping[str, Any]]] = defaultdict(list)
    skipped_unmapped = 0
    for value in action_index.get("frames", []):
        if value.get("sceneClass") != "table":
            continue
        shot_id = value.get("shotId")
        camera_class = value.get("cameraClass")
        if shot_id is None or camera_class is None:
            continue
        camera_class = int(camera_class)
        if camera_class not in layouts:
            skipped_unmapped += 1
            continue
        groups[(int(shot_id), camera_class)].append(value)

    events = []
    candidate_number = 0
    persistent_count = 0
    motion_only_count = 0
    boundary_motion_count = 0
    shots_without_complete_motion = 0
    shots_without_complete_motion_details: list[dict[str, Any]] = []
    for (shot_id, camera_class), values in sorted(
        groups.items(),
        key=lambda item: min(float(value["timestampSeconds"]) for value in item[1]),
    ):
        values.sort(key=lambda value: int(value["index"]))
        if len(values) < 3:
            continue
        frames = [
            RiverFrame(
                frame_index=int(value["index"]),
                timestamp_seconds=float(value["timestampSeconds"]),
                rgb=_read_rgb(root / str(value["image"])),
            )
            for value in values
        ]
        by_index = {int(value["index"]): value for value in values}
        sequences = scan_river_action_sequence(
            frames,
            layouts[camera_class],
            minimum_changed_pixels=minimum_changed_pixels,
            maximum_quiet_gap=maximum_frame_gap,
            motion_threshold=motion_threshold,
            retain_motion_only=retain_motion_only,
            retain_boundary_motion=retain_boundary_motion,
        )
        if one_candidate_per_shot and sequences:
            # A broadcast close-up represents one player's turn.  Drawing and
            # hand arrangement can create several river-ROI motion episodes,
            # but the discard is the final complete episode before the cut.
            # Do not use a persistent-change preference here: a called tile
            # may disappear before confirmation.
            sequences = [sequences[-1]]
        if not sequences:
            shots_without_complete_motion += 1
            shots_without_complete_motion_details.append(
                {
                    "shotId": shot_id,
                    "cameraClass": camera_class,
                    "startSeconds": float(values[0]["timestampSeconds"]),
                    "endSeconds": float(values[-1]["timestampSeconds"]),
                    "frameCount": len(values),
                    "endImage": str(values[-1]["image"]),
                }
            )
        for sequence in sequences:
            candidate_number += 1
            before = by_index[sequence.before.frame_index]
            action = by_index[sequence.action.frame_index]
            after = (
                by_index[sequence.confirmation.frame_index]
                if sequence.confirmation is not None
                else None
            )
            event_ref = f"discard-candidate-{candidate_number:04d}"
            if sequence.detection_mode == "motion_only_boundary":
                boundary_motion_count += 1
                status = "needs_review"
            elif sequence.change_candidate is None:
                motion_only_count += 1
                status = "needs_review"
            else:
                persistent_count += 1
                status = "observed"
            events.append(
                {
                    "eventRef": event_ref,
                    "kind": "discard",
                    "timestampSeconds": sequence.action.timestamp_seconds,
                    "actorCandidates": [0, 1, 2, 3],
                    "observationStatus": status,
                    "shotId": shot_id,
                    "cameraClass": camera_class,
                    "evidence": [
                        {
                            "role": role,
                            "image": str(value["image"]),
                            "timestampSeconds": float(value["timestampSeconds"]),
                        }
                        for role, value in (
                            ("before", before),
                            ("action", action),
                            ("after", after),
                        )
                        if value is not None
                    ],
                    "evidenceComplete": sequence.has_complete_evidence,
                    "detectionMode": sequence.detection_mode,
                    "motionWindow": {
                        "startFrameIndex": sequence.motion_start_frame_index,
                        "endFrameIndex": sequence.motion_end_frame_index,
                        "peakScore": round(sequence.peak_motion_score, 6),
                    },
                    "changeCandidate": (
                        sequence.change_candidate.to_dict()
                        if sequence.change_candidate is not None
                        else None
                    ),
                }
            )
    events.sort(key=lambda value: (float(value["timestampSeconds"]), value["eventRef"]))
    for index, value in enumerate(events, start=1):
        value["eventRef"] = f"discard-candidate-{index:04d}"

    return {
        "schemaVersion": 1,
        "artifactType": "river_action_candidates",
        "roundId": action_index.get("roundId"),
        "sourceActionScan": str(Path(action_index_path)),
        "detectorConfiguration": {
            "minimumChangedPixels": minimum_changed_pixels,
            "maximumQuietGapFrames": maximum_frame_gap,
            "motionThreshold": motion_threshold,
            "oneCandidatePerShot": one_candidate_per_shot,
            "retainMotionOnly": retain_motion_only,
            "retainBoundaryMotion": retain_boundary_motion,
            "layouts": {
                str(camera_class): {
                    "changeRoi": list(layout.change_roi),
                    "patchPadding": list(layout.patch_padding),
                    "patchPaddingVariants": [
                        list(value) for value in layout.patch_padding_variants
                    ],
                    "exclusions": [list(value) for value in layout.exclusions],
                    "rejectRoiBorder": layout.reject_roi_border,
                }
                for camera_class, layout in sorted(layouts.items())
            },
        },
        "events": events,
        "summary": {
            "candidateCount": len(events),
            "persistentTileCount": persistent_count,
            "motionOnlyCount": motion_only_count,
            "boundaryMotionCount": boundary_motion_count,
            "shotsWithoutCompleteMotion": shots_without_complete_motion,
            "shotsWithoutCompleteMotionDetails": (
                shots_without_complete_motion_details
            ),
            "mappedCameraClasses": sorted(layouts),
            "mappedShotCount": len(groups),
            "skippedUnmappedTableFrames": skipped_unmapped,
            "status": "needs_review",
            "reason": (
                "visual placement candidates require actor/count review before "
                "physicalTimeline promotion"
            ),
        },
    }


def write_discard_action_candidates(
    action_index: Mapping[str, Any],
    *,
    action_index_path: str | Path,
    layouts: Mapping[int, RiverLayout],
    output_path: str | Path,
    minimum_changed_pixels: int = 80,
    maximum_frame_gap: int = 4,
    motion_threshold: float = 0.025,
    one_candidate_per_shot: bool = True,
    retain_motion_only: bool = True,
    retain_boundary_motion: bool = True,
) -> Path:
    payload = detect_discard_action_candidates(
        action_index,
        action_index_path=action_index_path,
        layouts=layouts,
        minimum_changed_pixels=minimum_changed_pixels,
        maximum_frame_gap=maximum_frame_gap,
        motion_threshold=motion_threshold,
        one_candidate_per_shot=one_candidate_per_shot,
        retain_motion_only=retain_motion_only,
        retain_boundary_motion=retain_boundary_motion,
    )
    return write_json_atomic(output_path, payload)
