from __future__ import annotations

from collections import defaultdict
from itertools import permutations
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image

from .artifacts import write_json_atomic
from .nameplate_classifier import extract_nameplate_patch, nameplate_descriptor
from .nameplate_clustering import cluster_nameplate_descriptors
from .participant_panel import validate_participant_artifact
from .physical_nameplate_ocr import read_physical_nameplate
from .player_panel import (
    extract_normalized_patch,
    player_panel_presence_score,
    rank_rail_seats,
    seat_colour_prototypes,
    team_colour_descriptor,
)
from .river_action_scan import detect_discard_action_candidates
from .river_tracking import RiverLayout
from .season_profile import BroadcastVisionProfile


def select_stable_table_camera_classes(
    action_index: Mapping[str, Any],
    profile: BroadcastVisionProfile,
) -> tuple[list[int], list[dict[str, Any]]]:
    """Select stable recurring table views without reviewed class labels."""

    frames_by_class: dict[int, int] = defaultdict(int)
    shots_by_class: dict[int, set[int]] = defaultdict(set)
    for frame in action_index.get("frames", []):
        camera_class = frame.get("cameraClass")
        shot_id = frame.get("shotId")
        if (
            frame.get("sceneClass") != "table"
            or camera_class is None
            or shot_id is None
        ):
            continue
        camera_class = int(camera_class)
        frames_by_class[camera_class] += 1
        shots_by_class[camera_class].add(int(shot_id))

    diagnostics: list[dict[str, Any]] = []
    selected: list[int] = []
    for camera_class in sorted(frames_by_class):
        frame_count = frames_by_class[camera_class]
        shot_count = len(shots_by_class[camera_class])
        mean_frames = frame_count / shot_count
        is_selected = (
            frame_count >= profile.minimum_camera_class_frames
            and shot_count >= profile.minimum_camera_class_shots
            and mean_frames >= profile.minimum_mean_frames_per_shot
        )
        diagnostics.append(
            {
                "cameraClass": camera_class,
                "frameCount": frame_count,
                "shotCount": shot_count,
                "minimumShotCount": profile.minimum_camera_class_shots,
                "meanFramesPerShot": round(mean_frames, 4),
                "selected": is_selected,
            }
        )
        if is_selected:
            selected.append(camera_class)
    return selected, diagnostics


def detect_automatic_discard_candidates(
    action_index: Mapping[str, Any],
    *,
    action_index_path: str | Path,
    participants: Mapping[str, Any],
    next_round_participants: Mapping[str, Any] | None = None,
    identity_evidence_dir: str | Path,
    profile: BroadcastVisionProfile,
    minimum_changed_pixels: int = 80,
    maximum_frame_gap: int = 4,
    motion_threshold: float = 0.025,
) -> dict[str, Any]:
    """Run river action detection using only versioned and derived inputs."""

    participant_gate = validate_participant_artifact(participants)
    if not participant_gate["gatePassed"]:
        return {
            "schemaVersion": 1,
            "artifactType": "automatic_river_action_candidates",
            "events": [],
            "summary": {
                "candidateCount": 0,
                "status": "failed",
                "reason": "participant identity gate is closed",
            },
            "participantGate": participant_gate,
            "manualLabelsUsed": False,
        }

    payload = detect_automatic_discard_motion_candidates(
        action_index,
        action_index_path=action_index_path,
        profile=profile,
        minimum_changed_pixels=minimum_changed_pixels,
        maximum_frame_gap=maximum_frame_gap,
        motion_threshold=motion_threshold,
    )
    payload["artifactType"] = "automatic_river_action_candidates"
    _attach_automatic_panel_seats(
        payload,
        action_index=action_index,
        action_index_path=action_index_path,
        participants=participants,
        identity_evidence_dir=identity_evidence_dir,
        profile=profile,
    )
    identity_mapping_gate = payload.get("participantIdentityMappingGate", {})
    if identity_mapping_gate.get("gatePassed") is not True:
        payload["summary"]["status"] = "failed"
        payload["summary"]["reason"] = (
            "participant identity could not be mapped to all four seats"
        )
        payload["participantGate"] = participant_gate
        return payload
    _deduplicate_short_same_actor_turn_fragments(
        payload, action_index=action_index
    )
    if next_round_participants is not None:
        _suppress_terminal_tsumo_motion(
            payload,
            current_participants=participants,
            next_round_participants=next_round_participants,
            action_index=action_index,
        )
    _flag_consecutive_same_actor_candidates(payload)
    within_physical_bound = apply_discard_action_upper_bound_gate(payload)
    if within_physical_bound:
        payload["summary"]["status"] = (
            "observed" if payload["events"] else "failed"
        )
        payload["summary"]["reason"] = (
            "automatic candidates generated from versioned broadcast geometry"
            if payload["events"]
            else "no automatic discard candidates were detected"
        )
    payload["participantGate"] = participant_gate
    return payload


def detect_automatic_discard_motion_candidates(
    action_index: Mapping[str, Any],
    *,
    action_index_path: str | Path,
    profile: BroadcastVisionProfile,
    minimum_changed_pixels: int = 80,
    maximum_frame_gap: int = 4,
    motion_threshold: float = 0.025,
) -> dict[str, Any]:
    """Detect physical discard motions without resolving the acting player.

    This is the independently evaluable motion-detection stage.  Participant
    OCR, nameplate classification and seat assignment are deliberately absent;
    every event keeps all four seats as candidates until a later enrichment
    stage resolves its actor.
    """

    selected, diagnostics = select_stable_table_camera_classes(
        action_index, profile
    )
    layout = RiverLayout(
        change_roi=profile.river_roi,
        patch_padding=(0.0, 0.0, 0.0, 0.0),
    )
    payload = detect_discard_action_candidates(
        action_index,
        action_index_path=action_index_path,
        layouts={value: layout for value in selected},
        minimum_changed_pixels=minimum_changed_pixels,
        maximum_frame_gap=maximum_frame_gap,
        motion_threshold=motion_threshold,
    )
    payload["artifactType"] = "automatic_discard_motion_candidates"
    payload["automaticSelection"] = {
        "profileId": profile.profile_id,
        "method": "stable_table_camera_class_statistics",
        "cameraClasses": diagnostics,
        "selectedCameraClasses": selected,
        "manualLabelsUsed": False,
    }
    _deduplicate_boundary_fragments(payload)
    _recover_isolated_empty_shot_boundaries(payload)
    _deduplicate_cross_shot_fragments(payload, action_index=action_index)
    _attach_cross_shot_after_context(payload, action_index=action_index)
    _refresh_motion_summary(payload)
    gate_passed = apply_discard_action_upper_bound_gate(payload)
    if gate_passed:
        payload["summary"]["status"] = (
            "observed" if payload["events"] else "failed"
        )
        payload["summary"]["reason"] = (
            "automatic physical discard-motion candidates generated"
            if payload["events"]
            else "no automatic discard-motion candidates were detected"
        )
    payload["manualLabelsUsed"] = False
    payload["automaticEvaluationEligible"] = True
    payload["goalDecisionEligible"] = False
    return payload


def _refresh_motion_summary(payload: dict[str, Any]) -> None:
    """Recompute counters after automatic suppression and recovery."""

    events = list(payload.get("events", []))
    modes = [value.get("detectionMode") for value in events]
    required_roles = {"before", "action", "after"}
    payload["summary"].update(
        {
            "candidateCount": len(events),
            "persistentTileCount": modes.count("persistent_tile"),
            "motionOnlyCount": modes.count("motion_only"),
            "boundaryMotionCount": modes.count("motion_only_boundary"),
            "recoveredBoundaryCount": modes.count(
                "isolated_empty_shot_boundary"
            ),
            "completeEvidenceCount": sum(
                value.get("evidenceComplete") is True for value in events
            ),
            "threeRoleEvidenceCount": sum(
                required_roles
                <= {
                    evidence.get("role")
                    for evidence in value.get("evidence", [])
                }
                for value in events
            ),
        }
    )


def apply_discard_action_upper_bound_gate(
    payload: dict[str, Any], *, maximum_discard_actions: int = 70
) -> bool:
    """Reject promotion of a candidate set above mahjong's hard ceiling.

    Calls change which player discards but do not increase the number of live
    wall turns.  A kan consumes an extra replacement tile and lowers, rather
    than raises, the maximum.  Therefore 70 is a conservative bound even when
    kan count is still unknown.
    """

    count = len(payload.get("events", []))
    exceeded = count > maximum_discard_actions
    payload.setdefault("summary", {})["discardActionUpperBound"] = (
        maximum_discard_actions
    )
    payload["summary"]["discardActionUpperBoundExceeded"] = exceeded
    payload["summary"]["candidatePromotionEligible"] = False
    payload["summary"]["boundaryDecisionEligible"] = False
    if exceeded:
        payload["summary"]["status"] = "failed"
        payload["summary"]["reason"] = (
            f"candidate count {count} exceeds the physical discard-action "
            f"upper bound {maximum_discard_actions}; the candidate set contains "
            "at least one false positive, duplicate, or additional-round event. "
            "This gate does not identify which cause applies"
        )
    return not exceeded


def _deduplicate_cross_shot_fragments(
    payload: dict[str, Any],
    *,
    action_index: Mapping[str, Any],
    maximum_candidate_gap_seconds: float = 2.10,
    maximum_previous_to_shot_end_seconds: float = 0.75,
    maximum_current_from_shot_start_seconds: float = 0.25,
    maximum_isolated_pair_gap_seconds: float = 2.00,
    maximum_isolated_to_motion_gap_seconds: float = 1.25,
    maximum_motion_from_shot_start_seconds: float = 0.50,
) -> None:
    """Merge one discard split across adjacent broadcast shots.

    Before actor resolution, only candidates from the same camera class may be
    merged.  Temporal proximity across different camera classes is not enough:
    the cut can be the transition from one player's discard to the next
    player's action.  Cross-camera fragments are deferred to the later
    actor-resolved deduplication stage.
    """

    shot_bounds: dict[int, tuple[float, float, int]] = {}
    grouped: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for frame in action_index.get("frames", []):
        if (
            frame.get("shotId") is None
            or frame.get("cameraClass") is None
            or frame.get("timestampSeconds") is None
        ):
            continue
        grouped[int(frame["shotId"])].append(frame)
    for shot_id, frames in grouped.items():
        timestamps = [float(value["timestampSeconds"]) for value in frames]
        shot_bounds[shot_id] = (
            min(timestamps),
            max(timestamps),
            int(frames[0]["cameraClass"]),
        )

    events = list(payload.get("events", []))
    kept: list[dict[str, Any]] = []
    suppressed: list[dict[str, Any]] = []
    for current in events:
        if not kept:
            kept.append(current)
            continue
        previous = kept[-1]
        previous_bounds = shot_bounds.get(int(previous.get("shotId", -1)))
        current_bounds = shot_bounds.get(int(current.get("shotId", -1)))
        if previous_bounds is None or current_bounds is None:
            kept.append(current)
            continue

        gap = (
            float(current["timestampSeconds"])
            - float(previous["timestampSeconds"])
        )
        previous_to_end = (
            previous_bounds[1] - float(previous["timestampSeconds"])
        )
        current_from_start = (
            float(current["timestampSeconds"]) - current_bounds[0]
        )
        same_camera_class = previous_bounds[2] == current_bounds[2]
        cut_start_fragment = (
            0.0 <= gap <= maximum_candidate_gap_seconds
            and same_camera_class
            and previous_to_end <= maximum_previous_to_shot_end_seconds
            and current_from_start <= maximum_current_from_shot_start_seconds
            and int(previous.get("shotId", -1))
            != int(current.get("shotId", -1))
        )
        isolated_same_camera_fragments = (
            0.0 <= gap <= maximum_isolated_pair_gap_seconds
            and previous.get("detectionMode")
            == "isolated_empty_shot_boundary"
            and current.get("detectionMode")
            == "isolated_empty_shot_boundary"
            and same_camera_class
            and previous_to_end <= maximum_previous_to_shot_end_seconds
            and (
                current_bounds[1] - float(current["timestampSeconds"])
                <= maximum_previous_to_shot_end_seconds
            )
        )
        isolated_then_observed_motion = (
            0.0 <= gap <= maximum_isolated_to_motion_gap_seconds
            and previous.get("detectionMode")
            == "isolated_empty_shot_boundary"
            and current.get("motionWindow") is not None
            and same_camera_class
            and previous_to_end <= maximum_previous_to_shot_end_seconds
            and current_from_start <= maximum_motion_from_shot_start_seconds
        )
        if not (
            cut_start_fragment
            or isolated_same_camera_fragments
            or isolated_then_observed_motion
        ):
            kept.append(current)
            continue

        preferred = (
            current
            if _event_strength(current) > _event_strength(previous)
            else previous
        )
        rejected = previous if preferred is current else current
        merged_refs = list(preferred.get("mergedEventRefs", []))
        for event in (previous, current):
            for event_ref in [event.get("eventRef"), *event.get("mergedEventRefs", [])]:
                if event_ref is not None and event_ref not in merged_refs:
                    merged_refs.append(event_ref)
        preferred["mergedEventRefs"] = merged_refs
        preferred["crossShotMerge"] = {
            "reason": (
                "cut_start_fragment"
                if cut_start_fragment
                else "isolated_same_camera_fragments"
                if isolated_same_camera_fragments
                else "isolated_then_observed_motion"
            ),
            "candidateGapSeconds": round(gap, 6),
            "previousToShotEndSeconds": round(previous_to_end, 6),
            "currentFromShotStartSeconds": round(current_from_start, 6),
            "manualLabelsUsed": False,
        }
        kept[-1] = preferred
        suppressed.append(
            {
                "eventRef": rejected.get("eventRef"),
                "retainedEventRef": preferred.get("eventRef"),
                "reason": preferred["crossShotMerge"]["reason"],
            }
        )

    for number, event in enumerate(kept, start=1):
        event["eventRef"] = f"discard-candidate-{number:04d}"
    payload["events"] = kept
    payload["automaticCrossShotDeduplication"] = {
        "method": "same_camera_shot_end_then_cut_start_or_isolated_pair",
        "configuration": {
            "maximumCandidateGapSeconds": maximum_candidate_gap_seconds,
            "maximumPreviousToShotEndSeconds": (
                maximum_previous_to_shot_end_seconds
            ),
            "maximumCurrentFromShotStartSeconds": (
                maximum_current_from_shot_start_seconds
            ),
            "maximumIsolatedPairGapSeconds": maximum_isolated_pair_gap_seconds,
            "maximumIsolatedToMotionGapSeconds": (
                maximum_isolated_to_motion_gap_seconds
            ),
            "maximumMotionFromShotStartSeconds": (
                maximum_motion_from_shot_start_seconds
            ),
        },
        "inputCandidateCount": len(events),
        "outputCandidateCount": len(kept),
        "suppressed": suppressed,
        "manualLabelsUsed": False,
    }


def _attach_cross_shot_after_context(
    payload: dict[str, Any],
    *,
    action_index: Mapping[str, Any],
) -> None:
    """Attach the first later-shot frame as chronological after context.

    This supplies the requested after image when the broadcast cuts during the
    discard.  It does not confirm that the discarded tile persisted in the
    river, so ``evidenceComplete`` is intentionally left unchanged.
    """

    frames = sorted(
        (
            value
            for value in action_index.get("frames", [])
            if value.get("timestampSeconds") is not None
            and value.get("shotId") is not None
            and value.get("image") is not None
        ),
        key=lambda value: float(value["timestampSeconds"]),
    )
    shot_end: dict[int, float] = {}
    for frame in frames:
        shot_id = int(frame["shotId"])
        shot_end[shot_id] = max(
            shot_end.get(shot_id, float("-inf")),
            float(frame["timestampSeconds"]),
        )

    attached = []
    for event in payload.get("events", []):
        roles = {value.get("role") for value in event.get("evidence", [])}
        if "after" in roles or event.get("shotId") is None:
            continue
        event_shot_id = int(event["shotId"])
        end = shot_end.get(event_shot_id)
        if end is None:
            continue
        after = next(
            (
                value
                for value in frames
                if float(value["timestampSeconds"]) > end
                and int(value["shotId"]) != event_shot_id
            ),
            None,
        )
        if after is None:
            continue
        evidence = {
            "role": "after",
            "image": str(after["image"]),
            "timestampSeconds": float(after["timestampSeconds"]),
            "scope": "cross_shot_context",
            "supportsPersistentRiverChange": False,
        }
        event.setdefault("evidence", []).append(evidence)
        event["crossShotAfterContext"] = {
            "sourceShotId": event_shot_id,
            "afterShotId": int(after["shotId"]),
            "afterCameraClass": after.get("cameraClass"),
            "manualLabelsUsed": False,
        }
        attached.append(event.get("eventRef"))

    payload["automaticCrossShotAfterContext"] = {
        "attachedCount": len(attached),
        "eventRefs": attached,
        "supportsPersistentRiverChange": False,
        "manualLabelsUsed": False,
    }


def _map_opening_cycle_to_seats(payload: dict[str, Any]) -> None:
    """Map anonymous plate classes to seats from the opening normal cycle."""

    events = payload["events"]
    if len(events) < 4:
        return
    opening_classes = [
        int(value["anonymousActorClass"]) for value in events[:4]
    ]
    if len(set(opening_classes)) != 4:
        payload["automaticSeatMapping"] = {
            "status": "failed",
            "reason": "opening four discard classes are not distinct",
            "manualLabelsUsed": False,
        }
        return
    class_to_seat = {
        plate_class: seat for seat, plate_class in enumerate(opening_classes)
    }
    counts = [0, 0, 0, 0]
    anomalies = []
    previous_actor = None
    for event_index, event in enumerate(events):
        actor = class_to_seat[int(event["anonymousActorClass"])]
        event["actorCandidates"] = [actor]
        event["actor"] = actor
        event["actorResolution"] = {
            "method": "opening_cycle_nameplate_prototype",
            "status": "inferred",
            "manualLabelsUsed": False,
        }
        counts[actor] += 1
        if previous_actor is not None:
            expected = (previous_actor + 1) % 4
            if actor != expected:
                anomalies.append(
                    {
                        "previousEventRef": events[event_index - 1]["eventRef"],
                        "eventRef": event["eventRef"],
                        "previousActor": previous_actor,
                        "expectedActorWithoutCall": expected,
                        "observedActor": actor,
                    }
                )
        previous_actor = actor
    payload["automaticSeatMapping"] = {
        "status": "inferred",
        "method": "opening_four_discard_cycle",
        "classToSeat": {
            str(key): value for key, value in sorted(class_to_seat.items())
        },
        "perSeatCandidateCount": counts,
        "sequenceAnomaliesBeforeCallResolution": anomalies,
        "manualLabelsUsed": False,
    }


def _recover_isolated_empty_shot_boundaries(
    payload: dict[str, Any],
    *,
    minimum_frame_count: int = 7,
    minimum_neighbor_gap_seconds: float = 2.0,
) -> None:
    """Recover a discard visible only at the end of a stable camera shot.

    Recovery is limited to an empty stable shot isolated from adjacent
    detected actions.  A leading shot may be retained because the first
    discard has no preceding action candidate; terminal shots remain excluded
    because result presentation shares this shape.
    """

    events = list(payload["events"])
    times = [float(value["timestampSeconds"]) for value in events]
    recovered: list[dict[str, Any]] = []
    for shot in payload["summary"].get(
        "shotsWithoutCompleteMotionDetails", []
    ):
        if int(shot["frameCount"]) < minimum_frame_count:
            continue
        timestamp = float(shot["endSeconds"])
        following_index = next(
            (
                index
                for index, value in enumerate(times)
                if value > timestamp
            ),
            len(times),
        )
        if following_index == len(times):
            continue
        following = times[following_index]
        following_event = events[following_index]
        following_is_boundary_fragment = (
            following - timestamp <= 1.0
            and following_event.get("detectionMode")
            == "motion_only_boundary"
        )
        leading_boundary = following_index == 0
        previous = None if leading_boundary else times[following_index - 1]
        previous_event = (
            None if leading_boundary else events[following_index - 1]
        )
        shot_camera_class = int(shot["cameraClass"])
        previous_is_other_camera = (
            previous_event is not None
            and previous_event.get("cameraClass") is not None
            and int(previous_event["cameraClass"]) != shot_camera_class
        )
        following_is_other_camera = (
            following_event.get("cameraClass") is not None
            and int(following_event["cameraClass"]) != shot_camera_class
        )
        too_close_to_previous = (
            previous is not None
            and timestamp - previous < minimum_neighbor_gap_seconds
            and not previous_is_other_camera
        )
        if too_close_to_previous or (
            following - timestamp < minimum_neighbor_gap_seconds
            and not following_is_boundary_fragment
            and not following_is_other_camera
        ):
            continue
        recovered.append(
            {
                "eventRef": "pending",
                "kind": "discard",
                "timestampSeconds": timestamp,
                "actorCandidates": [0, 1, 2, 3],
                "observationStatus": "inferred",
                "shotId": int(shot["shotId"]),
                "cameraClass": int(shot["cameraClass"]),
                "evidence": [
                    {
                        "role": "shot_end",
                        "image": str(shot["endImage"]),
                        "timestampSeconds": timestamp,
                    }
                ],
                "evidenceComplete": False,
                "detectionMode": "isolated_empty_shot_boundary",
                "boundaryPosition": "leading" if leading_boundary else "interior",
                "neighborCameraEvidence": {
                    "previousIsOtherCamera": previous_is_other_camera,
                    "followingIsOtherCamera": following_is_other_camera,
                },
                "motionWindow": None,
                "changeCandidate": None,
            }
        )
    events.extend(recovered)
    events.sort(key=lambda value: float(value["timestampSeconds"]))
    for number, event in enumerate(events, start=1):
        event["eventRef"] = f"discard-candidate-{number:04d}"
    payload["events"] = events
    payload["automaticBoundaryRecovery"] = {
        "method": "isolated_empty_stable_shot",
        "minimumFrameCount": minimum_frame_count,
        "minimumNeighborGapSeconds": minimum_neighbor_gap_seconds,
        "recoveredCount": len(recovered),
        "recoveredShotIds": [value["shotId"] for value in recovered],
        "leadingRecoveredCount": sum(
            value.get("boundaryPosition") == "leading" for value in recovered
        ),
        "manualLabelsUsed": False,
    }
    payload["summary"]["candidateCount"] = len(events)


def _event_strength(event: Mapping[str, Any]) -> float:
    change = event.get("changeCandidate")
    if change is not None:
        return float(change.get("score", 0.0))
    motion = event.get("motionWindow")
    if motion is not None:
        return float(motion.get("peakScore", 0.0))
    return 0.0


def _collapse_consecutive_same_actor_candidates(
    payload: dict[str, Any],
) -> None:
    """A player cannot make two consecutive discards without another discard."""

    events = list(payload["events"])
    kept: list[dict[str, Any]] = []
    suppressed: list[dict[str, Any]] = []
    for event in events:
        actor = event.get("actor")
        if (
            actor is not None
            and kept
            and kept[-1].get("actor") == actor
        ):
            previous = kept[-1]
            if _event_strength(event) > _event_strength(previous):
                kept[-1] = event
                rejected, preferred = previous, event
            else:
                rejected, preferred = event, previous
            suppressed.append(
                {
                    "eventRef": rejected["eventRef"],
                    "retainedEventRef": preferred["eventRef"],
                    "actor": event.get("actor"),
                    "reason": "consecutive same-actor discard candidates",
                }
            )
            continue
        kept.append(event)
    for number, event in enumerate(kept, start=1):
        event["eventRef"] = f"discard-candidate-{number:04d}"
    payload["events"] = kept
    payload["automaticActorSequenceDeduplication"] = {
        "method": "consecutive_same_actor_keep_stronger_evidence",
        "inputCandidateCount": len(events),
        "outputCandidateCount": len(kept),
        "suppressed": suppressed,
        "manualLabelsUsed": False,
    }
    counts = [0, 0, 0, 0]
    for event in kept:
        if event.get("actor") is not None:
            counts[int(event["actor"])] += 1
    seat_mapping = payload.setdefault(
        "automaticSeatMapping",
        {
            "status": "failed",
            "reason": "actor mapping was not generated",
            "manualLabelsUsed": False,
        },
    )
    seat_mapping["perSeatCandidateCount"] = counts
    payload["summary"]["candidateCount"] = len(kept)


def _flag_consecutive_same_actor_candidates(
    payload: dict[str, Any],
) -> None:
    """Retain same-actor conflicts until duplicate evidence is established.

    A repeated actor can indicate a duplicate candidate, but it can also be the
    visible consequence of one or more missing intervening discards.  Actor
    order alone is therefore diagnostic and must not delete an observation.
    """

    events = list(payload["events"])
    conflicts: list[dict[str, Any]] = []
    for previous, current in zip(events, events[1:]):
        actor = current.get("actor")
        if actor is None or previous.get("actor") != actor:
            continue
        conflict = {
            "previousEventRef": previous.get("eventRef"),
            "eventRef": current.get("eventRef"),
            "actor": actor,
            "reason": (
                "same actor appears consecutively; duplicate and missing "
                "intervening discards are not yet distinguished"
            ),
        }
        current["actorSequenceConflict"] = conflict
        conflicts.append(conflict)
    payload["automaticActorSequenceConflictDetection"] = {
        "method": "retain_and_flag_consecutive_same_actor",
        "candidateCount": len(events),
        "conflictCount": len(conflicts),
        "conflicts": conflicts,
        "suppressedCount": 0,
        "manualLabelsUsed": False,
    }


def _deduplicate_short_same_actor_turn_fragments(
    payload: dict[str, Any],
    *,
    action_index: Mapping[str, Any] | None = None,
    maximum_gap_seconds: float = 3.0,
    maximum_same_camera_continuity_seconds: float = 12.0,
) -> None:
    """Merge same-turn fragments using time or camera continuity evidence."""

    events = list(payload["events"])
    selected_classes = {
        int(value)
        for value in payload.get("automaticSelection", {}).get(
            "selectedCameraClasses", []
        )
    }
    action_frames = list((action_index or {}).get("frames", []))

    def has_other_player_camera(
        start: float, end: float, camera_class: int
    ) -> bool:
        return any(
            frame.get("sceneClass") == "table"
            and frame.get("cameraClass") is not None
            and int(frame["cameraClass"]) in selected_classes
            and int(frame["cameraClass"]) != camera_class
            and start < float(frame["timestampSeconds"]) < end
            for frame in action_frames
        )

    kept: list[dict[str, Any]] = []
    suppressed: list[dict[str, Any]] = []
    for event in events:
        if not kept:
            kept.append(event)
            continue
        previous = kept[-1]
        previous_end = float(
            previous.get(
                "turnFragmentEndSeconds", previous["timestampSeconds"]
            )
        )
        current_time = float(event["timestampSeconds"])
        gap = current_time - previous_end
        same_camera = (
            event.get("cameraClass") is not None
            and event.get("cameraClass") == previous.get("cameraClass")
        )
        camera_continuity = (
            action_index is not None
            and same_camera
            and 0.0 <= gap <= maximum_same_camera_continuity_seconds
            and not has_other_player_camera(
                previous_end, current_time, int(event["cameraClass"])
            )
        )
        if (
            event.get("actor") is not None
            and previous.get("actor") == event.get("actor")
            and (
                0.0 <= gap <= maximum_gap_seconds
                or camera_continuity
            )
        ):
            fragment_start = float(
                previous.get(
                    "turnFragmentStartSeconds", previous["timestampSeconds"]
                )
            )
            if _event_strength(event) > _event_strength(previous):
                kept[-1] = event
                rejected, preferred = previous, event
            else:
                rejected, preferred = event, previous
            preferred.setdefault("mergedEventRefs", []).extend(
                [
                    *rejected.get("mergedEventRefs", []),
                    rejected.get("eventRef"),
                ]
            )
            preferred["turnFragmentStartSeconds"] = fragment_start
            preferred["turnFragmentEndSeconds"] = max(
                previous_end, current_time
            )
            suppressed.append(
                {
                    "eventRef": rejected.get("eventRef"),
                    "retainedEventRef": preferred.get("eventRef"),
                    "actor": event.get("actor"),
                    "gapSeconds": round(gap, 6),
                    "cameraContinuity": camera_continuity,
                    "reason": (
                        "same actor fragments with no intervening player camera"
                        if camera_continuity
                        else "same actor fragments within physical turn gap"
                    ),
                }
            )
            continue
        kept.append(event)

    for number, event in enumerate(kept, start=1):
        event["eventRef"] = f"discard-candidate-{number:04d}"
    counts = [0, 0, 0, 0]
    for event in kept:
        actor = event.get("actor")
        if isinstance(actor, int) and 0 <= actor < 4:
            counts[actor] += 1
    payload["events"] = kept
    payload["summary"]["candidateCount"] = len(kept)
    payload["automaticSeatMapping"]["perSeatCandidateCount"] = counts
    payload["automaticShortSameActorDeduplication"] = {
        "method": "same_actor_within_maximum_physical_turn_gap",
        "maximumGapSeconds": maximum_gap_seconds,
        "maximumSameCameraContinuitySeconds": (
            maximum_same_camera_continuity_seconds
        ),
        "inputCandidateCount": len(events),
        "outputCandidateCount": len(kept),
        "suppressed": suppressed,
        "manualLabelsUsed": False,
    }


def _participant_points(
    artifact: Mapping[str, Any],
) -> tuple[int, int, int, int] | None:
    """Read four seat-aligned point values independently of name/team status."""

    if artifact.get("manualLabelsUsed") is not False:
        return None
    players = list(artifact.get("players", []))
    by_seat: dict[int, int] = {}
    for player in players:
        seat = player.get("seat")
        points = player.get("points")
        consensus = player.get("pointsConsensus")
        if (
            not isinstance(seat, int)
            or seat not in range(4)
            or not isinstance(points, int)
            or points % 100 != 0
            or not isinstance(consensus, (int, float))
            or float(consensus) < 0.60
        ):
            continue
        by_seat[seat] = points
    if set(by_seat) != {0, 1, 2, 3}:
        return None
    return tuple(by_seat[seat] for seat in range(4))  # type: ignore[return-value]


def _suppress_terminal_tsumo_motion(
    payload: dict[str, Any],
    *,
    current_participants: Mapping[str, Any],
    next_round_participants: Mapping[str, Any],
    action_index: Mapping[str, Any],
    maximum_seconds_before_round_end: float = 15.0,
) -> None:
    """Record score-transition diagnostics without deleting an event.

    A one-tenpai exhaustive draw and a dealer's 1000-all tsumo both produce
    ``(+3000, -1000, -1000, -1000)`` up to seat order.  Riichi deposits create
    further ambiguity.  Therefore adjacent-round scores alone cannot establish
    the result kind and must never suppress the terminal candidate.
    """

    before = _participant_points(current_participants)
    after = _participant_points(next_round_participants)
    diagnostic: dict[str, Any] = {
        "method": "adjacent_round_point_transition_and_actor_order",
        "status": "not_applied",
        "manualLabelsUsed": False,
        "suppressed": [],
    }
    if before is None or after is None:
        diagnostic["reason"] = "four stable point values are unavailable"
        payload["automaticTerminalOutcomeFiltering"] = diagnostic
        return
    delta = tuple(right - left for left, right in zip(before, after))
    diagnostic.update(
        {
            "scoresBefore": list(before),
            "scoresAfter": list(after),
            "scoreDelta": list(delta),
        }
    )
    diagnostic["reason"] = (
        "score transition is diagnostic only; an automatic result-type "
        "observation is required before terminal suppression"
    )
    diagnostic["resultTypeRequired"] = True
    payload["automaticTerminalOutcomeFiltering"] = diagnostic


def _deduplicate_boundary_fragments(
    payload: dict[str, Any],
    *,
    maximum_gap_seconds: float = 0.75,
) -> None:
    """Merge one physical action split by a very short broadcast cut.

    A boundary-only episode has no stable post-action frame.  If the immediately
    following candidate uses the same camera family within the configured gap,
    the pair is one unresolved motion window rather than evidence of two
    discards.  Prefer the member with persistent tile evidence.
    """

    events = list(payload["events"])
    kept: list[dict[str, Any]] = []
    suppressed: list[dict[str, Any]] = []
    index = 0
    while index < len(events):
        current = events[index]
        if index + 1 < len(events):
            following = events[index + 1]
            gap = (
                float(following["timestampSeconds"])
                - float(current["timestampSeconds"])
            )
            boundary_pair = (
                current.get("detectionMode") == "motion_only_boundary"
                or following.get("detectionMode") == "motion_only_boundary"
            )
            if (
                boundary_pair
                and current.get("cameraClass") == following.get("cameraClass")
                and 0 <= gap <= maximum_gap_seconds
            ):
                preferred = (
                    following
                    if following.get("detectionMode") == "persistent_tile"
                    else current
                )
                rejected = current if preferred is following else following
                preferred["mergedEventRefs"] = [
                    current["eventRef"],
                    following["eventRef"],
                ]
                kept.append(preferred)
                suppressed.append(
                    {
                        "eventRef": rejected["eventRef"],
                        "mergedInto": preferred["eventRef"],
                        "gapSeconds": round(gap, 6),
                        "reason": "same-camera boundary fragment",
                    }
                )
                index += 2
                continue
        kept.append(current)
        index += 1

    for number, event in enumerate(kept, start=1):
        event["eventRef"] = f"discard-candidate-{number:04d}"
    payload["events"] = kept
    payload["automaticDeduplication"] = {
        "method": "same_camera_boundary_fragment",
        "maximumGapSeconds": maximum_gap_seconds,
        "inputCandidateCount": len(events),
        "outputCandidateCount": len(kept),
        "suppressed": suppressed,
        "manualLabelsUsed": False,
    }
    payload["summary"]["candidateCount"] = len(kept)


def _attach_automatic_panel_seats(
    payload: dict[str, Any],
    *,
    action_index: Mapping[str, Any],
    action_index_path: str | Path,
    participants: Mapping[str, Any],
    identity_evidence_dir: str | Path,
    profile: BroadcastVisionProfile,
) -> None:
    """Map physical player rails to ordered East-1 lower player panels."""

    events = payload["events"]
    participant_by_seat = {
        int(value["seat"]): value for value in participants["players"]
    }
    seat_by_player = {
        str(value["player"]): seat for seat, value in participant_by_seat.items()
    }
    player_candidates = tuple(
        str(participant_by_seat[seat]["player"]) for seat in range(4)
    )
    if not events:
        payload["automaticActorClasses"] = {
            "classCount": 0,
            "status": "failed",
            "reason": "no discard candidates",
            "manualLabelsUsed": False,
        }
        payload["participantIdentityMappingGate"] = {
            "gatePassed": False,
            "reasons": ["no_discard_candidates"],
            "manualLabelsUsed": False,
        }
        return

    root = Path(action_index_path).parent
    panel_frames: list[np.ndarray] = []
    panel_frame_refs: list[str] = []
    for frame in action_index.get("frames", []):
        image_ref = str(frame["image"])
        with Image.open(root / image_ref) as image:
            rgb = np.asarray(image.convert("RGB"))
        score = player_panel_presence_score(
            rgb,
            score_rois=profile.player_panel_score_rois,
            accent_rois=profile.player_panel_accent_rois,
            minimum_accent_fraction=(
                profile.minimum_player_panel_accent_fraction
            ),
        )
        if score < profile.minimum_panel_presence_score:
            continue
        panel_frames.append(rgb)
        panel_frame_refs.append(image_ref)
        if len(panel_frames) >= 24:
            break
    if not panel_frames:
        payload["automaticActorClasses"] = {
            "classCount": 0,
            "status": "failed",
            "reason": "no opening lower-player-panel frames",
            "manualLabelsUsed": False,
        }
        payload["automaticSeatMapping"] = {
            "status": "failed",
            "reason": "no opening lower-player-panel frames",
            "manualLabelsUsed": False,
        }
        payload["participantIdentityMappingGate"] = {
            "gatePassed": False,
            "reasons": ["no_opening_lower_player_panel_frames"],
            "manualLabelsUsed": False,
        }
        return

    prototypes = seat_colour_prototypes(
        panel_frames,
        accent_rois=profile.player_panel_accent_rois,
    )
    counts = [0, 0, 0, 0]
    unresolved_events: list[dict[str, Any]] = []
    for event_index, event in enumerate(events, start=1):
        evidence_descriptors: list[np.ndarray] = []
        ocr_readings: list[dict[str, Any]] = []
        for evidence in event.get("evidence", []):
            with Image.open(root / str(evidence["image"])) as image:
                rgb = np.asarray(image.convert("RGB"))
            patch = extract_normalized_patch(
                rgb,
                profile.player_rail_accent_roi,
            )
            evidence_descriptors.append(team_colour_descriptor(patch))
            reading = read_physical_nameplate(
                rgb,
                identity_evidence_dir,
                evidence_stem=(
                    f"event_{event_index:04d}_"
                    f"{Path(str(evidence['image'])).stem}"
                ),
                roi=profile.identity_roi,
                quadrilateral=profile.physical_nameplate_quadrilateral,
                players=player_candidates,
            )
            ocr_readings.append(reading.to_dict())
            if reading.status == "resolved":
                break
        if not evidence_descriptors:
            event["actorCandidates"] = [0, 1, 2, 3]
            event["actorResolution"] = {
                "method": "opening_lower_player_panels_team_colour",
                "status": "unresolved",
                "reason": "no rail evidence",
                "manualLabelsUsed": False,
            }
            unresolved_events.append(event)
            continue
        descriptor = np.median(
            np.stack(evidence_descriptors), axis=0
        ).astype(np.float32)
        total = float(descriptor.sum())
        if total > 0:
            descriptor /= total
        ranked = rank_rail_seats(descriptor, prototypes)
        best, second = ranked[:2]
        resolved_players = [
            str(value["player"])
            for value in ocr_readings
            if value["status"] == "resolved" and value["player"] is not None
        ]
        event["physicalNameplateOcr"] = {
            "status": "resolved" if resolved_players else "unresolved",
            "readings": ocr_readings,
            "manualLabelsUsed": False,
        }
        event["auxiliarySeatEvidence"] = {
            "method": "opening_lower_player_panels_team_colour",
            "bestSeat": best.seat,
            "distance": round(best.distance, 6),
            "margin": round(second.distance - best.distance, 6),
            "role": "auxiliary_only",
            "manualLabelsUsed": False,
        }
        if not resolved_players or len(set(resolved_players)) != 1:
            event["actorCandidates"] = [0, 1, 2, 3]
            event["actorResolution"] = {
                "method": "rectified_physical_nameplate_ocr_four_choice",
                "status": "unresolved",
                "reason": "physical nameplate OCR did not resolve one player",
                "manualLabelsUsed": False,
            }
            unresolved_events.append(event)
            continue
        actor = seat_by_player[resolved_players[0]]
        counts[actor] += 1
        event["anonymousActorClass"] = actor
        event["actorCandidates"] = [actor]
        event["actor"] = actor
        event["actorClassEvidence"] = {
            "method": "rectified_physical_nameplate_ocr_four_choice",
            "status": "resolved",
        }
        event["actorResolution"] = {
            "method": "rectified_physical_nameplate_ocr_four_choice",
            "status": "resolved",
            "manualLabelsUsed": False,
        }
        identity = participant_by_seat[actor]
        event["actorIdentity"] = {
            "seat": actor,
            "player": identity["player"],
            "team": identity["team"],
            "openingPoints": identity["points"],
            "source": "opening_participants",
            "manualLabelsUsed": False,
        }

    cluster_diagnostics = _infer_unresolved_nameplate_clusters(
        events,
        participant_by_seat=participant_by_seat,
        counts=counts,
    )
    sequence_resolution = _resolve_nameplate_appearance_classes(
        events,
        participant_by_seat=participant_by_seat,
    )
    if sequence_resolution["status"] == "resolved":
        counts[:] = sequence_resolution["perSeatCandidateCount"]
        cluster_diagnostics["usedForActorResolution"] = True
        cluster_diagnostics["sequenceResolution"] = sequence_resolution
    unresolved = sum("actor" not in event for event in events)

    missing_seats = [seat for seat, count in enumerate(counts) if count == 0]
    mapping_passed = unresolved == 0 and not missing_seats
    mapping_reasons: list[str] = []
    if unresolved:
        mapping_reasons.append("one_or_more_events_have_no_actor")
    if missing_seats:
        mapping_reasons.append("one_or_more_participant_seats_have_no_observation")

    payload["automaticActorClasses"] = {
        "classCount": 4,
        "eventCounts": counts,
        "status": "inferred" if mapping_passed else "failed",
        "seatMappingStatus": (
            "inferred" if mapping_passed else "unresolved"
        ),
        "method": (
            "physical_nameplate_cluster_plus_sequence"
            if sequence_resolution["status"] == "resolved"
            else "rectified_physical_nameplate_ocr_four_choice"
        ),
        "manualLabelsUsed": False,
    }
    payload["automaticSeatMapping"] = {
        "status": "inferred" if mapping_passed else "failed",
        "reasons": mapping_reasons,
        "method": (
            "opening_participants_plus_ocr_seeded_nameplate_sequence"
            if sequence_resolution["status"] == "resolved"
            else "opening_participants_plus_physical_nameplate_ocr"
        ),
        "panelIndexToSeat": {"0": 0, "1": 1, "2": 2, "3": 3},
        "panelFrameRefs": panel_frame_refs,
        "perSeatCandidateCount": counts,
        "unresolvedCandidateCount": unresolved,
        "missingParticipantSeats": missing_seats,
        "participants": [
            {
                "seat": seat,
                "player": participant_by_seat[seat]["player"],
                "team": participant_by_seat[seat]["team"],
                "openingPoints": participant_by_seat[seat]["points"],
            }
            for seat in range(4)
        ],
        "manualLabelsUsed": False,
    }
    payload["physicalNameplateClassification"] = cluster_diagnostics
    payload["participantIdentityMappingGate"] = {
        "gatePassed": mapping_passed,
        "reasons": mapping_reasons,
        "missingParticipantSeats": missing_seats,
        "unresolvedCandidateCount": unresolved,
        "manualLabelsUsed": False,
    }


def _resolve_nameplate_appearance_classes(
    events: list[dict[str, Any]],
    *,
    participant_by_seat: Mapping[int, Mapping[str, Any]],
    minimum_transition_ratio: float = 0.70,
    minimum_transition_margin: int = 3,
    minimum_ocr_seed_purity: float = 0.75,
    minimum_ocr_seed_count: int = 2,
) -> dict[str, Any]:
    """Resolve four plate classes using OCR anchors and cyclic turn order.

    Direct OCR labels are hard constraints.  Among mappings consistent with
    those labels, normal clockwise discard succession is used only when one
    mapping wins by a clear margin.  Sequence anomalies are retained; this
    function never deletes, inserts, or reorders discard candidates.
    """

    usable = [
        event
        for event in events
        if isinstance(event.get("nameplateAppearanceClass"), int)
    ]
    classes = sorted(
        {int(event["nameplateAppearanceClass"]) for event in usable}
    )
    if classes != [0, 1, 2, 3]:
        return {
            "status": "unresolved",
            "reason": "four appearance classes were not observed",
            "observedClasses": classes,
            "manualLabelsUsed": False,
        }

    seed_votes = [defaultdict(int) for _ in range(4)]
    for event in usable:
        actor = event.get("actor")
        if isinstance(actor, int) and 0 <= actor < 4:
            seed_votes[int(event["nameplateAppearanceClass"])][actor] += 1
    seed_constraints: dict[int, int] = {}
    ambiguous_seed_classes: list[int] = []
    for plate_class, votes in enumerate(seed_votes):
        if not votes:
            continue
        ranked_votes = sorted(votes.items(), key=lambda value: (-value[1], value[0]))
        best_actor, best_count = ranked_votes[0]
        total = sum(votes.values())
        if total < minimum_ocr_seed_count:
            continue
        tied = len(ranked_votes) > 1 and ranked_votes[1][1] == best_count
        if tied or best_count / total < minimum_ocr_seed_purity:
            ambiguous_seed_classes.append(plate_class)
            continue
        seed_constraints[plate_class] = best_actor
    if ambiguous_seed_classes:
        return {
            "status": "unresolved",
            "reason": "one or more appearance classes have ambiguous OCR seeds",
            "ambiguousSeedClasses": ambiguous_seed_classes,
            "manualLabelsUsed": False,
        }

    candidates: list[dict[str, Any]] = []
    for assignment in permutations(range(4)):
        class_to_seat = dict(zip(classes, assignment, strict=True))
        if any(
            class_to_seat[plate_class] != actor
            for plate_class, actor in seed_constraints.items()
        ):
            continue
        actors = [
            class_to_seat[int(event["nameplateAppearanceClass"])]
            for event in usable
        ]
        normal_transitions = sum(
            current == (previous + 1) % 4
            for previous, current in zip(actors, actors[1:])
        )
        candidates.append(
            {
                "classToSeat": class_to_seat,
                "normalTransitionCount": normal_transitions,
            }
        )
    candidates.sort(
        key=lambda value: (
            -value["normalTransitionCount"],
            tuple(value["classToSeat"][label] for label in classes),
        )
    )
    if not candidates:
        return {
            "status": "unresolved",
            "reason": "no mapping is consistent with direct OCR anchors",
            "manualLabelsUsed": False,
        }

    best = candidates[0]
    second_count = (
        candidates[1]["normalTransitionCount"]
        if len(candidates) > 1
        else -1
    )
    transition_total = max(0, len(usable) - 1)
    transition_ratio = (
        best["normalTransitionCount"] / transition_total
        if transition_total
        else 0.0
    )
    transition_margin = best["normalTransitionCount"] - second_count
    if (
        transition_ratio < minimum_transition_ratio
        or transition_margin < minimum_transition_margin
    ):
        return {
            "status": "unresolved",
            "reason": "cyclic sequence did not select one mapping clearly",
            "bestNormalTransitionCount": best["normalTransitionCount"],
            "transitionCount": transition_total,
            "normalTransitionRatio": round(transition_ratio, 6),
            "transitionMargin": transition_margin,
            "manualLabelsUsed": False,
        }

    class_to_seat = best["classToSeat"]
    counts = [0, 0, 0, 0]
    anomalies: list[dict[str, Any]] = []
    direct_ocr_conflicts: list[dict[str, Any]] = []
    previous_actor: int | None = None
    previous_ref: str | None = None
    for event in usable:
        actor = class_to_seat[int(event["nameplateAppearanceClass"])]
        if previous_actor is not None and actor != (previous_actor + 1) % 4:
            anomalies.append(
                {
                    "previousEventRef": previous_ref,
                    "eventRef": event.get("eventRef"),
                    "previousActor": previous_actor,
                    "expectedActorWithoutCall": (previous_actor + 1) % 4,
                    "observedActor": actor,
                }
            )
        direct_actor = event.get("actor")
        if direct_actor is not None and int(direct_actor) != actor:
            conflict = {
                "eventRef": event.get("eventRef"),
                "directOcrActor": int(direct_actor),
                "classResolvedActor": actor,
            }
            event["directOcrActorConflict"] = conflict
            direct_ocr_conflicts.append(conflict)
        event["actor"] = actor
        event["actorCandidates"] = [actor]
        if direct_actor is None or int(direct_actor) != actor:
            event["actorResolution"] = {
                "method": "ocr_seeded_nameplate_class_plus_cyclic_sequence",
                "status": "inferred",
                "manualLabelsUsed": False,
            }
        identity = participant_by_seat[actor]
        event["actorIdentity"] = {
            "seat": actor,
            "player": identity["player"],
            "team": identity["team"],
            "openingPoints": identity["points"],
            "source": "opening_participants",
            "manualLabelsUsed": False,
        }
        counts[actor] += 1
        previous_actor = actor
        previous_ref = event.get("eventRef")

    return {
        "status": "resolved",
        "method": "direct_ocr_anchors_plus_cyclic_sequence",
        "classToSeat": {
            str(label): seat for label, seat in sorted(class_to_seat.items())
        },
        "normalTransitionCount": best["normalTransitionCount"],
        "transitionCount": transition_total,
        "normalTransitionRatio": round(transition_ratio, 6),
        "transitionMargin": transition_margin,
        "perSeatCandidateCount": counts,
        "sequenceAnomaliesBeforeCallResolution": anomalies,
        "ocrSeedConstraints": {
            str(key): value for key, value in sorted(seed_constraints.items())
        },
        "minimumOcrSeedCount": minimum_ocr_seed_count,
        "directOcrConflicts": direct_ocr_conflicts,
        "manualLabelsUsed": False,
    }


def _infer_unresolved_nameplate_clusters(
    events: list[dict[str, Any]],
    *,
    participant_by_seat: Mapping[int, Mapping[str, Any]],
    counts: list[int],
    minimum_auxiliary_agreement: float = 0.75,
) -> dict[str, Any]:
    """Cluster every plate image and use resolved OCR readings as seeds.

    OCR failure is an observation property, not a player property.  Therefore
    unresolved events must not be clustered into only the seats that have no
    direct OCR hit.  All event plates are clustered into four appearance
    classes; direct OCR and rail colour remain separate pieces of evidence.
    This function deliberately does not promote a cluster to an actor.
    """

    remaining_seats = [seat for seat, count in enumerate(counts) if count == 0]
    usable_events: list[dict[str, Any]] = []
    descriptors: list[np.ndarray] = []
    for event in events:
        readings = event.get("physicalNameplateOcr", {}).get("readings", [])
        evidence = readings[0].get("evidenceImages", []) if readings else []
        if not evidence:
            continue
        with Image.open(str(evidence[0])) as image:
            rgb = np.asarray(image.convert("RGB"))
        descriptors.append(nameplate_descriptor(rgb))
        usable_events.append(event)
    if len(usable_events) < 4:
        return {
            "status": "unresolved",
            "method": "four_class_nameplate_clusters_with_ocr_seeds",
            "remainingSeats": remaining_seats,
            "usableEventCount": len(usable_events),
            "reason": "fewer than four usable physical nameplate images",
            "manualLabelsUsed": False,
        }

    labels, medoids, distances = cluster_nameplate_descriptors(
        descriptors,
        class_count=4,
    )
    seed_vote_counts = [defaultdict(int) for _ in range(4)]
    auxiliary_vote_counts = [defaultdict(int) for _ in range(4)]
    for event, label in zip(usable_events, labels, strict=True):
        event["nameplateAppearanceClass"] = int(label)
        event["nameplateAppearanceEvidence"] = {
            "method": "physical_nameplate_four_class_clustering",
            "status": "inferred",
            "manualLabelsUsed": False,
        }
        actor = event.get("actor")
        if isinstance(actor, int) and 0 <= actor < 4:
            seed_vote_counts[label][actor] += 1
        auxiliary_seat = event.get("auxiliarySeatEvidence", {}).get("bestSeat")
        if isinstance(auxiliary_seat, int) and 0 <= auxiliary_seat < 4:
            auxiliary_vote_counts[label][auxiliary_seat] += 1

    assignments = list(permutations(range(4)))
    ranked_assignments = sorted(
        (
            (
                sum(
                    seed_vote_counts[label][seat]
                    for label, seat in enumerate(value)
                ),
                sum(
                    auxiliary_vote_counts[label][seat]
                    for label, seat in enumerate(value)
                ),
                value,
            )
            for value in assignments
        ),
        key=lambda value: (-value[0], -value[1], value[2]),
    )
    best_seed_total, best_auxiliary_total, assignment = ranked_assignments[0]
    cluster_rows: list[dict[str, Any]] = []
    all_clusters_directly_seeded = True
    all_seeded_clusters_pure = True
    for label, seat in enumerate(assignment):
        member_count = sum(value == label for value in labels)
        seed_count = sum(seed_vote_counts[label].values())
        seed_supporting = seed_vote_counts[label][seat]
        seed_agreement = seed_supporting / seed_count if seed_count else 0.0
        auxiliary_supporting = auxiliary_vote_counts[label][seat]
        auxiliary_agreement = (
            auxiliary_supporting / member_count if member_count else 0.0
        )
        all_clusters_directly_seeded &= seed_count > 0
        all_seeded_clusters_pure &= (
            seed_count == 0 or seed_agreement >= minimum_auxiliary_agreement
        )
        margins = [
            second - best
            for assigned, (best, second) in zip(labels, distances, strict=True)
            if assigned == label
        ]
        cluster_rows.append(
            {
                "plateClass": f"unreadable-plate-class-{label + 1}",
                "seat": seat,
                "player": participant_by_seat[seat]["player"],
                "eventCount": member_count,
                "directOcrSeedCount": seed_count,
                "directOcrSupportingCount": seed_supporting,
                "directOcrSeedAgreement": round(seed_agreement, 6),
                "auxiliarySupportingCount": auxiliary_supporting,
                "auxiliaryAgreement": round(auxiliary_agreement, 6),
                "medianDescriptorMargin": round(
                    float(np.median(margins)), 6
                ),
                "prototypeEventRef": usable_events[medoids[label]].get(
                    "eventRef"
                ),
            }
        )

    assignment_valid = all_clusters_directly_seeded and all_seeded_clusters_pure
    provisional_assignments = [
        {
            "eventRef": event.get("eventRef"),
            "plateClass": f"unreadable-plate-class-{label + 1}",
            "seat": assignment[label],
            "player": participant_by_seat[assignment[label]]["player"],
        }
        for event, label in zip(usable_events, labels, strict=True)
    ] if assignment_valid else []

    return {
        "status": "diagnostic_only" if assignment_valid else "unresolved",
        "method": "four_class_nameplate_clusters_with_ocr_seeds",
        "directOcrSeatCounts": list(counts),
        "remainingSeats": remaining_seats,
        "clusterCount": 4,
        "bestDirectOcrSeedVoteTotal": best_seed_total,
        "bestAuxiliaryVoteTotal": best_auxiliary_total,
        "minimumSeedAgreement": minimum_auxiliary_agreement,
        "clusters": cluster_rows,
        "provisionalAssignments": provisional_assignments,
        "usedForActorResolution": False,
        "reason": (
            "appearance classes are diagnostic until every class has a pure "
            "direct OCR seed or an independent sequence constraint resolves it"
        ),
        "manualLabelsUsed": False,
    }


def _attach_automatic_plate_classes(
    payload: dict[str, Any],
    *,
    action_index_path: str | Path,
    profile: BroadcastVisionProfile,
) -> None:
    """Legacy anonymous clustering retained for diagnostic compatibility."""

    events = payload["events"]
    if len(events) < 4:
        payload["automaticActorClasses"] = {
            "classCount": 0,
            "status": "failed",
            "reason": "fewer than four discard candidates",
            "manualLabelsUsed": False,
        }
        return

    root = Path(action_index_path).parent
    descriptors: list[np.ndarray] = []
    for event in events:
        evidence_descriptors = []
        for evidence in event.get("evidence", []):
            with Image.open(root / str(evidence["image"])) as image:
                rgb = np.asarray(image.convert("RGB"))
            patch = extract_nameplate_patch(
                rgb, normalized_box=profile.identity_roi
            )
            evidence_descriptors.append(nameplate_descriptor(patch))
        descriptors.append(
            np.median(np.stack(evidence_descriptors), axis=0).astype(np.float32)
        )
    labels, medoids, distances = cluster_nameplate_descriptors(
        descriptors, class_count=4
    )
    counts = [0, 0, 0, 0]
    for event, label, (best, second) in zip(
        events, labels, distances, strict=True
    ):
        counts[label] += 1
        event["anonymousActorClass"] = label
        event["actorClassEvidence"] = {
            "method": "physical_nameplate_k_medoids",
            "distance": round(best, 6),
            "margin": round(second - best, 6),
            "status": "inferred",
        }
    payload["automaticActorClasses"] = {
        "classCount": 4,
        "eventCounts": counts,
        "prototypeEventRefs": [
            events[index]["eventRef"] for index in medoids
        ],
        "status": "inferred",
        "seatMappingStatus": "unresolved",
        "manualLabelsUsed": False,
    }


def write_automatic_discard_candidates(
    action_index: Mapping[str, Any],
    *,
    action_index_path: str | Path,
    participants: Mapping[str, Any],
    next_round_participants: Mapping[str, Any] | None = None,
    identity_evidence_dir: str | Path,
    profile: BroadcastVisionProfile,
    output_path: str | Path,
    minimum_changed_pixels: int = 80,
    maximum_frame_gap: int = 4,
    motion_threshold: float = 0.025,
) -> Path:
    return write_json_atomic(
        output_path,
        detect_automatic_discard_candidates(
            action_index,
            action_index_path=action_index_path,
            participants=participants,
            next_round_participants=next_round_participants,
            identity_evidence_dir=identity_evidence_dir,
            profile=profile,
            minimum_changed_pixels=minimum_changed_pixels,
            maximum_frame_gap=maximum_frame_gap,
            motion_threshold=motion_threshold,
        ),
    )


def write_automatic_discard_motion_candidates(
    action_index: Mapping[str, Any],
    *,
    action_index_path: str | Path,
    profile: BroadcastVisionProfile,
    output_path: str | Path,
    minimum_changed_pixels: int = 80,
    maximum_frame_gap: int = 4,
    motion_threshold: float = 0.025,
) -> Path:
    return write_json_atomic(
        output_path,
        detect_automatic_discard_motion_candidates(
            action_index,
            action_index_path=action_index_path,
            profile=profile,
            minimum_changed_pixels=minimum_changed_pixels,
            maximum_frame_gap=maximum_frame_gap,
            motion_threshold=motion_threshold,
        ),
    )
