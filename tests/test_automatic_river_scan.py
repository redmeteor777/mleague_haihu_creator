from __future__ import annotations

import numpy as np
from PIL import Image
from types import SimpleNamespace

import mleague_haihu_creator.automatic_river_scan as automatic_river_scan
from mleague_haihu_creator.automatic_river_scan import (
    _attach_automatic_panel_seats,
    _infer_unresolved_nameplate_clusters,
    _deduplicate_boundary_fragments,
    _deduplicate_cross_shot_fragments,
    _attach_cross_shot_after_context,
    _collapse_consecutive_same_actor_candidates,
    _flag_consecutive_same_actor_candidates,
    _deduplicate_short_same_actor_turn_fragments,
    _map_opening_cycle_to_seats,
    _recover_isolated_empty_shot_boundaries,
    _resolve_nameplate_appearance_classes,
    _suppress_terminal_tsumo_motion,
    _refresh_motion_summary,
    apply_discard_action_upper_bound_gate,
    detect_automatic_discard_candidates,
    detect_automatic_discard_motion_candidates,
    select_stable_table_camera_classes,
)
from mleague_haihu_creator.player_panel import SeatColourMatch
from mleague_haihu_creator.season_profile import (
    BroadcastVisionProfile,
    get_season_profile,
)


def _profile() -> BroadcastVisionProfile:
    return BroadcastVisionProfile(
        profile_id="test",
        identity_roi=(0.2, 0.2, 0.4, 0.4),
        river_roi=(0.1, 0.1, 0.8, 0.8),
        player_panel_accent_rois=(
            (0.0, 0.8, 0.2, 1.0),
            (0.2, 0.8, 0.4, 1.0),
            (0.4, 0.8, 0.6, 1.0),
            (0.6, 0.8, 0.8, 1.0),
        ),
        player_panel_score_rois=(
            (0.0, 0.8, 0.2, 1.0),
            (0.2, 0.8, 0.4, 1.0),
            (0.4, 0.8, 0.6, 1.0),
            (0.6, 0.8, 0.8, 1.0),
        ),
        player_panel_team_rois=(
            (0.0, 0.5, 0.2, 0.6),
            (0.2, 0.5, 0.4, 0.6),
            (0.4, 0.5, 0.6, 0.6),
            (0.6, 0.5, 0.8, 0.6),
        ),
        player_panel_name_rois=(
            (0.0, 0.6, 0.2, 0.7),
            (0.2, 0.6, 0.4, 0.7),
            (0.4, 0.6, 0.6, 0.7),
            (0.6, 0.6, 0.8, 0.7),
        ),
        player_panel_points_rois=(
            (0.0, 0.7, 0.2, 0.8),
            (0.2, 0.7, 0.4, 0.8),
            (0.4, 0.7, 0.6, 0.8),
            (0.6, 0.7, 0.8, 0.8),
        ),
        player_rail_accent_roi=(0.6, 0.5, 0.8, 0.6),
        minimum_panel_presence_score=0.8,
        minimum_player_panel_accent_fraction=0.2,
        minimum_team_assignment_margin=0.1,
        minimum_table_green_fraction=0.18,
        minimum_panel_table_green_fraction=0.08,
        minimum_mean_frames_per_shot=2.0,
        minimum_camera_class_frames=2,
        angle_geometry=get_season_profile("2025-26").broadcast_vision.angle_geometry,
    )


def test_selects_stable_table_classes_without_reviewed_class_list() -> None:
    frames = [
        {
            "sceneClass": "table",
            "cameraClass": 1,
            "shotId": 10,
        },
        {
            "sceneClass": "table",
            "cameraClass": 1,
            "shotId": 10,
        },
        {
            "sceneClass": "table",
            "cameraClass": 1,
            "shotId": 11,
        },
        {
            "sceneClass": "table",
            "cameraClass": 1,
            "shotId": 11,
        },
        {
            "sceneClass": "table",
            "cameraClass": 2,
            "shotId": 20,
        },
        {
            "sceneClass": "table",
            "cameraClass": 4,
            "shotId": 40,
        },
        {
            "sceneClass": "table",
            "cameraClass": 4,
            "shotId": 40,
        },
        {
            "sceneClass": "table",
            "cameraClass": 4,
            "shotId": 40,
        },
        {
            "sceneClass": "cutaway",
            "cameraClass": 3,
            "shotId": 30,
        },
    ]

    selected, diagnostics = select_stable_table_camera_classes(
        {"frames": frames}, _profile()
    )

    assert selected == [1]
    assert diagnostics[0] == {
        "cameraClass": 1,
        "frameCount": 4,
        "shotCount": 2,
        "minimumShotCount": 2,
        "meanFramesPerShot": 2.0,
        "selected": True,
    }
    assert diagnostics[1]["selected"] is False
    assert diagnostics[2]["frameCount"] == 3
    assert diagnostics[2]["shotCount"] == 1
    assert diagnostics[2]["selected"] is False


def test_participant_gate_stops_discard_detection_before_frame_access(
    tmp_path,
) -> None:
    result = detect_automatic_discard_candidates(
        {
            "frames": [
                {
                    "sceneClass": "table",
                    "cameraClass": 1,
                    "shotId": 1,
                    "image": "this-file-must-not-be-opened.jpg",
                }
            ]
        },
        action_index_path=tmp_path / "action_scan.json",
        identity_evidence_dir=tmp_path / "identity",
        participants={
            "artifactType": "opening_participants",
            "gatePassed": False,
            "players": [],
            "manualLabelsUsed": False,
        },
        profile=_profile(),
    )

    assert result["events"] == []
    assert result["summary"] == {
        "candidateCount": 0,
        "status": "failed",
        "reason": "participant identity gate is closed",
    }
    assert result["participantGate"]["gatePassed"] is False


def test_motion_detection_is_independent_of_participant_identity(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        automatic_river_scan,
        "detect_discard_action_candidates",
        lambda *args, **kwargs: {
            "schemaVersion": 1,
            "artifactType": "river_action_candidates",
            "events": [
                {
                    "eventRef": "discard-candidate-0001",
                    "timestampSeconds": 1.0,
                    "actorCandidates": [0, 1, 2, 3],
                    "detectionMode": "persistent_tile",
                }
            ],
            "summary": {
                "candidateCount": 1,
                "shotsWithoutCompleteMotionDetails": [],
            },
        },
    )
    action_index = {
        "frames": [
            {
                "sceneClass": "table",
                "cameraClass": 7,
                "shotId": 1,
            },
            {
                "sceneClass": "table",
                "cameraClass": 7,
                "shotId": 1,
            },
        ]
    }

    result = detect_automatic_discard_motion_candidates(
        action_index,
        action_index_path=tmp_path / "action_scan.json",
        profile=_profile(),
    )

    assert result["artifactType"] == "automatic_discard_motion_candidates"
    assert result["summary"]["status"] == "observed"
    assert result["summary"]["candidateCount"] == 1
    assert result["events"][0]["actorCandidates"] == [0, 1, 2, 3]
    assert "actor" not in result["events"][0]
    assert "participantGate" not in result
    assert result["manualLabelsUsed"] is False


def test_motion_summary_is_recomputed_after_suppression_and_recovery() -> None:
    payload = {
        "events": [
            {
                "detectionMode": "persistent_tile",
                "evidenceComplete": True,
            },
            {
                "detectionMode": "motion_only_boundary",
                "evidenceComplete": False,
            },
            {
                "detectionMode": "isolated_empty_shot_boundary",
                "evidenceComplete": False,
            },
        ],
        "summary": {
            "candidateCount": 99,
            "persistentTileCount": 99,
            "motionOnlyCount": 99,
            "boundaryMotionCount": 99,
        },
    }

    _refresh_motion_summary(payload)

    assert payload["summary"]["candidateCount"] == 3
    assert payload["summary"]["persistentTileCount"] == 1
    assert payload["summary"]["motionOnlyCount"] == 0
    assert payload["summary"]["boundaryMotionCount"] == 1
    assert payload["summary"]["recoveredBoundaryCount"] == 1
    assert payload["summary"]["completeEvidenceCount"] == 1
    assert payload["summary"]["threeRoleEvidenceCount"] == 0


def test_deduplicates_discard_split_between_shot_end_and_cut_start() -> None:
    payload = {
        "events": [
            {
                "eventRef": "end-fragment",
                "timestampSeconds": 10.75,
                "shotId": 1,
                "cameraClass": 2,
                "detectionMode": "persistent_tile",
                "changeCandidate": {"score": 20.0},
            },
            {
                "eventRef": "start-fragment",
                "timestampSeconds": 11.25,
                "shotId": 2,
                "cameraClass": 2,
                "detectionMode": "persistent_tile",
                "changeCandidate": {"score": 10.0},
            },
        ],
        "summary": {"candidateCount": 2},
    }
    action_index = {
        "frames": [
            {"shotId": 1, "cameraClass": 2, "timestampSeconds": 10.0},
            {"shotId": 1, "cameraClass": 2, "timestampSeconds": 11.0},
            {"shotId": 2, "cameraClass": 2, "timestampSeconds": 11.125},
            {"shotId": 2, "cameraClass": 2, "timestampSeconds": 12.0},
        ]
    }

    _deduplicate_cross_shot_fragments(payload, action_index=action_index)

    assert len(payload["events"]) == 1
    assert payload["events"][0]["timestampSeconds"] == 10.75
    assert payload["automaticCrossShotDeduplication"]["outputCandidateCount"] == 1


def test_keeps_fast_next_discard_when_motion_is_not_at_cut_start() -> None:
    payload = {
        "events": [
            {
                "eventRef": "previous-discard",
                "timestampSeconds": 10.75,
                "shotId": 1,
                "cameraClass": 2,
                "detectionMode": "persistent_tile",
            },
            {
                "eventRef": "next-discard",
                "timestampSeconds": 12.0,
                "shotId": 2,
                "cameraClass": 3,
                "detectionMode": "persistent_tile",
            },
        ],
        "summary": {"candidateCount": 2},
    }
    action_index = {
        "frames": [
            {"shotId": 1, "cameraClass": 2, "timestampSeconds": 10.0},
            {"shotId": 1, "cameraClass": 2, "timestampSeconds": 11.0},
            {"shotId": 2, "cameraClass": 3, "timestampSeconds": 11.125},
            {"shotId": 2, "cameraClass": 3, "timestampSeconds": 13.0},
        ]
    }

    _deduplicate_cross_shot_fragments(payload, action_index=action_index)

    assert len(payload["events"]) == 2
    assert payload["automaticCrossShotDeduplication"]["suppressed"] == []


def test_keeps_cross_camera_motion_after_isolated_boundary_recovery() -> None:
    payload = {
        "events": [
            {
                "eventRef": "recovered-boundary",
                "timestampSeconds": 10.0,
                "shotId": 1,
                "cameraClass": 2,
                "detectionMode": "isolated_empty_shot_boundary",
                "motionWindow": None,
            },
            {
                "eventRef": "observed-motion",
                "timestampSeconds": 10.875,
                "shotId": 4,
                "cameraClass": 3,
                "detectionMode": "motion_only_boundary",
                "motionWindow": {"peakScore": 0.05},
            },
        ],
        "summary": {"candidateCount": 2},
    }
    action_index = {
        "frames": [
            {"shotId": 1, "cameraClass": 2, "timestampSeconds": 9.0},
            {"shotId": 1, "cameraClass": 2, "timestampSeconds": 10.0},
            {"shotId": 4, "cameraClass": 3, "timestampSeconds": 10.5},
            {"shotId": 4, "cameraClass": 3, "timestampSeconds": 11.5},
        ]
    }

    _deduplicate_cross_shot_fragments(payload, action_index=action_index)

    assert len(payload["events"]) == 2
    assert payload["automaticCrossShotDeduplication"]["suppressed"] == []


def test_prefers_same_camera_motion_after_isolated_boundary_recovery() -> None:
    payload = {
        "events": [
            {
                "eventRef": "recovered-boundary",
                "timestampSeconds": 10.0,
                "shotId": 1,
                "cameraClass": 2,
                "detectionMode": "isolated_empty_shot_boundary",
                "motionWindow": None,
            },
            {
                "eventRef": "observed-motion",
                "timestampSeconds": 10.875,
                "shotId": 4,
                "cameraClass": 2,
                "detectionMode": "motion_only_boundary",
                "motionWindow": {"peakScore": 0.05},
            },
        ],
        "summary": {"candidateCount": 2},
    }
    action_index = {
        "frames": [
            {"shotId": 1, "cameraClass": 2, "timestampSeconds": 9.0},
            {"shotId": 1, "cameraClass": 2, "timestampSeconds": 10.0},
            {"shotId": 4, "cameraClass": 2, "timestampSeconds": 10.5},
            {"shotId": 4, "cameraClass": 2, "timestampSeconds": 11.5},
        ]
    }

    _deduplicate_cross_shot_fragments(payload, action_index=action_index)

    assert len(payload["events"]) == 1
    assert payload["events"][0]["timestampSeconds"] == 10.875
    assert payload["events"][0]["crossShotMerge"]["reason"] == (
        "isolated_then_observed_motion"
    )


def test_attaches_cross_shot_after_without_claiming_persistence() -> None:
    payload = {
        "events": [
            {
                "eventRef": "boundary-action",
                "timestampSeconds": 10.75,
                "shotId": 1,
                "evidence": [
                    {"role": "before", "image": "before.jpg"},
                    {"role": "action", "image": "action.jpg"},
                ],
                "evidenceComplete": False,
            }
        ]
    }
    action_index = {
        "frames": [
            {
                "shotId": 1,
                "cameraClass": 2,
                "timestampSeconds": 10.75,
                "image": "shot1-end.jpg",
            },
            {
                "shotId": 2,
                "cameraClass": 3,
                "timestampSeconds": 10.875,
                "image": "shot2-start.jpg",
            },
        ]
    }

    _attach_cross_shot_after_context(payload, action_index=action_index)

    event = payload["events"][0]
    assert [value["role"] for value in event["evidence"]] == [
        "before",
        "action",
        "after",
    ]
    assert event["evidence"][-1]["scope"] == "cross_shot_context"
    assert event["evidence"][-1]["supportsPersistentRiverChange"] is False
    assert event["evidenceComplete"] is False


def test_resolved_seat_is_enriched_with_opening_participant_identity(
    tmp_path,
    monkeypatch,
) -> None:
    image_path = tmp_path / "frame.jpg"
    Image.fromarray(np.zeros((20, 20, 3), dtype=np.uint8)).save(image_path)
    monkeypatch.setattr(
        automatic_river_scan,
        "player_panel_presence_score",
        lambda *args, **kwargs: 1.0,
    )
    monkeypatch.setattr(
        automatic_river_scan,
        "read_physical_nameplate",
        lambda *args, **kwargs: SimpleNamespace(
            player="player-2",
            status="resolved",
            to_dict=lambda: {
                "player": "player-2",
                "status": "resolved",
                "manualLabelsUsed": False,
            },
        ),
    )
    monkeypatch.setattr(
        automatic_river_scan,
        "seat_colour_prototypes",
        lambda *args, **kwargs: tuple(
            np.zeros(36, dtype=np.float32) for _ in range(4)
        ),
    )
    monkeypatch.setattr(
        automatic_river_scan,
        "rank_rail_seats",
        lambda *args, **kwargs: [
            SeatColourMatch(seat=2, distance=0.1),
            SeatColourMatch(seat=1, distance=0.3),
            SeatColourMatch(seat=0, distance=0.4),
            SeatColourMatch(seat=3, distance=0.5),
        ],
    )
    payload = {
        "events": [{"evidence": [{"image": "frame.jpg"}]}],
        "summary": {"candidateCount": 1},
    }
    participants = {
        "players": [
            {
                "seat": seat,
                "player": f"player-{seat}",
                "team": f"team-{seat}",
                "points": 25000,
            }
            for seat in range(4)
        ]
    }

    _attach_automatic_panel_seats(
        payload,
        action_index={"frames": [{"image": "frame.jpg"}]},
        action_index_path=tmp_path / "action_scan.json",
        participants=participants,
        identity_evidence_dir=tmp_path / "identity",
        profile=_profile(),
    )

    event = payload["events"][0]
    assert event["actor"] == 2
    assert event["actorIdentity"] == {
        "seat": 2,
        "player": "player-2",
        "team": "team-2",
        "openingPoints": 25000,
        "source": "opening_participants",
        "manualLabelsUsed": False,
    }
    assert payload["participantIdentityMappingGate"] == {
        "gatePassed": False,
        "reasons": ["one_or_more_participant_seats_have_no_observation"],
        "missingParticipantSeats": [0, 1, 3],
        "unresolvedCandidateCount": 0,
        "manualLabelsUsed": False,
    }


def test_plate_clusters_include_resolved_and_unresolved_events(
    tmp_path,
    monkeypatch,
) -> None:
    image_path = tmp_path / "plate.png"
    Image.fromarray(np.zeros((20, 40, 3), dtype=np.uint8)).save(image_path)
    events = [
        {
            "eventRef": f"event-{index}",
            "physicalNameplateOcr": {
                "readings": [{"evidenceImages": [str(image_path)]}]
            },
            "auxiliarySeatEvidence": {"bestSeat": index},
            **({"actor": index} if index in (1, 3) else {}),
        }
        for index in range(4)
    ]
    monkeypatch.setattr(
        automatic_river_scan,
        "cluster_nameplate_descriptors",
        lambda descriptors, class_count: (
            [0, 1, 2, 3],
            [0, 1, 2, 3],
            [(0.1, 0.3)] * 4,
        ),
    )
    participants = {
        seat: {
            "player": f"player-{seat}",
            "team": f"team-{seat}",
            "points": 25000,
        }
        for seat in range(4)
    }
    counts = [2, 0, 0, 2]

    result = _infer_unresolved_nameplate_clusters(
        events,
        participant_by_seat=participants,
        counts=counts,
    )

    assert result["status"] == "unresolved"
    assert result["usedForActorResolution"] is False
    assert counts == [2, 0, 0, 2]
    assert [event["nameplateAppearanceClass"] for event in events] == [0, 1, 2, 3]
    assert result["clusterCount"] == 4
    assert result["bestDirectOcrSeedVoteTotal"] == 2
    assert result["provisionalAssignments"] == []


def test_resolves_plate_classes_from_ocr_anchors_and_clear_cycle() -> None:
    class_sequence = [0, 2, 3, 1] * 4 + [0, 0]
    events = [
        {
            "eventRef": f"event-{index}",
            "nameplateAppearanceClass": plate_class,
            **(
                {"actor": 1, "actorCandidates": [1]}
                if plate_class == 2 and index in (1, 5)
                else {}
            ),
            **(
                {"actor": 3, "actorCandidates": [3]}
                if plate_class == 1 and index == 3
                else {}
            ),
        }
        for index, plate_class in enumerate(class_sequence)
    ]
    participants = {
        seat: {
            "player": f"player-{seat}",
            "team": f"team-{seat}",
            "points": 25000,
        }
        for seat in range(4)
    }

    result = _resolve_nameplate_appearance_classes(
        events,
        participant_by_seat=participants,
    )

    assert result["status"] == "resolved"
    assert result["classToSeat"] == {"0": 0, "1": 3, "2": 1, "3": 2}
    assert result["perSeatCandidateCount"] == [6, 4, 4, 4]
    assert len(result["sequenceAnomaliesBeforeCallResolution"]) == 1
    assert all("actor" in event for event in events)


def test_does_not_resolve_plate_classes_when_sequence_is_ambiguous() -> None:
    events = [
        {"eventRef": f"event-{index}", "nameplateAppearanceClass": index}
        for index in range(4)
    ]
    participants = {
        seat: {
            "player": f"player-{seat}",
            "team": f"team-{seat}",
            "points": 25000,
        }
        for seat in range(4)
    }

    result = _resolve_nameplate_appearance_classes(
        events,
        participant_by_seat=participants,
    )

    assert result["status"] == "unresolved"
    assert all("actor" not in event for event in events)


def test_plate_class_majority_can_override_one_ocr_outlier() -> None:
    class_sequence = [0, 2, 3, 1] * 4
    events = [
        {
            "eventRef": f"event-{index}",
            "nameplateAppearanceClass": plate_class,
            **(
                {"actor": 1, "actorCandidates": [1]}
                if plate_class == 2
                else {}
            ),
        }
        for index, plate_class in enumerate(class_sequence)
    ]
    events[1]["actor"] = 0
    participants = {
        seat: {
            "player": f"player-{seat}",
            "team": f"team-{seat}",
            "points": 25000,
        }
        for seat in range(4)
    }

    result = _resolve_nameplate_appearance_classes(
        events,
        participant_by_seat=participants,
    )

    assert result["status"] == "resolved"
    assert events[1]["actor"] == 1
    assert result["directOcrConflicts"] == [
        {"eventRef": "event-1", "directOcrActor": 0, "classResolvedActor": 1}
    ]


def test_single_ocr_vote_does_not_create_a_hard_seed() -> None:
    class_sequence = [0, 2, 3, 1] * 4
    events = [
        {"eventRef": f"event-{index}", "nameplateAppearanceClass": plate_class}
        for index, plate_class in enumerate(class_sequence)
    ]
    events[1]["actor"] = 1
    events[5]["actor"] = 1
    events[3]["actor"] = 1
    participants = {
        seat: {
            "player": f"player-{seat}",
            "team": f"team-{seat}",
            "points": 25000,
        }
        for seat in range(4)
    }

    result = _resolve_nameplate_appearance_classes(
        events,
        participant_by_seat=participants,
    )

    assert result["status"] == "resolved"
    assert result["ocrSeedConstraints"] == {"2": 1}
    assert result["classToSeat"] == {"0": 0, "1": 3, "2": 1, "3": 2}


def test_deduplicates_short_same_camera_boundary_fragment() -> None:
    payload = {
        "events": [
            {
                "eventRef": "old-1",
                "timestampSeconds": 10.0,
                "cameraClass": 2,
                "detectionMode": "motion_only_boundary",
            },
            {
                "eventRef": "old-2",
                "timestampSeconds": 10.5,
                "cameraClass": 2,
                "detectionMode": "persistent_tile",
            },
            {
                "eventRef": "old-3",
                "timestampSeconds": 11.0,
                "cameraClass": 3,
                "detectionMode": "persistent_tile",
            },
        ],
        "summary": {"candidateCount": 3},
    }

    _deduplicate_boundary_fragments(payload)

    assert payload["summary"]["candidateCount"] == 2
    assert payload["events"][0]["timestampSeconds"] == 10.5
    assert payload["events"][0]["mergedEventRefs"] == ["old-1", "old-2"]
    assert payload["automaticDeduplication"]["inputCandidateCount"] == 3


def test_recovers_isolated_stable_empty_shot_boundary() -> None:
    payload = {
        "events": [
            {"eventRef": "a", "timestampSeconds": 10.0},
            {"eventRef": "b", "timestampSeconds": 20.0},
        ],
        "summary": {
            "candidateCount": 2,
            "shotsWithoutCompleteMotionDetails": [
                {
                    "shotId": 8,
                    "cameraClass": 2,
                    "startSeconds": 13.0,
                    "endSeconds": 15.0,
                    "frameCount": 17,
                    "endImage": "frames/frame_8.jpg",
                }
            ],
        },
    }

    _recover_isolated_empty_shot_boundaries(payload)

    assert payload["summary"]["candidateCount"] == 3
    assert payload["events"][1]["timestampSeconds"] == 15.0
    assert (
        payload["events"][1]["detectionMode"]
        == "isolated_empty_shot_boundary"
    )
    assert payload["automaticBoundaryRecovery"]["recoveredShotIds"] == [8]


def test_recovers_leading_stable_boundary_before_first_complete_motion() -> None:
    payload = {
        "events": [{"eventRef": "a", "timestampSeconds": 20.0}],
        "summary": {
            "candidateCount": 1,
            "shotsWithoutCompleteMotionDetails": [
                {
                    "shotId": 4,
                    "cameraClass": 2,
                    "startSeconds": 12.0,
                    "endSeconds": 15.0,
                    "frameCount": 9,
                    "endImage": "frames/frame_4.jpg",
                }
            ],
        },
    }

    _recover_isolated_empty_shot_boundaries(payload)

    assert payload["summary"]["candidateCount"] == 2
    assert payload["events"][0]["boundaryPosition"] == "leading"
    assert payload["automaticBoundaryRecovery"]["leadingRecoveredCount"] == 1


def test_recovers_close_empty_shot_between_different_player_cameras() -> None:
    payload = {
        "events": [
            {
                "eventRef": "a",
                "timestampSeconds": 10.0,
                "cameraClass": 5,
            },
            {
                "eventRef": "b",
                "timestampSeconds": 11.0,
                "cameraClass": 3,
                "detectionMode": "persistent_tile",
            },
        ],
        "summary": {
            "candidateCount": 2,
            "shotsWithoutCompleteMotionDetails": [
                {
                    "shotId": 9,
                    "cameraClass": 2,
                    "startSeconds": 10.2,
                    "endSeconds": 10.7,
                    "frameCount": 18,
                    "endImage": "frames/frame_9.jpg",
                }
            ],
        },
    }

    _recover_isolated_empty_shot_boundaries(payload)

    assert payload["summary"]["candidateCount"] == 3
    recovered = payload["events"][1]
    assert recovered["cameraClass"] == 2
    assert recovered["neighborCameraEvidence"] == {
        "previousIsOtherCamera": True,
        "followingIsOtherCamera": True,
    }


def test_maps_four_opening_plate_classes_to_dealer_cycle() -> None:
    payload = {
        "events": [
            {"eventRef": "a", "anonymousActorClass": 3},
            {"eventRef": "b", "anonymousActorClass": 1},
            {"eventRef": "c", "anonymousActorClass": 0},
            {"eventRef": "d", "anonymousActorClass": 2},
            {"eventRef": "e", "anonymousActorClass": 3},
        ]
    }

    _map_opening_cycle_to_seats(payload)

    assert [value["actor"] for value in payload["events"]] == [0, 1, 2, 3, 0]
    assert payload["automaticSeatMapping"]["perSeatCandidateCount"] == [2, 1, 1, 1]
    assert (
        payload["automaticSeatMapping"]["sequenceAnomaliesBeforeCallResolution"]
        == []
    )


def test_collapses_consecutive_same_actor_using_change_strength() -> None:
    payload = {
        "events": [
            {
                "eventRef": "weak",
                "actor": 1,
                "changeCandidate": {"score": 10.0},
            },
            {
                "eventRef": "strong",
                "actor": 1,
                "changeCandidate": {"score": 30.0},
            },
            {
                "eventRef": "next",
                "actor": 2,
                "changeCandidate": {"score": 5.0},
            },
        ],
        "automaticSeatMapping": {},
        "summary": {"candidateCount": 3},
    }

    _collapse_consecutive_same_actor_candidates(payload)

    assert payload["summary"]["candidateCount"] == 2
    assert payload["events"][0]["changeCandidate"]["score"] == 30.0
    assert payload["automaticSeatMapping"]["perSeatCandidateCount"] == [0, 1, 1, 0]


def test_actor_deduplication_does_not_crash_when_actor_is_unresolved() -> None:
    payload = {
        "events": [
            {"eventRef": "a", "actorCandidates": [0, 1, 2, 3]},
            {"eventRef": "b", "actorCandidates": [0, 1, 2, 3]},
        ],
        "automaticSeatMapping": {
            "status": "failed",
            "reason": "unresolved",
        },
        "summary": {"candidateCount": 2},
    }

    _collapse_consecutive_same_actor_candidates(payload)

    assert len(payload["events"]) == 2
    assert payload["automaticSeatMapping"]["perSeatCandidateCount"] == [0, 0, 0, 0]


def test_same_actor_conflict_is_flagged_without_deleting_candidates() -> None:
    payload = {
        "events": [
            {"eventRef": "a", "actor": 0},
            {"eventRef": "b", "actor": 0},
            {"eventRef": "c", "actor": 2},
        ],
        "summary": {"candidateCount": 3},
    }

    _flag_consecutive_same_actor_candidates(payload)

    assert [event["eventRef"] for event in payload["events"]] == ["a", "b", "c"]
    assert payload["summary"]["candidateCount"] == 3
    assert payload["automaticActorSequenceConflictDetection"]["conflictCount"] == 1
    assert payload["events"][1]["actorSequenceConflict"]["previousEventRef"] == "a"


def test_only_short_same_actor_fragments_are_deduplicated() -> None:
    payload = {
        "events": [
            {
                "eventRef": "a",
                "timestampSeconds": 10.0,
                "actor": 0,
                "changeCandidate": {"score": 1.0},
            },
            {
                "eventRef": "b",
                "timestampSeconds": 12.0,
                "actor": 0,
                "changeCandidate": {"score": 2.0},
            },
            {
                "eventRef": "c",
                "timestampSeconds": 18.0,
                "actor": 0,
                "changeCandidate": {"score": 3.0},
            },
        ],
        "summary": {"candidateCount": 3},
        "automaticSeatMapping": {},
    }

    _deduplicate_short_same_actor_turn_fragments(payload)

    assert [event["timestampSeconds"] for event in payload["events"]] == [12.0, 18.0]
    assert payload["automaticShortSameActorDeduplication"]["outputCandidateCount"] == 2
    assert payload["automaticSeatMapping"]["perSeatCandidateCount"] == [2, 0, 0, 0]


def test_same_camera_continuity_merges_longer_same_actor_fragments() -> None:
    payload = {
        "events": [
            {
                "eventRef": "a",
                "timestampSeconds": 10.0,
                "actor": 0,
                "cameraClass": 5,
            },
            {
                "eventRef": "b",
                "timestampSeconds": 16.0,
                "actor": 0,
                "cameraClass": 5,
            },
        ],
        "summary": {"candidateCount": 2},
        "automaticSeatMapping": {},
        "automaticSelection": {"selectedCameraClasses": [2, 3, 4, 5]},
    }
    action_index = {
        "frames": [
            {
                "timestampSeconds": 13.0,
                "sceneClass": "table",
                "cameraClass": 5,
            }
        ]
    }

    _deduplicate_short_same_actor_turn_fragments(
        payload, action_index=action_index
    )

    assert len(payload["events"]) == 1
    assert payload["automaticShortSameActorDeduplication"]["suppressed"][0][
        "cameraContinuity"
    ] is True


def test_other_player_camera_prevents_long_gap_merge() -> None:
    payload = {
        "events": [
            {
                "eventRef": "a",
                "timestampSeconds": 10.0,
                "actor": 0,
                "cameraClass": 5,
            },
            {
                "eventRef": "b",
                "timestampSeconds": 16.0,
                "actor": 0,
                "cameraClass": 5,
            },
        ],
        "summary": {"candidateCount": 2},
        "automaticSeatMapping": {},
        "automaticSelection": {"selectedCameraClasses": [2, 3, 4, 5]},
    }
    action_index = {
        "frames": [
            {
                "timestampSeconds": 13.0,
                "sceneClass": "table",
                "cameraClass": 3,
            }
        ]
    }

    _deduplicate_short_same_actor_turn_fragments(
        payload, action_index=action_index
    )

    assert len(payload["events"]) == 2


def test_discard_upper_bound_gate_rejects_more_than_seventy_actions() -> None:
    payload = {
        "events": [{"eventRef": f"d-{index}"} for index in range(71)],
        "summary": {},
    }

    passed = apply_discard_action_upper_bound_gate(payload)

    assert passed is False
    assert payload["summary"]["candidatePromotionEligible"] is False
    assert payload["summary"]["boundaryDecisionEligible"] is False
    assert "does not identify which cause applies" in payload["summary"]["reason"]
    assert payload["summary"]["status"] == "failed"
    assert payload["summary"]["discardActionUpperBoundExceeded"] is True


def test_discard_upper_bound_gate_accepts_seventy_actions() -> None:
    payload = {
        "events": [{"eventRef": f"d-{index}"} for index in range(70)],
        "summary": {},
    }

    assert apply_discard_action_upper_bound_gate(payload) is True
    assert payload["summary"]["candidatePromotionEligible"] is False
    assert payload["summary"]["boundaryDecisionEligible"] is False
    assert payload["summary"]["discardActionUpperBoundExceeded"] is False


def test_final_discard_detection_does_not_overwrite_upper_bound_failure(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        automatic_river_scan,
        "detect_automatic_discard_motion_candidates",
        lambda *args, **kwargs: {
            "events": [
                {
                    "eventRef": f"d-{index}",
                    "timestampSeconds": float(index),
                    "actor": index % 4,
                }
                for index in range(71)
            ],
            "summary": {"candidateCount": 71},
            "automaticSelection": {"selectedCameraClasses": []},
            "automaticSeatMapping": {"perSeatCandidateCount": [18, 18, 18, 17]},
            "manualLabelsUsed": False,
        },
    )
    monkeypatch.setattr(
        automatic_river_scan,
        "_attach_automatic_panel_seats",
        lambda payload, **kwargs: payload.update(
            {
                "participantIdentityMappingGate": {
                    "gatePassed": True,
                    "unresolvedCandidateCount": 0,
                }
            }
        ),
    )
    monkeypatch.setattr(
        automatic_river_scan,
        "_deduplicate_short_same_actor_turn_fragments",
        lambda payload, **kwargs: None,
    )
    participants = {
        "artifactType": "opening_participants",
        "manualLabelsUsed": False,
        "gatePassed": True,
        "teamAssignmentMargin": 1.0,
        "minimumTeamAssignmentMargin": 0.1,
        "teamAssignment": {"ambiguous": False},
        "players": [
            {
                "seat": seat,
                "player": f"P{seat}",
                "team": team,
                "points": 25000,
                "status": "resolved",
            }
            for seat, team in enumerate(
                ("EARTH JETS", "BEAST X", "赤坂ドリブンズ", "U-NEXT Pirates")
            )
        ],
    }

    result = detect_automatic_discard_candidates(
        {"frames": []},
        action_index_path=tmp_path / "action.json",
        participants=participants,
        identity_evidence_dir=tmp_path / "identity",
        profile=_profile(),
    )

    assert result["summary"]["status"] == "failed"
    assert result["summary"]["discardActionUpperBoundExceeded"] is True


def _participants_with_points(points: list[int]) -> dict:
    return {
        "artifactType": "opening_participants",
        "manualLabelsUsed": False,
        "players": [
            {
                "seat": seat,
                "points": value,
                "pointsConsensus": 1.0,
            }
            for seat, value in enumerate(points)
        ],
    }


def test_does_not_suppress_terminal_motion_from_three_payer_scores_alone() -> None:
    payload = {
        "events": [
            {"eventRef": "discard", "timestampSeconds": 90.0, "actor": 2},
            {"eventRef": "draw", "timestampSeconds": 95.0, "actor": 3},
        ],
        "summary": {"candidateCount": 2},
        "automaticSeatMapping": {"perSeatCandidateCount": [0, 0, 1, 1]},
    }
    _suppress_terminal_tsumo_motion(
        payload,
        current_participants=_participants_with_points(
            [24000, 24500, 27000, 24500]
        ),
        next_round_participants=_participants_with_points(
            [22000, 20500, 25000, 32500]
        ),
        action_index={"frames": [{"timestampSeconds": 100.0}]},
    )

    assert [event["eventRef"] for event in payload["events"]] == [
        "discard",
        "draw",
    ]
    assert payload["summary"]["candidateCount"] == 2
    assert (
        payload["automaticTerminalOutcomeFiltering"]["status"]
        == "not_applied"
    )
    assert payload["automaticTerminalOutcomeFiltering"]["resultTypeRequired"]


def test_one_tenpai_draw_is_not_misclassified_as_dealer_1000_all() -> None:
    payload = {
        "events": [
            {"eventRef": "previous", "timestampSeconds": 90.0, "actor": 3},
            {"eventRef": "last-discard", "timestampSeconds": 95.0, "actor": 0},
        ],
        "summary": {"candidateCount": 2},
        "automaticSeatMapping": {"perSeatCandidateCount": [1, 0, 0, 1]},
    }
    _suppress_terminal_tsumo_motion(
        payload,
        current_participants=_participants_with_points(
            [25000, 25000, 25000, 25000]
        ),
        next_round_participants=_participants_with_points(
            [28000, 24000, 24000, 24000]
        ),
        action_index={"frames": [{"timestampSeconds": 100.0}]},
    )

    assert len(payload["events"]) == 2
    assert payload["automaticTerminalOutcomeFiltering"]["status"] == "not_applied"


def test_does_not_suppress_terminal_candidate_for_non_tsumo_transition() -> None:
    payload = {
        "events": [
            {"eventRef": "previous", "timestampSeconds": 90.0, "actor": 2},
            {"eventRef": "ron-discard", "timestampSeconds": 95.0, "actor": 3},
        ],
        "summary": {"candidateCount": 2},
        "automaticSeatMapping": {"perSeatCandidateCount": [0, 0, 1, 1]},
    }
    _suppress_terminal_tsumo_motion(
        payload,
        current_participants=_participants_with_points(
            [25000, 25000, 25000, 25000]
        ),
        next_round_participants=_participants_with_points(
            [25000, 25000, 33000, 17000]
        ),
        action_index={"frames": [{"timestampSeconds": 100.0}]},
    )

    assert len(payload["events"]) == 2
    assert payload["automaticTerminalOutcomeFiltering"]["status"] == "not_applied"
