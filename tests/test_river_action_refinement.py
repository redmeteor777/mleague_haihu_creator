from __future__ import annotations

import numpy as np

from mleague_haihu_creator.river_action_refinement import (
    choose_refined_observation,
    prefer_richer_partial_evidence,
    refresh_refinement_summary,
    split_camera_segments,
)
from mleague_haihu_creator.river_tracking import (
    RiverActionObservation,
    RiverFrame,
)


def _frame(index: int, value: int = 20) -> RiverFrame:
    rgb = np.full((40, 60, 3), value, dtype=np.uint8)
    return RiverFrame(index, index / 30, rgb)


def test_split_camera_segments_keeps_local_motion_and_splits_hard_cut() -> None:
    first = _frame(0)
    local = _frame(1)
    local.rgb[10:20, 10:20] = 200
    cut = _frame(2, 230)

    result = split_camera_segments(
        [first, local, cut],
        cut_threshold=0.20,
    )

    assert [[frame.frame_index for frame in value] for value in result] == [
        [0, 1],
        [2],
    ]


def test_choose_refined_observation_prefers_nearest_action() -> None:
    frames = [_frame(index) for index in range(8)]
    early = RiverActionObservation(
        before=frames[0],
        action=frames[1],
        after=frames[2],
        confirmation=frames[3],
        motion_start_frame_index=1,
        motion_end_frame_index=1,
        peak_motion_score=0.1,
    )
    late = RiverActionObservation(
        before=frames[4],
        action=frames[5],
        after=frames[6],
        confirmation=frames[7],
        motion_start_frame_index=5,
        motion_end_frame_index=5,
        peak_motion_score=0.1,
    )

    result = choose_refined_observation(
        [early, late],
        coarse_timestamp_seconds=frames[5].timestamp_seconds,
    )

    assert result is late


def test_refresh_refinement_summary_counts_upgraded_evidence() -> None:
    result = {
        "events": [
            {
                "evidenceComplete": True,
                "evidence": [
                    {"role": "before"},
                    {"role": "action"},
                    {"role": "after"},
                ],
            },
            {"evidenceComplete": False, "evidence": [{"role": "action"}]},
            {"evidenceComplete": True, "evidence": []},
        ],
        "summary": {"candidateCount": 99, "completeEvidenceCount": 1},
    }

    refresh_refinement_summary(result)

    assert result["summary"]["candidateCount"] == 3
    assert result["summary"]["completeEvidenceCount"] == 2
    assert result["summary"]["threeRoleEvidenceCount"] == 1


def test_richer_partial_evidence_replaces_shot_end_only_evidence() -> None:
    event = {
        "timestampSeconds": 10.0,
        "evidence": [
            {"role": "shot_end", "image": "coarse.jpg"},
            {
                "role": "after",
                "image": "next-shot.jpg",
                "scope": "cross_shot_context",
            },
        ],
        "detectionMode": "isolated_empty_shot_boundary",
    }
    refined = [
        {"role": "before", "image": "before.jpg"},
        {"role": "action", "image": "action.jpg"},
    ]

    changed = prefer_richer_partial_evidence(
        event,
        evidence=refined,
        timestamp_seconds=10.25,
        detection_mode="motion_only_boundary",
    )

    assert changed is True
    assert event["timestampSeconds"] == 10.25
    assert event["evidence"] == [
        *refined,
        {"role": "shot_end", "image": "coarse.jpg"},
        {
            "role": "after",
            "image": "next-shot.jpg",
            "scope": "cross_shot_context",
        },
    ]
    assert event["detectionMode"] == "motion_only_boundary"
