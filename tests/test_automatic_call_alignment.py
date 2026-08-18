from __future__ import annotations

import numpy as np

from mleague_haihu_creator import automatic_call_alignment as module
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


def test_aligns_meld_owner_to_latest_preceding_owner_discard(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        module,
        "_actor_prototypes",
        lambda *_args: {
            actor: np.asarray([actor], dtype=np.float32)
            for actor in range(4)
        },
    )
    monkeypatch.setattr(
        module,
        "_read_descriptor",
        lambda path, _profile: np.asarray(
            [0 if path.name == "owner0.jpg" else 2], dtype=np.float32
        ),
    )
    monkeypatch.setattr(
        module,
        "descriptor_distance",
        lambda left, right: float(abs(left[0] - right[0])),
    )
    discards = {
        "artifactType": "automatic_river_action_candidates",
        "roundId": "east1",
        "sourceActionScan": "scan/action_scan.json",
        "automaticSelection": {"manualLabelsUsed": False},
        "events": [
            {
                "eventRef": f"d{index}",
                "timestampSeconds": float(index),
                "actor": (index - 1) % 4,
            }
            for index in range(1, 9)
        ],
    }
    melds = {
        "artifactType": "meld_inset_observations",
        "contentStates": [
            {
                "contentStateRef": "m1",
                "firstSeenAt": 5.5,
                "representativeImage": "owner0.jpg",
                "candidateFineScanWindow": {
                    "startSeconds": 0.0,
                    "endSeconds": 8.5,
                },
            },
            {
                "contentStateRef": "m2",
                "firstSeenAt": 7.5,
                "representativeImage": "owner2.jpg",
                "candidateFineScanWindow": {
                    "startSeconds": 0.0,
                    "endSeconds": 10.5,
                },
            },
        ],
    }

    result = module.align_meld_states_to_discard_turns(
        discards, melds, profile=_profile()
    )

    assert result["summary"]["callStartCount"] == 2
    assert result["summary"]["drawStartCount"] == 6
    assert result["calls"][0]["callerDiscardEventRef"] == "d5"
    assert result["calls"][0]["targetDiscardEventRef"] == "d4"
    assert result["calls"][1]["callerDiscardEventRef"] == "d7"
    assert result["calls"][1]["kindCandidates"] == [
        "chi",
        "pon",
        "daiminkan",
    ]
