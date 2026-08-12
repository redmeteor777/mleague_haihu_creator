from pathlib import Path

import numpy as np
from PIL import Image

from mleague_haihu_creator.later_river_confirmation import (
    find_later_same_camera_river_changes,
)
from mleague_haihu_creator.river_tracking import RiverLayout


def test_emits_single_later_persistent_change_as_candidate_only(tmp_path: Path) -> None:
    frames = tmp_path / "frames"
    frames.mkdir()
    before = np.full((100, 120, 3), (30, 110, 80), dtype=np.uint8)
    after = before.copy()
    after[35:50, 45:65] = 230
    Image.fromarray(before).save(frames / "before.jpg")
    Image.fromarray(after).save(frames / "after.jpg")
    Image.fromarray(after).save(frames / "confirm.jpg")
    discards = {
        "roundId": "1z1-0",
        "manualLabelsUsed": False,
        "events": [
            {
                "eventRef": "d1",
                "timestampSeconds": 10.0,
                "cameraClass": 2,
                "shotId": 1,
                "postDiscardOutcome": {"kind": "unresolved_after_context"},
                "evidence": [{"role": "before", "image": "frames/before.jpg"}],
            }
        ],
    }
    index = {
        "frames": [
            {
                "sceneClass": "table",
                "cameraClass": 2,
                "shotId": 2,
                "timestampSeconds": 15.0,
                "image": "frames/after.jpg",
            },
            {
                "sceneClass": "table",
                "cameraClass": 2,
                "shotId": 2,
                "timestampSeconds": 15.1,
                "image": "frames/confirm.jpg",
            },
        ]
    }

    result = find_later_same_camera_river_changes(
        discards,
        index,
        discard_artifact_path=tmp_path / "discards.json",
        action_index_path=tmp_path / "action.json",
        layout=RiverLayout(
            change_roi=(0.0, 0.0, 1.0, 1.0),
            patch_padding=(0.0, 0.0, 0.0, 0.0),
        ),
        minimum_changed_pixels=40,
        minimum_registration_score=0.0,
    )

    assert result["summary"]["singleChangeCandidateCount"] == 1
    assert result["observations"][0]["status"] == "single_change_candidate"
    assert result["promotionPolicy"]["automaticallyPromoted"] is False
