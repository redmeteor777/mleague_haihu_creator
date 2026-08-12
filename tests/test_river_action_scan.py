from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from mleague_haihu_creator.river_action_scan import (
    detect_discard_action_candidates,
)
from mleague_haihu_creator.river_tracking import RiverLayout


def _write(path: Path, value: np.ndarray) -> None:
    Image.fromarray(value).save(path)


def test_action_scan_creates_before_action_after_discard_candidate(
    tmp_path: Path,
) -> None:
    frames = tmp_path / "frames"
    frames.mkdir()
    before = np.zeros((100, 160, 3), dtype=np.uint8)
    before[:] = (20, 115, 80)
    hand = before.copy()
    hand[20:80, 30:140] = (190, 145, 115)
    placed = before.copy()
    placed[35:60, 70:110] = (225, 220, 205)
    values = (before, hand, placed, placed.copy(), placed.copy())
    for index, value in enumerate(values):
        _write(frames / f"frame_{index:06d}.jpg", value)
    index_path = tmp_path / "action_scan.json"
    action_index = {
        "roundId": "1z1-0",
        "frames": [
            {
                "index": index,
                "timestampSeconds": index / 8,
                "image": f"frames/frame_{index:06d}.jpg",
                "sceneClass": "table",
                "shotId": 1,
                "cameraClass": 2,
            }
            for index in range(len(values))
        ],
    }
    layout = RiverLayout(
        change_roi=(0.0, 0.0, 1.0, 1.0),
        patch_padding=(0.0, 0.0, 0.0, 0.0),
    )

    result = detect_discard_action_candidates(
        action_index,
        action_index_path=index_path,
        layouts={2: layout},
        minimum_changed_pixels=50,
        motion_threshold=0.01,
    )

    assert result["summary"]["candidateCount"] == 1
    event = result["events"][0]
    assert event["kind"] == "discard"
    assert [value["role"] for value in event["evidence"]] == [
        "before",
        "action",
        "after",
    ]
    assert event["detectionMode"] == "persistent_tile"
    assert event["evidence"][1]["image"].endswith("frame_000001.jpg")
    assert result["detectorConfiguration"]["oneCandidatePerShot"] is True


def test_one_candidate_per_shot_uses_last_complete_motion_episode(
    tmp_path: Path,
) -> None:
    frames = tmp_path / "frames"
    frames.mkdir()
    felt = np.zeros((100, 160, 3), dtype=np.uint8)
    felt[:] = (20, 115, 80)
    first_hand = felt.copy()
    first_hand[20:80, 20:70] = (190, 145, 115)
    first_placed = felt.copy()
    first_placed[35:60, 30:55] = (225, 220, 205)
    second_hand = first_placed.copy()
    second_hand[20:80, 80:145] = (190, 145, 115)
    second_placed = first_placed.copy()
    second_placed[35:60, 100:125] = (225, 220, 205)
    values = (
        felt,
        first_hand,
        first_placed,
        first_placed.copy(),
        first_placed.copy(),
        second_hand,
        second_placed,
        second_placed.copy(),
        second_placed.copy(),
    )
    for index, value in enumerate(values):
        _write(frames / f"frame_{index:06d}.jpg", value)
    index_path = tmp_path / "action_scan.json"
    action_index = {
        "roundId": "1z1-0",
        "frames": [
            {
                "index": index,
                "timestampSeconds": index / 8,
                "image": f"frames/frame_{index:06d}.jpg",
                "sceneClass": "table",
                "shotId": 1,
                "cameraClass": 2,
            }
            for index in range(len(values))
        ],
    }
    layout = RiverLayout(
        change_roi=(0.0, 0.0, 1.0, 1.0),
        patch_padding=(0.0, 0.0, 0.0, 0.0),
    )

    result = detect_discard_action_candidates(
        action_index,
        action_index_path=index_path,
        layouts={2: layout},
        minimum_changed_pixels=50,
        motion_threshold=0.01,
    )

    assert result["summary"]["candidateCount"] == 1
    assert result["events"][0]["timestampSeconds"] == 0.625


def test_unmapped_camera_class_is_skipped(tmp_path: Path) -> None:
    action_index = {
        "roundId": "1z1-0",
        "frames": [
            {
                "index": 0,
                "timestampSeconds": 0.0,
                "image": "unused.jpg",
                "sceneClass": "table",
                "shotId": 1,
                "cameraClass": 9,
            }
        ],
    }

    result = detect_discard_action_candidates(
        action_index,
        action_index_path=tmp_path / "action_scan.json",
        layouts={},
    )

    assert result["events"] == []
    assert result["summary"]["skippedUnmappedTableFrames"] == 1
