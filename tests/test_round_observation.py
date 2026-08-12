from __future__ import annotations

from pathlib import Path

import numpy as np

from mleague_haihu_creator.hand_vision import HandRowCandidate
from mleague_haihu_creator.round_observation import (
    HandFrameObservation,
    segment_hand_shots,
    hand_visual_distance,
    visual_distance,
)
from mleague_haihu_creator.nameplate import NameplateColorCandidate


def _observation(index: int, signature_value: float, quality_score: float = 100.0) -> HandFrameObservation:
    return HandFrameObservation(
        frame_index=index,
        timestamp_seconds=10.0 + index / 2,
        image_path=Path(f"frame_{index:04d}.jpg"),
        hand=HandRowCandidate((1, 2, 30, 20), 100, 0.5, quality_score),
        sharpness=100.0,
        visual_signature=np.full((18, 32, 3), signature_value, dtype=np.float32),
    )


def test_visual_distance_is_zero_for_equal_signatures() -> None:
    value = np.zeros((18, 32, 3), dtype=np.float32)
    assert visual_distance(value, value) == 0.0


def test_segment_hand_shots_bridges_short_detection_gap() -> None:
    shots = segment_hand_shots([_observation(1, 0), _observation(3, 0)])
    assert len(shots) == 1
    assert shots[0].frame_count == 2


def test_segment_hand_shots_splits_on_camera_cut() -> None:
    first = _observation(1, 0)
    second = _observation(2, 255)
    shots = segment_hand_shots([first, second], cut_threshold=0.1)
    assert len(shots) == 2


def test_segment_splits_when_hand_changes_inside_same_camera() -> None:
    first = _observation(1, 0)
    second = _observation(2, 0)
    first = HandFrameObservation(
        **{
            **first.__dict__,
            "hand_signature": np.zeros((48, 160, 2), dtype=np.float32),
            "nameplate_candidates": (
                NameplateColorCandidate("green", (1, 1, 20, 10), 10, 0.8),
            ),
        }
    )
    second = HandFrameObservation(
        **{
            **second.__dict__,
            "hand_signature": np.ones((48, 160, 2), dtype=np.float32),
            "nameplate_candidates": (
                NameplateColorCandidate("green", (1, 1, 20, 10), 10, 0.8),
            ),
        }
    )

    assert hand_visual_distance(first.hand_signature, second.hand_signature) == 1.0
    assert len(segment_hand_shots([first, second], hand_change_threshold=0.1)) == 2


def test_segment_hand_shots_keeps_highest_quality_representative() -> None:
    low = _observation(1, 0, 100)
    high = _observation(2, 0, 200)
    shot = segment_hand_shots([low, high])[0]
    assert shot.representative.frame_index == 2
    assert shot.recognition_frames[0].frame_index == 2
    assert shot.to_dict(Path("."))["recognitionFrames"][0]["frameIndex"] == 2
    assert shot.to_dict(Path("."))["verification"]["status"] == "needs_review"


def test_hand_shot_review_item_references_evidence_and_long_shot_check() -> None:
    first = _observation(1, 0)
    last = HandFrameObservation(
        frame_index=25,
        timestamp_seconds=22.5,
        image_path=Path("frame_0025.jpg"),
        hand=first.hand,
        sharpness=first.sharpness,
        visual_signature=first.visual_signature,
    )
    shot = segment_hand_shots([first, last], maximum_frame_gap=30)[0]
    value = shot.to_review_item(Path(".")).to_dict()
    assert value["targetRef"] == shot.shot_id
    assert value["images"][0]["roiPixels"] == [1, 2, 30, 20]
    assert any("複数" in item for item in value["checklist"])


def test_segment_splits_when_reliable_nameplate_color_changes() -> None:
    first = _observation(1, 0)
    green = HandFrameObservation(
        **{**first.__dict__, "nameplate_candidates": (
            NameplateColorCandidate("green", (1, 1, 20, 10), 10, 0.8),
        )}
    )
    second_base = _observation(2, 0)
    blue = HandFrameObservation(
        **{**second_base.__dict__, "nameplate_candidates": (
            NameplateColorCandidate("blue", (1, 1, 20, 10), 10, 0.8),
        )}
    )
    assert len(segment_hand_shots([green, blue])) == 2


def test_nameplate_color_requires_multiple_agreeing_frames_to_confirm() -> None:
    values = []
    for index in (1, 2):
        base = _observation(index, 0)
        values.append(
            HandFrameObservation(
                **{**base.__dict__, "nameplate_candidates": (
                    NameplateColorCandidate("blue", (1, 1, 20, 10), 10, 0.8),
                )}
            )
        )
    shot = segment_hand_shots(values)[0]
    assert shot.nameplate_color == "blue"
    assert shot.nameplate_status == "confirmed"
    assert shot.nameplate_supporting_frames == 2
