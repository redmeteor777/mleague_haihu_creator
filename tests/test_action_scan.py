from __future__ import annotations

from pathlib import Path

import numpy as np

from mleague_haihu_creator.action_scan import (
    ActionScanFrame,
    assign_camera_shots_and_classes,
    camera_visual_distance,
)


def _frame(index: int, value: float, scene: str = "table") -> ActionScanFrame:
    signature = np.zeros((18, 32, 3), dtype=np.float32)
    signature[:, :, 2] = value
    return ActionScanFrame(
        index=index,
        timestamp_seconds=index / 4,
        image_path=Path(f"frame_{index:06d}.jpg"),
        scene_class=scene,
        visual_signature=signature,
    )


def test_visual_distance_is_zero_for_same_signature() -> None:
    value = _frame(1, 50).visual_signature
    assert camera_visual_distance(value, value) == 0.0


def test_recurring_camera_preset_reuses_class_after_cutaway() -> None:
    frames = [
        _frame(1, 40),
        _frame(2, 42),
        _frame(3, 230, "cutaway"),
        _frame(4, 41),
        _frame(5, 43),
    ]

    assign_camera_shots_and_classes(
        frames,
        cut_threshold=0.20,
        camera_class_threshold=0.05,
    )

    assert [value.shot_id for value in frames] == [1, 1, 2, 3, 3]
    assert [value.camera_class for value in frames] == [1, 1, None, 1, 1]


def test_distinct_table_views_get_distinct_camera_classes() -> None:
    frames = [
        _frame(1, 20),
        _frame(2, 20),
        _frame(3, 220),
        _frame(4, 220),
    ]

    assign_camera_shots_and_classes(
        frames,
        cut_threshold=0.20,
        camera_class_threshold=0.05,
    )

    assert [value.camera_class for value in frames] == [1, 1, 2, 2]


def test_identity_signature_splits_aligned_player_camera_without_global_cut() -> None:
    global_signature = np.zeros((18, 32, 3), dtype=np.float32)
    first_identity = np.zeros((18, 32, 3), dtype=np.float32)
    second_identity = first_identity.copy()
    second_identity[:, :, 2] = 255
    frames = [
        ActionScanFrame(
            index=0,
            timestamp_seconds=0.0,
            image_path=Path("0.jpg"),
            scene_class="table",
            visual_signature=global_signature.copy(),
            identity_signature=first_identity,
        ),
        ActionScanFrame(
            index=1,
            timestamp_seconds=0.125,
            image_path=Path("1.jpg"),
            scene_class="table",
            visual_signature=global_signature.copy(),
            identity_signature=second_identity,
        ),
    ]

    assign_camera_shots_and_classes(
        frames,
        cut_threshold=0.20,
        identity_cut_threshold=0.08,
    )

    assert [value.shot_id for value in frames] == [1, 2]


def test_camera_class_signature_ignores_overlay_change_after_a_cut() -> None:
    first = _frame(0, 20)
    cutaway = _frame(1, 230, "cutaway")
    second = _frame(2, 220)
    stable_camera = np.zeros((18, 32, 3), dtype=np.float32)
    stable_camera[:, :, 2] = 60
    first.camera_signature = stable_camera.copy()
    second.camera_signature = stable_camera.copy()

    assign_camera_shots_and_classes(
        [first, cutaway, second],
        cut_threshold=0.20,
        camera_class_threshold=0.05,
    )

    assert first.camera_class == second.camera_class == 1


def test_camera_class_signature_keeps_player_identity_classes_separate() -> None:
    first = _frame(0, 20)
    cutaway = _frame(1, 230, "cutaway")
    second = _frame(2, 20)
    first_camera = np.zeros((36, 32, 3), dtype=np.float32)
    second_camera = first_camera.copy()
    second_camera[18:, :, 2] = 255
    first.camera_signature = first_camera
    second.camera_signature = second_camera

    assign_camera_shots_and_classes(
        [first, cutaway, second],
        cut_threshold=0.20,
        camera_class_threshold=0.05,
    )

    assert first.camera_class == 1
    assert second.camera_class == 2
