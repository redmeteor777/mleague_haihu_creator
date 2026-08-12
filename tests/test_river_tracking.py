from __future__ import annotations

import numpy as np
import pytest

from mleague_haihu_creator.river_tracking import (
    ClassifiedRiverTile,
    NewRiverTileCandidate,
    RiverFrame,
    RiverLayout,
    TimedRiverChange,
    classify_river_tile_candidate,
    consensus_river_candidate,
    deduplicate_river_changes,
    detect_new_river_tile_candidates,
    detect_river_changes_for_layout,
    normalized_box_to_pixels,
    river_tile_patch_box,
    scan_river_change_sequence,
    scan_river_action_sequence,
    scan_river_placement_sequence,
)
from mleague_haihu_creator.tile_classifier import TilePrediction


def test_detects_region_that_changes_from_felt_to_tile_face() -> None:
    before = np.zeros((100, 160, 3), dtype=np.uint8)
    before[:] = (20, 115, 80)
    after = before.copy()
    after[35:60, 70:110] = (225, 220, 205)
    candidates = detect_new_river_tile_candidates(before, after)
    assert candidates[0].box == (70, 35, 110, 60)
    assert candidates[0].changed_pixels == 1000


def test_high_fps_placement_collapses_hand_motion_to_one_candidate() -> None:
    before = np.zeros((100, 160, 3), dtype=np.uint8)
    before[:] = (20, 115, 80)
    hand = before.copy()
    hand[20:80, 30:140] = (190, 145, 115)
    placed = before.copy()
    placed[35:60, 70:110] = (225, 220, 205)
    values = (before, hand, placed, placed.copy(), placed.copy())
    frames = [
        RiverFrame(index, index / 8, value)
        for index, value in enumerate(values)
    ]
    layout = RiverLayout(
        change_roi=(0.0, 0.0, 1.0, 1.0),
        patch_padding=(0.0, 0.0, 0.0, 0.0),
    )

    result = scan_river_placement_sequence(
        frames,
        layout,
        motion_threshold=0.01,
        minimum_changed_pixels=50,
    )

    assert len(result) == 1
    assert result[0].candidate.box == (70, 35, 110, 60)
    assert result[0].before.frame_index == 0
    assert result[0].after.frame_index == 3
    assert result[0].confirmation.frame_index == 4


def test_action_sequence_keeps_peak_motion_as_action_evidence() -> None:
    before = np.zeros((100, 160, 3), dtype=np.uint8)
    before[:] = (20, 115, 80)
    hand = before.copy()
    hand[20:80, 30:140] = (190, 145, 115)
    placed = before.copy()
    placed[35:60, 70:110] = (225, 220, 205)
    frames = [
        RiverFrame(index, index / 8, value)
        for index, value in enumerate(
            (before, hand, placed, placed.copy(), placed.copy())
        )
    ]
    layout = RiverLayout(
        change_roi=(0.0, 0.0, 1.0, 1.0),
        patch_padding=(0.0, 0.0, 0.0, 0.0),
    )

    result = scan_river_action_sequence(
        frames,
        layout,
        motion_threshold=0.01,
        minimum_changed_pixels=50,
    )

    assert len(result) == 1
    assert result[0].before.frame_index == 0
    assert result[0].action.frame_index == 1
    assert result[0].after.frame_index == 3
    assert result[0].confirmation.frame_index == 4
    assert result[0].detection_mode == "persistent_tile"


def test_action_sequence_retains_called_discard_motion_without_persistence() -> None:
    before = np.zeros((100, 160, 3), dtype=np.uint8)
    before[:] = (20, 115, 80)
    hand = before.copy()
    hand[20:80, 30:140] = (190, 145, 115)
    frames = [
        RiverFrame(index, index / 8, value)
        for index, value in enumerate(
            (before, hand, before.copy(), before.copy(), before.copy())
        )
    ]
    layout = RiverLayout(
        change_roi=(0.0, 0.0, 1.0, 1.0),
        patch_padding=(0.0, 0.0, 0.0, 0.0),
    )

    result = scan_river_action_sequence(
        frames,
        layout,
        motion_threshold=0.01,
        minimum_changed_pixels=50,
    )

    assert len(result) == 1
    assert result[0].detection_mode == "motion_only"
    assert result[0].change_candidate is None


def test_action_sequence_retains_motion_cut_off_by_shot_boundary() -> None:
    before = np.zeros((100, 160, 3), dtype=np.uint8)
    before[:] = (20, 115, 80)
    hand = before.copy()
    hand[20:80, 30:140] = (190, 145, 115)
    frames = [
        RiverFrame(index, index / 8, value)
        for index, value in enumerate(
            (before, before.copy(), before.copy(), before.copy(), hand)
        )
    ]
    layout = RiverLayout(
        change_roi=(0.0, 0.0, 1.0, 1.0),
        patch_padding=(0.0, 0.0, 0.0, 0.0),
    )

    result = scan_river_action_sequence(
        frames,
        layout,
        motion_threshold=0.01,
        minimum_changed_pixels=50,
    )

    assert len(result) == 1
    assert result[0].detection_mode == "motion_only_boundary"
    assert result[0].after is None
    assert result[0].has_complete_evidence is False


def test_ignores_change_outside_requested_river_roi() -> None:
    before = np.zeros((100, 160, 3), dtype=np.uint8)
    before[:] = (20, 115, 80)
    after = before.copy()
    after[35:60, 70:110] = (225, 220, 205)
    assert detect_new_river_tile_candidates(
        before, after, roi=(0, 0, 60, 100)
    ) == []


def test_rejects_frames_with_different_geometry() -> None:
    with pytest.raises(ValueError, match="same shape"):
        detect_new_river_tile_candidates(
            np.zeros((10, 10, 3), dtype=np.uint8),
            np.zeros((11, 10, 3), dtype=np.uint8),
        )


def test_confirmation_frame_removes_transient_light_object() -> None:
    before = np.zeros((100, 160, 3), dtype=np.uint8)
    before[:] = (20, 115, 80)
    after = before.copy()
    after[35:60, 70:110] = (225, 220, 205)
    confirmation = before.copy()
    assert detect_new_river_tile_candidates(
        before, after, confirmation_rgb=confirmation
    ) == []


def test_rejects_component_clipped_by_roi_border() -> None:
    before = np.zeros((100, 160, 3), dtype=np.uint8)
    before[:] = (20, 115, 80)
    after = before.copy()
    after[35:60, 50:80] = (225, 220, 205)
    assert detect_new_river_tile_candidates(
        before,
        after,
        roi=(50, 20, 140, 90),
    ) == []


def test_deduplicates_overlapping_changes_in_nearby_frames() -> None:
    first = TimedRiverChange(
        10, 5.0, NewRiverTileCandidate((20, 30, 60, 50), 200, 0.8, 160)
    )
    second = TimedRiverChange(
        11, 5.5, NewRiverTileCandidate((21, 30, 61, 50), 210, 0.8, 170)
    )
    clusters = deduplicate_river_changes([first, second])
    assert len(clusters) == 1
    assert clusters[0].observation_count == 2
    assert clusters[0].representative is second


def test_cluster_uses_median_change_geometry_for_patch_anchor() -> None:
    values = [
        TimedRiverChange(
            index,
            float(index),
            NewRiverTileCandidate(box, 50 + index, 0.5, 20.0 + index),
        )
        for index, box in enumerate(
            ((268, 164, 283, 175), (267, 165, 281, 175), (267, 165, 281, 175), (267, 164, 280, 175)),
            start=1,
        )
    ]
    cluster = deduplicate_river_changes(values)[0]

    assert consensus_river_candidate(cluster).box == (267, 165, 281, 175)


def test_keeps_spatially_distinct_changes_separate() -> None:
    first = TimedRiverChange(
        10, 5.0, NewRiverTileCandidate((20, 30, 60, 50), 200, 0.8, 160)
    )
    second = TimedRiverChange(
        11, 5.5, NewRiverTileCandidate((100, 30, 140, 50), 210, 0.8, 170)
    )
    assert len(deduplicate_river_changes([first, second])) == 2


def test_normalized_layout_scales_to_frame_geometry() -> None:
    assert normalized_box_to_pixels((0.25, 0.20, 0.75, 0.80), (100, 200, 3)) == (
        50,
        20,
        150,
        80,
    )


def test_layout_exclusion_removes_change_inside_overlay() -> None:
    before = np.zeros((100, 200, 3), dtype=np.uint8)
    before[:] = (20, 115, 80)
    after = before.copy()
    after[30:50, 40:70] = (225, 220, 205)
    after[30:50, 120:150] = (225, 220, 205)
    layout = RiverLayout(
        change_roi=(0.10, 0.20, 0.90, 0.60),
        patch_padding=(0.01, 0.01, 0.01, 0.01),
        exclusions=((0.55, 0.20, 0.80, 0.60),),
    )
    candidates = detect_river_changes_for_layout(
        before,
        after,
        layout,
        minimum_changed_pixels=20,
    )
    assert [value.box for value in candidates] == [(40, 30, 70, 50)]


def test_patch_expansion_uses_frame_fractions_and_clips_to_frame() -> None:
    candidate = NewRiverTileCandidate((2, 3, 12, 13), 50, 0.5, 25.0)
    layout = RiverLayout(
        change_roi=(0.0, 0.0, 1.0, 1.0),
        patch_padding=(0.10, 0.10, 0.20, 0.20),
    )
    assert river_tile_patch_box(candidate, (100, 200, 3), layout) == (0, 0, 52, 33)


class _RotationSensitiveClassifier:
    def predict(self, rgb: np.ndarray, *, limit: int = 3) -> list[TilePrediction]:
        # The original patch is wider than tall; a quarter turn must win.
        if rgb.shape[0] > rgb.shape[1]:
            return [TilePrediction(47, 0.05), TilePrediction(31, 0.40)][:limit]
        return [TilePrediction(31, 0.20), TilePrediction(47, 0.50)][:limit]


def test_classifies_expanded_patch_across_orientations() -> None:
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    candidate = NewRiverTileCandidate((80, 40, 100, 50), 100, 0.5, 50.0)
    layout = RiverLayout(
        change_roi=(0.25, 0.20, 0.75, 0.80),
        patch_padding=(0.05, 0.05, 0.05, 0.05),
    )
    value = classify_river_tile_candidate(
        frame,
        candidate,
        layout,
        _RotationSensitiveClassifier(),
        limit=2,
    )
    assert value.patch_box == (70, 35, 110, 55)
    assert [(item.code, item.quarter_turns) for item in value.predictions] == [
        (47, 1),
        (31, 0),
    ]
    assert value.discard_candidates(temperature=0.10) == [
        {"tile": 47, "logScore": 0.0},
        {"tile": 31, "logScore": -1.5},
    ]


def test_river_layout_rejects_invalid_fractional_box() -> None:
    with pytest.raises(ValueError, match="normalized box"):
        RiverLayout(
            change_roi=(0.0, 0.0, 1.1, 1.0),
            patch_padding=(0.0, 0.0, 0.0, 0.0),
        )


def test_sequence_scan_selects_pre_change_and_stable_confirmation_frames() -> None:
    images = []
    for _ in range(5):
        image = np.zeros((100, 160, 3), dtype=np.uint8)
        image[:] = (20, 115, 80)
        images.append(image)
    for image in images[2:]:
        image[35:60, 70:110] = (225, 220, 205)
    frames = [RiverFrame(index, index * 0.5, image) for index, image in enumerate(images)]
    layout = RiverLayout(
        change_roi=(0.25, 0.20, 0.75, 0.80),
        patch_padding=(0.01, 0.01, 0.01, 0.01),
    )

    values = scan_river_change_sequence(
        frames,
        layout,
        minimum_changed_pixels=20,
    )

    assert len(values) == 1
    assert values[0].before.frame_index == 1
    assert values[0].after.frame_index == 2
    assert values[0].confirmation.frame_index == 3
    assert values[0].cluster.representative.candidate.box == (70, 35, 110, 60)


def test_sequence_scan_rejects_unsorted_frames() -> None:
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    layout = RiverLayout(
        change_roi=(0.0, 0.0, 1.0, 1.0),
        patch_padding=(0.0, 0.0, 0.0, 0.0),
    )
    with pytest.raises(ValueError, match="increasing"):
        scan_river_change_sequence(
            [
                RiverFrame(1, 0.0, image),
                RiverFrame(1, 0.5, image),
                RiverFrame(2, 1.0, image),
            ],
            layout,
        )
