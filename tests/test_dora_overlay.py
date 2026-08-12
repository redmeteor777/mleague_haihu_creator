from __future__ import annotations

import numpy as np

from mleague_haihu_creator.dora_overlay import (
    DoraOverlayProfile,
    detect_dora_indicator_increases,
    dora_slot_occupancy_score,
)


def _frame(*, second_slot: bool) -> np.ndarray:
    image = np.zeros((540, 960, 3), dtype=np.uint8)
    # The first slot is always present.  The second appears after a kan.
    image[22:58, 218:242] = 240
    if second_slot:
        image[22:58, 248:272] = 240
    return image


def test_dora_slot_score_uses_normalized_2025_26_geometry() -> None:
    frame = _frame(second_slot=True)

    assert dora_slot_occupancy_score(frame, 1) > 0.9
    assert dora_slot_occupancy_score(frame, 2) > 0.9
    assert dora_slot_occupancy_score(frame, 3) == 0.0


def test_dora_increase_requires_low_baseline_and_persistent_run() -> None:
    profile = DoraOverlayProfile(
        minimum_run_frames=3,
        baseline_window_frames=4,
    )
    frames = [_frame(second_slot=False) for _ in range(6)]
    # A single camera-cut false positive must not create an event.
    frames.append(_frame(second_slot=True))
    frames.extend(_frame(second_slot=False) for _ in range(3))
    frames.extend(_frame(second_slot=True) for _ in range(5))

    values = detect_dora_indicator_increases(
        frames,
        start_seconds=40.0,
        fps=2.0,
        initial_count=1,
        maximum_count=2,
        profile=profile,
    )

    assert len(values) == 1
    assert values[0].from_count == 1
    assert values[0].to_count == 2
    assert values[0].frame_index == 10
    assert values[0].timestamp_seconds == 45.0


def test_dora_detector_rejects_invalid_sampling_rate() -> None:
    try:
        detect_dora_indicator_increases([], start_seconds=0.0, fps=0.0)
    except ValueError as error:
        assert "fps" in str(error)
    else:
        raise AssertionError("ValueError was not raised")
