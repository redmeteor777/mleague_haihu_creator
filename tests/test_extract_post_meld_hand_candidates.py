from __future__ import annotations

import sys
from pathlib import Path


TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

from extract_post_meld_hand_candidates import (  # noqa: E402
    build_post_meld_windows,
    cluster_meld_timestamps,
    merge_windows,
)


def test_nearby_timestamps_merge_transitively() -> None:
    assert cluster_meld_timestamps([28.0, 18.0, 0.0, 9.0]) == [
        [0.0, 9.0, 18.0],
        [28.0],
    ]


def test_overlapping_post_meld_windows_are_merged() -> None:
    assert merge_windows([(100.0, 220.0), (200.0, 320.0), (400.0, 500.0)]) == [
        (100.0, 320.0),
        (400.0, 500.0),
    ]


def test_post_meld_window_is_clipped_at_video_end() -> None:
    assert build_post_meld_windows(
        [950.0], duration_seconds=1000.0, window_seconds=120.0
    ) == [(950.0, 1000.0)]
