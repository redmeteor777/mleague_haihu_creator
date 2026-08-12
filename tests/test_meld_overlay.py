from __future__ import annotations

import numpy as np

from mleague_haihu_creator.meld_overlay import (
    MeldInsetObservation,
    cluster_meld_inset_observations,
    cluster_meld_inset_content_states,
    detect_meld_inset,
    meld_inset_content_descriptor,
    meld_inset_border_score,
    nearest_preceding_meld_inset,
)


def _frame(*, inset: bool) -> np.ndarray:
    image = np.zeros((540, 960, 3), dtype=np.uint8)
    if inset:
        # Match the season profile's expected red frame.
        image[306:310, 788:952] = (180, 20, 20)
        image[420:424, 788:952] = (180, 20, 20)
        image[306:424, 788:792] = (180, 20, 20)
        image[306:424, 948:952] = (180, 20, 20)
    return image


def test_detects_2025_26_red_bordered_meld_inset() -> None:
    detected = detect_meld_inset(_frame(inset=True))

    assert detected is not None
    score, inset_box, content_box = detected
    assert score > 0.45
    assert inset_box[0] < content_box[0] < content_box[2] < inset_box[2]


def test_rejects_frame_without_inset_border() -> None:
    frame = _frame(inset=False)

    assert meld_inset_border_score(frame) == 0.0
    assert detect_meld_inset(frame) is None


def test_content_descriptor_changes_when_white_meld_area_is_added() -> None:
    empty = np.zeros((40, 60, 3), dtype=np.uint8)
    occupied = empty.copy()
    occupied[10:30, 20:40] = 220

    empty_fraction, empty_hash = meld_inset_content_descriptor(empty, (0, 0, 60, 40))
    occupied_fraction, occupied_hash = meld_inset_content_descriptor(
        occupied, (0, 0, 60, 40)
    )

    assert occupied_fraction > empty_fraction
    assert occupied_hash != empty_hash


def test_selects_latest_inset_before_dora_trigger() -> None:
    artifact = {
        "observations": [
            {"timestampSeconds": 40.0, "borderScore": 0.9, "image": "old.jpg"},
            {"timestampSeconds": 44.0, "borderScore": 0.7, "image": "kan.jpg"},
            {"timestampSeconds": 59.0, "borderScore": 0.8, "image": "after.jpg"},
            {"timestampSeconds": 61.0, "borderScore": 1.0, "image": "future.jpg"},
        ]
    }

    value = nearest_preceding_meld_inset(
        artifact, trigger_seconds=60.0, maximum_lookback_seconds=20.0
    )

    assert value is not None
    assert value["image"] == "after.jpg"


def test_clusters_repeated_inset_frames_without_calling_them_events() -> None:
    def observation(index: int, score: float = 0.8) -> MeldInsetObservation:
        return MeldInsetObservation(
            frame_index=index,
            timestamp_seconds=index / 2,
            image_path=f"frame-{index}.jpg",
            border_score=score,
            inset_box=(1, 2, 30, 40),
            content_box=(2, 3, 29, 39),
        )

    episodes = cluster_meld_inset_observations(
        [
            observation(1),
            observation(2, 0.9),
            observation(3),
            observation(10),
            observation(11),
        ]
    )

    assert len(episodes) == 2
    assert episodes[0]["observationCount"] == 3
    assert episodes[0]["representative"]["image"] == "frame-2.jpg"
    assert episodes[0]["status"] == "inventory_snapshot_candidate"


def test_clusters_repeated_camera_episodes_into_inventory_content_states() -> None:
    episodes = [
        {
            "episodeRef": "e1",
            "startSeconds": 10.0,
            "endSeconds": 11.0,
            "contentWhiteFractionMedian": 0.52,
            "representative": {"contentFingerprint": "0000", "image": "a.jpg"},
        },
        {
            "episodeRef": "e2",
            "startSeconds": 20.0,
            "endSeconds": 21.0,
            "contentWhiteFractionMedian": 0.521,
            "representative": {"contentFingerprint": "0001", "image": "a2.jpg"},
        },
        {
            "episodeRef": "e3",
            "startSeconds": 30.0,
            "endSeconds": 31.0,
            "contentWhiteFractionMedian": 0.58,
            "representative": {"contentFingerprint": "ffff", "image": "b.jpg"},
        },
    ]

    states = cluster_meld_inset_content_states(
        episodes, maximum_hamming_distance=2
    )

    assert len(states) == 2
    assert states[0]["episodeRefs"] == ["e1", "e2"]
    assert states[1]["representativeImage"] == "b.jpg"
