from __future__ import annotations

import numpy as np

from mleague_haihu_creator.action_tracking import (
    predict_oriented_tile,
    rank_removed_slots,
)
from mleague_haihu_creator.tile_classifier import TilePrediction


def test_rank_removed_slots_finds_felt_revealed_by_removed_tile() -> None:
    before = np.full((30, 130, 3), 230, dtype=np.uint8)
    after = before.copy()
    # OpenCV sees this RGB value as saturated green felt.
    after[:, 30:40] = (20, 120, 85)

    ranked = rank_removed_slots(before, after, count=13)

    assert ranked[0].position == 4
    assert ranked[0].exposed_table_fraction > 0.9
    assert ranked[1].exposed_table_fraction == 0.0


def test_rank_removed_slots_rejects_different_shapes() -> None:
    before = np.zeros((10, 20, 3), dtype=np.uint8)
    after = np.zeros((10, 21, 3), dtype=np.uint8)

    try:
        rank_removed_slots(before, after, count=2)
    except ValueError as error:
        assert "same shape" in str(error)
    else:
        raise AssertionError("ValueError was not raised")


class _OrientationClassifier:
    def predict(self, rgb: np.ndarray, *, limit: int = 3) -> list[TilePrediction]:
        # np.rot90 moves the sole bright pixel; make code 43 best only at the
        # orientation where it reaches the lower-left corner.
        lower_left = bool(rgb[-1, 0, 0])
        values = [
            TilePrediction(43, 0.1 if lower_left else 0.8),
            TilePrediction(46, 0.3),
        ]
        return values[:limit]


def test_predict_oriented_tile_keeps_best_orientation_per_code() -> None:
    image = np.zeros((3, 3, 3), dtype=np.uint8)
    image[0, 0] = 255

    predictions = predict_oriented_tile(image, _OrientationClassifier(), limit=2)

    assert predictions[0].code == 43
    assert predictions[0].score == 0.1
    assert predictions[0].quarter_turns == 1
