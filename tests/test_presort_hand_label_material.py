import math

import pytest

from mleague_haihu_creator.tile_classifier import TilePrediction
from tools.presort_hand_label_material import (
    choose_count_band,
    normalized_count_log_confidence,
)


def _positions(count: int, probability: float):
    return tuple(
        (
            TilePrediction(code=11 + index % 9, score=probability),
            TilePrediction(code=21 + index % 9, score=probability / 2),
        )
        for index in range(count)
    )


def test_known_thirteen_tile_hypothesis_selects_thirteen_fourteen_band() -> None:
    candidates = {
        2: _positions(2, 0.35),
        5: _positions(5, 0.45),
        8: _positions(8, 0.55),
        11: _positions(11, 0.65),
        13: _positions(13, 0.92),
        14: _positions(14, 0.70),
    }

    destination, predicted_count, score = choose_count_band(candidates)

    assert destination == "count_13_14"
    assert predicted_count == 13
    assert score == pytest.approx(math.log(0.92))


def test_equal_position_confidence_has_no_count_only_advantage() -> None:
    short_score = normalized_count_log_confidence(_positions(2, 0.8))
    long_score = normalized_count_log_confidence(_positions(13, 0.8))

    assert short_score == pytest.approx(math.log(0.8))
    assert long_score == pytest.approx(math.log(0.8))
    assert short_score == pytest.approx(long_score)
