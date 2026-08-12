from __future__ import annotations

import pytest

from mleague_haihu_creator.discard_tile_classifier_experiment import (
    _ProbabilityAsDistanceClassifier,
)
from mleague_haihu_creator.tile_classifier import TilePrediction


class _ProbabilityClassifier:
    def predict(self, _rgb, *, limit: int = 3):
        return [
            TilePrediction(code=11, score=0.8),
            TilePrediction(code=12, score=0.2),
        ][:limit]


def test_probability_adapter_converts_high_is_good_to_low_is_good() -> None:
    classifier = _ProbabilityAsDistanceClassifier(_ProbabilityClassifier())

    predictions = classifier.predict(None, limit=2)

    assert [value.code for value in predictions] == [11, 12]
    assert [value.score for value in predictions] == pytest.approx([0.2, 0.8])
