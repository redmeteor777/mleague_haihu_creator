from types import SimpleNamespace

import tools.score_hand_extraction_against_band_truth as module


def _position_candidates(*counts: int):
    return tuple((count, ((SimpleNamespace(code=11, score=0.9),),)) for count in counts)


def test_band_succeeds_when_either_int_key_count_is_available(tmp_path, monkeypatch) -> None:
    image = tmp_path / "row.jpg"
    image.write_bytes(b"image")
    classifier = object()
    seen = {}

    def fake_recognize(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(position_candidates=_position_candidates(14))

    monkeypatch.setattr(module, "recognize_hand_frames", fake_recognize)
    row = {
        "observationRef": "row",
        "band": "count_13_14",
        "possibleVisibleTileCounts": [13, 14],
    }

    result = module._score_one(row=row, image_path=image, classifier=classifier)

    assert result["splitAvailable"] is True
    assert result["availableVisibleTileCounts"] == [14]
    assert seen["expected_tile_counts"] == [13, 14]
    assert seen["temporal_alignment"] == "independent"


def test_band_fails_when_both_int_key_counts_are_unavailable(tmp_path, monkeypatch) -> None:
    image = tmp_path / "row.jpg"
    image.write_bytes(b"image")
    monkeypatch.setattr(
        module,
        "recognize_hand_frames",
        lambda **kwargs: SimpleNamespace(position_candidates=()),
    )
    row = {
        "observationRef": "row",
        "band": "count_10_11",
        "possibleVisibleTileCounts": [10, 11],
    }

    result = module._score_one(row=row, image_path=image, classifier=object())

    assert result["splitAvailable"] is False
    assert result["availableVisibleTileCounts"] == []


def test_zero_record_band_has_null_rate() -> None:
    result = module._aggregate(
        [
            {"band": "count_13_14", "splitAvailable": True},
            {"band": "count_13_14", "splitAvailable": False},
        ]
    )

    assert result["byBand"]["count_13_14"] == {
        "evaluatedCount": 2,
        "splitAvailableCount": 1,
        "splitAvailableRate": 0.5,
    }
    assert result["byBand"]["count_1_2"] == {
        "evaluatedCount": 0,
        "splitAvailableCount": 0,
        "splitAvailableRate": None,
    }
