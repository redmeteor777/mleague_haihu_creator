from mleague_haihu_creator.automatic_discard_tile_evaluation import (
    compare_discard_tile_predictions_with_raw,
)


def test_comparison_rejects_generation_that_used_raw() -> None:
    predictions = {
        "generationPolicy": {
            "rawUsedForGeneration": True,
            "labelledExemplarsUsedForGeneration": False,
            "manualLabelsUsed": False,
            "classifierSelectedUsingRaw": False,
        }
    }
    try:
        compare_discard_tile_predictions_with_raw(predictions, {})
    except ValueError as exc:
        assert "not eligible" in str(exc)
    else:
        raise AssertionError("raw-assisted predictions must be rejected")
