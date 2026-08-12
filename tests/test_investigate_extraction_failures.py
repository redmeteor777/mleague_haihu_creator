import tools.investigate_extraction_failures as module


def test_no_available_count_is_complete_detection_failure() -> None:
    assert (
        module.classify_available_counts(
            possible_visible_tile_counts=[13, 14],
            available_visible_tile_counts=[],
        )
        == "complete_detection_failure"
    )


def test_only_out_of_band_count_is_wrong_count_selected() -> None:
    assert (
        module.classify_available_counts(
            possible_visible_tile_counts=[4, 5],
            available_visible_tile_counts=[7, 8, 10],
        )
        == "wrong_count_selected"
    )


def test_in_band_count_after_previous_failure_is_contradiction_and_aggregates() -> None:
    classification = module.classify_available_counts(
        possible_visible_tile_counts=[7, 8],
        available_visible_tile_counts=[8, 10],
    )
    result = module._aggregate(
        [
            {
                "band": "count_7_8",
                "classification": classification,
            }
        ]
    )

    assert classification == "contradiction"
    assert result["totalInvestigated"] == 1
    assert result["classificationCounts"] == {
        "complete_detection_failure": 0,
        "wrong_count_selected": 0,
        "contradiction": 1,
    }
    assert result["classificationCountsByBand"]["count_1_2"] == {
        "complete_detection_failure": 0,
        "wrong_count_selected": 0,
        "contradiction": 0,
    }
