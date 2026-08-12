from mleague_haihu_creator.pipeline_stage_evaluation import (
    build_pipeline_stage_evaluation,
)


def _recognition() -> dict:
    return {
        "artifactType": "normalized_hand_observations",
        "roundId": "1z1-0",
        "observations": [
            {
                "observationRef": "shot-1",
                "startSeconds": 10.0,
                "endSeconds": 11.0,
                "sourceFrames": ["frame-1.jpg", "frame-2.jpg"],
                "tilePositionCandidates": {
                    "2": [
                        [
                            {"tile": 11, "score": 0.9},
                            {"tile": 12, "score": 0.1},
                        ],
                        [
                            {"tile": 22, "score": 0.8},
                            {"tile": 23, "score": 0.2},
                        ],
                    ]
                },
                "handCandidates": [
                    {"tiles": [22, 11], "logScore": -0.1, "visibleTileCount": 2}
                ],
                "verification": {"status": "inferred", "reasons": []},
            }
        ],
    }


def test_stage_report_separates_missing_split_from_tile_accuracy() -> None:
    ground_truth = {
        "artifactType": "pipeline_diagnostic_ground_truth",
        "handObservations": [
            {
                "observationRef": "shot-1",
                "visibleTileCount": 2,
                "visibleTiles": [11, 22],
                "positionTiles": [11, 22],
            },
            {
                "observationRef": "shot-missing",
                "visibleTileCount": 1,
                "visibleTiles": [47],
                "positionTiles": [47],
            },
        ],
    }
    report = build_pipeline_stage_evaluation(
        recognition=_recognition(),
        ground_truth=ground_truth,
    )

    extraction = report["stages"]["tileExtraction"]
    assert extraction["status"] == "evaluated"
    assert extraction["outcome"] == "fail"
    assert extraction["expectedCountSplitAvailableCount"] == 1
    assert extraction["expectedCountSplitCoverage"] == 0.5

    classification = report["stages"]["tileClassification"]
    assert classification["status"] == "partially_evaluated"
    assert classification["top1Accuracy"] == 1.0
    assert classification["evaluatedPositionCount"] == 2

    hand = report["stages"]["handConstruction"]
    assert hand["status"] == "partially_evaluated"
    assert hand["top1MultisetExactRate"] == 1.0
    assert hand["comparisonIgnoresTileOrder"] is True
    assert report["firstUnresolvedOrFailedStage"] == "tileExtraction"


def test_missing_ground_truth_is_unknown_not_zero_percent_failure() -> None:
    report = build_pipeline_stage_evaluation(recognition=_recognition())

    for name in ("tileExtraction", "tileClassification", "handConstruction"):
        assert report["stages"][name]["status"] == "not_evaluable"
        assert report["stages"][name]["outcome"] == "unknown"


def test_visual_split_annotation_can_reject_structurally_available_split() -> None:
    report = build_pipeline_stage_evaluation(
        recognition=_recognition(),
        ground_truth={
            "handObservations": [
                {
                    "observationRef": "shot-1",
                    "visibleTileCount": 2,
                    "splitValid": False,
                }
            ]
        },
    )

    extraction = report["stages"]["tileExtraction"]
    assert extraction["expectedCountSplitAvailableCount"] == 0
    assert extraction["rows"][0]["expectedCountSplitAvailable"] is True
    assert extraction["rows"][0]["annotatedSplitValid"] is False
    assert extraction["rows"][0]["splitEvaluationPass"] is False


def test_expected_count_split_coverage_is_reported_by_count_band() -> None:
    recognition = {
        "observations": [
            {
                "observationRef": "shot-13-hit",
                "tilePositionCandidates": {
                    "13": [[{"tile": 11, "score": 0.1}]] * 13
                },
            },
            {
                "observationRef": "shot-10-hit",
                "tilePositionCandidates": {
                    "10": [[{"tile": 21, "score": 0.1}]] * 10
                },
            },
        ]
    }
    ground_truth = {
        "handObservations": [
            {"observationRef": "shot-13-hit", "visibleTileCount": 13},
            {"observationRef": "shot-14-miss", "visibleTileCount": 14},
            {"observationRef": "shot-10-hit", "visibleTileCount": 10},
        ]
    }

    report = build_pipeline_stage_evaluation(
        recognition=recognition,
        ground_truth=ground_truth,
    )

    extraction = report["stages"]["tileExtraction"]
    assert extraction["expectedCountSplitCoverageByBand"] == {
        "13_14": 0.5,
        "10_11": 1.0,
        "7_8": None,
        "4_5": None,
        "1_2": None,
    }
    assert extraction["expectedCountSplitAvailableCount"] == 2
    assert extraction["evaluatedObservationCount"] == 3
    assert extraction["expectedCountSplitCoverage"] == 0.666667


def test_discard_and_turn_metrics_are_kept_as_separate_stages() -> None:
    report = build_pipeline_stage_evaluation(
        automatic_discards={
            "roundId": "1z1-0",
            "events": [{"actor": 0}, {"actor": 1}],
        },
        discard_actor_evaluation={
            "comparison": {
                "discardCountExact": True,
                "perSeatDiscardCountExact": True,
                "actorSequenceExactCount": 2,
                "actorSequenceTotal": 2,
                "actorSequenceExact": True,
                "startKindCompared": True,
                "startKindExact": False,
            }
        },
        discard_tile_evaluation={
            "metrics": {
                "hog": {
                    "totalDiscardCount": 2,
                    "classifiedCount": 2,
                    "top1EndToEndRate": 0.5,
                }
            }
        },
    )

    assert report["stages"]["turnIdentification"]["outcome"] == "pass"
    assert report["stages"]["discardConstruction"]["outcome"] == "fail"
    assert (
        report["stages"]["discardConstruction"]["tileClassifiers"]["hog"][
            "top1EndToEndRate"
        ]
        == 0.5
    )
