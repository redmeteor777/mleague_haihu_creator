from __future__ import annotations

from mleague_haihu_creator.confidence_evaluation import build_confidence_evaluation


def test_stratifies_failure_symptoms_without_assigning_review_status() -> None:
    shots = {
        "shots": [
            {
                "shotId": "clear",
                "recognitionFrames": [{}, {}, {}, {}],
                "representative": {"image": "clear.jpg", "handBox": [1, 2, 30, 40]},
            },
            {
                "shotId": "false-positive",
                "recognitionFrames": [{}],
                "representative": {"image": "wide.jpg", "handBox": [0, 0, 80, 60]},
            },
        ]
    }
    recognition = {
        "roundId": "1z1-0",
        "observations": [
            {
                "observationRef": "clear",
                "handCandidates": [
                    {"tiles": [11] * 13, "visibleTileCount": 13, "logScore": -1.0},
                    {"tiles": [12] * 13, "visibleTileCount": 13, "logScore": -1.002},
                    {"tiles": [11] * 14, "visibleTileCount": 14, "logScore": -1.01},
                ],
                "subjectCandidates": [
                    {"player": 0, "logScore": -0.1},
                    {"player": 2, "logScore": -0.1},
                ],
                "tilePositionCandidates": {
                    "13": [
                        [{"tile": 11, "score": 0.1}, {"tile": 12, "score": 0.101}]
                    ]
                },
                "verification": {"countSupportingFrames": {"13": 1, "14": 1}},
            },
            {
                "observationRef": "false-positive",
                "handCandidates": [],
                "subjectCandidates": [],
                "verification": {"countSupportingFrames": {}},
            },
        ],
    }

    result = build_confidence_evaluation(recognition, shots)

    assert result["sampleCount"] == 2
    assert "reviewStatus" not in result["observations"][0]
    assert set(result["observations"][0]["diagnosticTags"]) == {
        "low_temporal_alignment_support",
        "flat_hand_candidate_scores",
        "competing_visible_tile_counts",
        "ambiguous_subject",
        "one_or_more_close_tile_positions",
    }
    assert set(result["observations"][1]["diagnosticTags"]) == {
        "no_hand_hypothesis",
        "single_source_frame",
    }
