from mleague_haihu_creator.discard_motion_evaluation import (
    compare_discard_motion_timestamps,
)


def test_reviewed_timestamp_comparison_is_diagnostic_only() -> None:
    automatic = {
        "roundId": "1z1-0",
        "manualLabelsUsed": False,
        "events": [
            {"eventRef": "d1", "timestampSeconds": 10.2},
            {"eventRef": "d2", "timestampSeconds": 20.3},
        ],
    }
    reviewed = {
        "turns": [
            {"end": {"kind": "discard", "observedAt": 10.0}},
            {"end": {"kind": "discard", "observedAt": 20.0}},
            {"end": {"kind": "tsumo", "observedAt": 30.0}},
        ]
    }

    result = compare_discard_motion_timestamps(automatic, reviewed)

    assert result["status"] == "diagnostic_match"
    assert result["comparison"]["countExact"] is True
    assert result["comparison"]["orderedWithinToleranceCount"] == 2
    assert result["evaluationPolicy"]["usableForGoalDecision"] is False


def test_reviewed_timestamp_comparison_reports_missing_event() -> None:
    automatic = {
        "manualLabelsUsed": False,
        "events": [{"eventRef": "d1", "timestampSeconds": 10.2}],
    }
    reviewed = {
        "turns": [
            {"end": {"kind": "discard", "observedAt": 10.0}},
            {"end": {"kind": "discard", "observedAt": 20.0}},
        ]
    }

    result = compare_discard_motion_timestamps(automatic, reviewed)

    assert result["status"] == "diagnostic_mismatch"
    assert result["comparison"]["countExact"] is False
    assert result["comparison"]["rows"][1]["withinTolerance"] is False
