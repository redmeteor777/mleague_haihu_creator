import pytest

from mleague_haihu_creator.call_bracketing import (
    annotate_discard_outcomes_with_calls,
    bracket_calls_with_discard_motions,
)


def test_brackets_meld_exposure_between_target_and_caller_discards() -> None:
    discards = {
        "roundId": "1z1-0",
        "manualLabelsUsed": False,
        "events": [
            {"eventRef": "d1", "timestampSeconds": 10.0},
            {"eventRef": "d2", "timestampSeconds": 12.0},
            {"eventRef": "d3", "timestampSeconds": 15.0},
        ],
    }
    melds = {
        "manualLabelsUsed": False,
        "contentStates": [
            {"contentStateRef": "m1", "firstSeenAt": 11.0},
        ],
    }

    result = bracket_calls_with_discard_motions(discards, melds)

    event = result["events"][0]
    assert event["targetDiscardEventRef"] == "d1"
    assert event["callerDiscardEventRef"] == "d2"
    assert event["callKind"] == "unknown"
    assert result["summary"]["bracketedCount"] == 1


def test_rejects_meld_artifact_without_automatic_provenance() -> None:
    with pytest.raises(ValueError, match="meld inset artifact"):
        bracket_calls_with_discard_motions(
            {"manualLabelsUsed": False, "events": []},
            {"contentStates": []},
        )


def test_call_exposure_resolves_nonpersistent_target_discard() -> None:
    discards = {
        "manualLabelsUsed": False,
        "events": [
            {"eventRef": "d1", "evidenceComplete": False},
            {"eventRef": "d2", "evidenceComplete": True},
            {"eventRef": "d3", "evidenceComplete": False},
        ],
    }
    brackets = {
        "manualLabelsUsed": False,
        "events": [
            {
                "eventRef": "c1",
                "targetDiscardEventRef": "d1",
                "status": "bracketed",
            }
        ],
    }

    result = annotate_discard_outcomes_with_calls(discards, brackets)

    assert result["events"][0]["postDiscardOutcome"]["kind"] == "removed_by_call"
    assert result["events"][1]["postDiscardOutcome"]["kind"] == "river_persisted"
    assert result["events"][2]["postDiscardOutcome"]["kind"] == "unresolved_after_context"
    assert result["callOutcomeSummary"] == {
        "eventCount": 3,
        "resolvedOutcomeCount": 2,
        "callExplainedCount": 1,
        "persistentOnlyCount": 1,
        "unresolvedOutcomeCount": 1,
    }
