from __future__ import annotations

import pytest

from mleague_haihu_creator.reconstruction_pipeline import (
    reconstruct_manifest,
    reconstruct_round,
    round_input_from_dict,
)


HANDS = (
    (11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 24),
    (21, 22, 23, 24, 25, 26, 27, 28, 29, 31, 32, 33, 34),
    (31, 32, 33, 34, 35, 36, 37, 38, 39, 41, 42, 43, 44),
    (11, 12, 13, 21, 22, 23, 31, 32, 33, 45, 46, 47, 19),
)


def _round_dict(*, include_result: bool = True) -> dict:
    value = {
        "roundId": "1z1-0",
        "dealer": 0,
        "scoresBefore": [25000, 25000, 25000, 25000],
        "initialHands": [
            {
                "player": player,
                "candidates": [{"tiles": list(hand), "logScore": 0.0}],
            }
            for player, hand in enumerate(HANDS)
        ],
        "observations": [
            {
                "observationRef": "hand-001",
                "handCandidates": [
                    {
                        "tiles": [11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 25],
                        "logScore": -0.05,
                    }
                ],
                "subjectCandidates": [{"player": 0, "logScore": -0.01}],
                "discardCandidates": [{"tile": 24, "logScore": 0.0}],
            }
        ],
    }
    if include_result:
        value["resultObservation"] = {
            "observationRef": "result-001",
            "resultTypes": [{"value": "agari", "score": 0.98}],
            "winners": [{"value": 1, "score": 0.95}],
            "discarders": [{"value": 0, "score": 0.94}],
            "isTsumo": [{"value": False, "score": 0.96}],
            "scoreDeltas": [
                {"value": [-8000, 8000, 0, 0], "score": 0.95}
            ],
            "scoresAfter": [
                {"value": [17000, 33000, 25000, 25000], "score": 0.95}
            ],
            "detailTexts": [{"value": "ロン", "score": 0.90}],
            "evidenceRefs": ["result-frame"],
        }
    return value


def test_round_pipeline_selects_legal_events_and_result() -> None:
    result = reconstruct_round(round_input_from_dict(_round_dict()))

    assert result.status == "inferred"
    assert result.review_items == ()
    assert result.final_hypotheses == 1
    output = result.to_dict()
    assert [event["type"] for event in output["events"]] == ["draw", "discard"]
    assert [event["tile"] for event in output["events"]] == [25, 24]
    assert output["result"]["winner"] == 1
    assert output["result"]["target"] == 0


def test_round_input_parses_river_discard_candidates() -> None:
    value = round_input_from_dict(_round_dict())

    assert value.observations[0].discard_log_scores == ((24, 0.0),)


def test_missing_result_is_a_normal_review_outcome() -> None:
    result = reconstruct_round(round_input_from_dict(_round_dict(include_result=False)))

    assert result.status == "needs_review"
    assert result.review_items[0].reason_code == "missing_round_result_observation"


def test_equal_final_hypotheses_require_review() -> None:
    value = _round_dict()
    value["observations"][0]["handCandidates"].append(
        {
            "tiles": [11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 26],
            "logScore": -0.05,
        }
    )

    result = reconstruct_round(round_input_from_dict(value))

    assert result.status == "needs_review"
    assert any(
        item.reason_code == "ambiguous_final_hypothesis"
        for item in result.review_items
    )


def test_manifest_produces_reconstructed_and_review_artifacts() -> None:
    second = _round_dict(include_result=False) | {"roundId": "1z2-0", "dealer": 1}
    second["observations"] = []
    manifest = {
        "schemaVersion": 1,
        "gameId": "ML_S022_20250925_07_01",
        "rounds": [_round_dict(), second],
    }

    reconstructed, reviews = reconstruct_manifest(manifest)

    assert reconstructed["artifactType"] == "reconstructed_game"
    assert reconstructed["summary"]["roundCount"] == 2
    assert reconstructed["summary"]["reviewRoundCount"] == 1
    assert reconstructed["summary"]["status"] == "needs_review"
    assert reviews["artifactType"] == "review_queue"
    assert len(reviews["items"]) == 1


def test_initial_hands_must_be_in_player_order() -> None:
    value = _round_dict()
    value["initialHands"][0]["player"] = 1
    with pytest.raises(ValueError, match="ordered by player slot"):
        round_input_from_dict(value)


def test_opening_candidates_must_have_thirteen_tiles() -> None:
    value = _round_dict()
    value["initialHands"][0]["candidates"][0]["tiles"].pop()
    with pytest.raises(ValueError, match="13 tiles"):
        round_input_from_dict(value)


def test_pending_manifest_rounds_keep_reconstruction_in_review() -> None:
    reconstructed, reviews = reconstruct_manifest(
        {
            "schemaVersion": 1,
            "gameId": "g",
            "rounds": [],
            "pendingRounds": [
                {"roundId": "1z1-0", "reason": "missing_round_recognition"}
            ],
        }
    )

    assert reconstructed["summary"]["requestedRoundCount"] == 1
    assert reconstructed["summary"]["status"] == "needs_review"
    assert reviews["items"][0]["reasonCode"] == "missing_round_recognition"


def test_failed_physical_timeline_gate_skips_beam_reconstruction() -> None:
    value = _round_dict()
    value["physicalTimeline"] = {
        "events": [
            {
                "eventRef": "draw-1",
                "kind": "draw",
                "drawSource": "normal",
                "timestampSeconds": 1.0,
                "actorCandidates": [0],
                "evidence": [
                    {"role": role, "image": f"{role}.jpg"}
                    for role in ("before", "action", "after")
                ],
            }
        ],
        "terminal": {"kind": "exhaustive_draw"},
    }
    reconstructed, reviews = reconstruct_manifest(
        {
            "schemaVersion": 1,
            "gameId": "g",
            "rounds": [value],
        }
    )

    assert reconstructed["summary"]["roundCount"] == 0
    assert reconstructed["summary"]["requestedRoundCount"] == 1
    assert reconstructed["summary"]["reviewRoundCount"] == 1
    assert reviews["items"][0]["reasonCode"] == "physical_timeline_gate_failed"


def test_river_count_gate_skips_beam_reconstruction() -> None:
    value = _round_dict()
    events = []
    for index in range(71):
        for kind, offset in (("draw", 0.0), ("discard", 0.5)):
            event = {
                "eventRef": f"{kind}-{index:02d}",
                "kind": kind,
                "timestampSeconds": float(index) + offset,
                "actorCandidates": [index % 4],
                "evidence": [
                    {"role": role, "image": f"{kind}-{index:02d}-{role}.jpg"}
                    for role in ("before", "action", "after")
                ],
            }
            if kind == "draw":
                event["drawSource"] = "normal"
            events.append(event)
    value["physicalTimeline"] = {
        "events": events,
        "terminal": {"kind": "ron"},
    }

    reconstructed, reviews = reconstruct_manifest(
        {"schemaVersion": 1, "gameId": "g", "rounds": [value]}
    )

    assert reconstructed["summary"]["roundCount"] == 0
    assert reconstructed["summary"]["requestedRoundCount"] == 1
    assert reconstructed["summary"]["reviewRoundCount"] == 1
    assert reviews["items"][0]["reasonCode"] == "physical_timeline_gate_failed"
    assert any(
        issue["code"] == "river_remaining_tile_count_exceeds_limit"
        for issue in reviews["items"][0]["candidates"]
    )


def test_opening_hypotheses_reject_five_physical_copies_across_players() -> None:
    value = _round_dict()
    value["initialHands"][0]["candidates"] = [
        {"tiles": [11, 11, 11, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21], "logScore": 0.0}
    ]
    value["initialHands"][1]["candidates"] = [
        {"tiles": [11, 22, 23, 24, 25, 26, 27, 28, 29, 31, 32, 33, 34], "logScore": 0.0}
    ]

    result = reconstruct_round(round_input_from_dict(value))

    assert result.status == "needs_review"
    assert result.initial_hypotheses == 0
    assert result.review_items[0].reason_code == "no_physical_opening_hypothesis"
