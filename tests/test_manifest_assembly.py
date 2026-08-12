from __future__ import annotations

from mleague_haihu_creator.manifest_assembly import (
    attach_river_evidence,
    assemble_game_manifest,
    assemble_round_manifest,
)


def _observation(ref: str, player: int, start: float, *, count: int = 13) -> dict:
    return {
        "observationRef": ref,
        "startSeconds": start,
        "endSeconds": start + 0.5,
        "handCandidates": [
            {
                "tiles": [11 + index % 9 for index in range(count)],
                "logScore": -0.1,
                "visibleTileCount": count,
            }
        ],
        "subjectCandidates": [{"player": player, "logScore": 0.0}],
        "sourceFrames": [f"{ref}.jpg"],
        "tilePositionCandidates": {
            str(count): [[{"tile": 11, "score": 0.1}] for _ in range(count)]
        },
        "verification": {"status": "needs_review", "reasons": ["test"]},
    }


def _spec() -> dict:
    return {
        "roundId": "1z1-0",
        "dealer": 0,
        "scoresBefore": [25000, 25000, 25000, 25000],
        "resultObservation": None,
    }


def test_assigns_four_distinct_opening_shots_and_keeps_later_observations() -> None:
    observations = [_observation(f"open-{player}", player, float(player)) for player in range(4)]
    observations.append(_observation("later", 0, 5.0, count=14))

    manifest, review = assemble_round_manifest(
        _spec(), {"roundId": "1z1-0", "observations": observations}
    )

    assert review is None
    assert manifest is not None
    assert [value["observationRef"] for value in manifest["initialHands"]] == [
        "open-0",
        "open-1",
        "open-2",
        "open-3",
    ]
    assert [value["observationRef"] for value in manifest["observations"]] == ["later"]
    assert manifest["openingAssignment"]["status"] == "inferred"
    assert manifest["initialHands"][0]["recognitionEvidence"]["sourceFrames"] == [
        "open-0.jpg"
    ]
    assert (
        len(
            manifest["observations"][0]["recognitionEvidence"][
                "tilePositionCandidates"
            ]["14"]
        )
        == 14
    )


def test_equal_subject_assignments_require_review() -> None:
    observations = []
    for index in range(4):
        value = _observation(f"open-{index}", index, float(index))
        value["subjectCandidates"] = [
            {"player": player, "logScore": 0.0} for player in range(4)
        ]
        observations.append(value)

    manifest, review = assemble_round_manifest(
        _spec(), {"roundId": "1z1-0", "observations": observations}
    )

    assert manifest is not None
    assert review is not None
    assert review.reason_code == "ambiguous_opening_hand_assignment"
    assert manifest["openingAssignment"]["status"] == "needs_review"


def test_missing_player_opening_hand_keeps_round_pending() -> None:
    observations = [_observation(f"open-{player}", player, float(player)) for player in range(3)]

    manifest, review = assemble_round_manifest(
        _spec(), {"roundId": "1z1-0", "observations": observations}
    )

    assert manifest is None
    assert review is not None
    assert review.reason_code == "missing_opening_hand_assignment"


def test_game_manifest_reports_missing_round_recognition() -> None:
    spec = {
        "gameId": "g",
        "rounds": [_spec(), _spec() | {"roundId": "1z2-0", "dealer": 1}],
    }
    recognition = {
        "roundId": "1z1-0",
        "observations": [
            _observation(f"open-{player}", player, float(player))
            for player in range(4)
        ],
    }

    manifest, reviews = assemble_game_manifest(spec, (recognition,))

    assert manifest["summary"]["assembledRoundCount"] == 1
    assert manifest["summary"]["pendingRoundCount"] == 1
    assert manifest["pendingRounds"][0]["roundId"] == "1z2-0"
    assert reviews["items"][0]["reasonCode"] == "missing_round_recognition"


def test_attaches_river_candidates_and_evidence_by_observation_ref() -> None:
    recognition = {
        "roundId": "1z1-0",
        "observations": [_observation("post-discard", 0, 5.0)],
    }
    river = {
        "observationRef": "post-discard",
        "discardCandidates": [{"tile": 47, "logScore": 0.0}],
        "sourceFrames": ["before.jpg", "after.jpg", "confirm.jpg"],
        "changeCandidate": {"box": [10, 20, 30, 40]},
        "patchBoxes": [[5, 10, 40, 50]],
        "predictions": [{"tile": 47, "score": 0.1, "quarterTurns": 3}],
    }

    attached = attach_river_evidence(recognition, [river])

    value = attached["observations"][0]
    assert value["discardCandidates"] == [{"tile": 47, "logScore": 0.0}]
    assert value["riverRecognitionEvidence"]["patchBoxes"] == [[5, 10, 40, 50]]


def test_rejects_river_evidence_for_unknown_observation() -> None:
    recognition = {"roundId": "1z1-0", "observations": []}
    try:
        attach_river_evidence(
            recognition,
            [{"observationRef": "missing", "discardCandidates": []}],
        )
    except ValueError as exc:
        assert "unknown observations" in str(exc)
    else:
        raise AssertionError("unknown river evidence must be rejected")
