from mleague_haihu_creator.turn_timeline import (
    attach_turn_observations,
    build_turn_timeline,
    compare_turn_timeline_with_reference,
)


def _river() -> dict:
    return {
        "artifactType": "reviewed_river_state_count",
        "roundId": "1z1-0",
        "source": {"rawUsedForGeneration": False},
        "players": [
            {
                "seatIndex": 0,
                "player": "A",
                "stateGroups": [[1.0], [5.0]],
                "terminalWithoutDiscardGroups": [],
            },
            {
                "seatIndex": 1,
                "player": "B",
                "stateGroups": [[2.0], [6.0]],
                "terminalWithoutDiscardGroups": [[6.0]],
            },
            {
                "seatIndex": 2,
                "player": "C",
                "stateGroups": [[3.0]],
                "terminalWithoutDiscardGroups": [],
            },
            {
                "seatIndex": 3,
                "player": "D",
                "stateGroups": [[4.0]],
                "terminalWithoutDiscardGroups": [],
            },
        ],
    }


def test_build_turn_timeline_projects_player_local_raw_shape() -> None:
    value = build_turn_timeline(_river(), dealer=0)
    assert [turn["actor"] for turn in value["turns"]] == [0, 1, 2, 3, 0, 1]
    assert value["summary"] == {
        "turnCount": 6,
        "discardCount": 5,
        "callCount": 0,
        "terminalKind": "tsumo",
        "perPlayerTurnCount": [2, 2, 1, 1],
        "perPlayerDiscardCount": [2, 1, 1, 1],
        "perPlayerActorMismatchCount": [0, 0, 0, 0],
        "unverifiedRotationTurnCount": 0,
        "countInvariantValid": True,
        "automaticallyResolvedActorCount": 6,
        "fullyAutomaticActorCount": 0,
        "actorResolutionWithReviewedInputCount": 6,
    }
    assert value["players"][1]["drawsAndCalls"] == [
        {"kind": "draw", "tile": None},
        {"kind": "draw", "tile": None},
    ]
    assert value["turns"][-1]["end"]["kind"] == "tsumo"
    assert value["turns"][0]["actorResolution"]["status"] == "inferred"
    assert value["turns"][0]["actorResolution"]["completion"] == "補完あり"
    assert value["turns"][0]["actorResolution"]["signals"][1] == {
        "kind": "turn_sequence_constraint",
        "expectedActor": 0,
        "matched": True,
        "automated": True,
    }
    assert all(
        turn["verifiedAgainstOriginalRotation"] for turn in value["turns"]
    )


def test_normal_actor_mismatch_resyncs_but_marks_remaining_rotation_unverified() -> None:
    river = _river()
    river["players"][0]["stateGroups"] = [[1.0], [4.0]]
    river["players"][1]["stateGroups"] = [[5.0]]
    river["players"][1]["terminalWithoutDiscardGroups"] = []
    river["players"][2]["stateGroups"] = [[2.0], [6.0]]
    river["players"][2]["terminalWithoutDiscardGroups"] = [[6.0]]
    river["players"][3]["stateGroups"] = [[3.0]]

    value = build_turn_timeline(river, dealer=0)

    assert [turn["actor"] for turn in value["turns"]] == [0, 2, 3, 0, 1, 2]
    sequence_signals = [
        next(
            signal
            for signal in turn["actorResolution"]["signals"]
            if signal["kind"] == "turn_sequence_constraint"
        )
        for turn in value["turns"]
    ]
    assert [signal["matched"] for signal in sequence_signals] == [
        True,
        False,
        True,
        True,
        True,
        True,
    ]
    assert [
        turn["verifiedAgainstOriginalRotation"] for turn in value["turns"]
    ] == [True, False, False, False, False, False]
    assert value["summary"]["perPlayerActorMismatchCount"] == [0, 0, 1, 0]
    assert value["summary"]["unverifiedRotationTurnCount"] == 5


def test_terminal_actor_mismatch_is_counted_and_marks_terminal_unverified() -> None:
    river = _river()
    river["players"][1]["stateGroups"] = [[2.0]]
    river["players"][1]["terminalWithoutDiscardGroups"] = []
    river["players"][2]["stateGroups"] = [[3.0], [6.0]]
    river["players"][2]["terminalWithoutDiscardGroups"] = [[6.0]]

    value = build_turn_timeline(river, dealer=0)

    assert [turn["actor"] for turn in value["turns"]] == [0, 1, 2, 3, 0, 2]
    assert all(
        turn["verifiedAgainstOriginalRotation"]
        for turn in value["turns"][:-1]
    )
    assert value["turns"][-1]["verifiedAgainstOriginalRotation"] is False
    terminal_constraint = next(
        signal
        for signal in value["turns"][-1]["actorResolution"]["signals"]
        if signal["kind"] == "turn_sequence_constraint"
    )
    assert terminal_constraint["matched"] is False
    assert value["summary"]["perPlayerActorMismatchCount"] == [0, 0, 1, 0]
    assert value["summary"]["unverifiedRotationTurnCount"] == 1


def test_call_replaces_normal_successor_even_when_actor_is_same_as_normal() -> None:
    river = _river()
    calls = [
        {
            "source": {"rawUsedForGeneration": False},
            "events": [
                {
                    "eventRef": "chi-1",
                    "kind": "chi",
                    "target": "B",
                    "actor": "C",
                    "calledTileStatus": "unclassified",
                    "targetDiscard": {"actionObservedAt": 2.1},
                    "callExposure": {"observedAt": 2.3},
                    "callerDiscard": {"actionObservedAt": 3.1},
                }
            ]
        }
    ]
    value = build_turn_timeline(river, calls, dealer=0)
    assert value["turns"][2]["start"] == {
        "kind": "chi",
        "tile": None,
        "tileStatus": "unclassified",
        "target": 1,
        "observedAt": 2.3,
        "eventRef": "chi-1",
    }


def test_build_turn_timeline_rejects_call_artifact_without_leakage_guard() -> None:
    calls = [{"source": {"rawUsedForGeneration": True}, "events": []}]
    try:
        build_turn_timeline(_river(), calls, dealer=0)
    except ValueError as exc:
        assert "call artifact" in str(exc)
    else:
        raise AssertionError("raw-contaminated call evidence was accepted")


def test_compare_turn_timeline_reports_structural_match(monkeypatch) -> None:
    timeline = build_turn_timeline(_river(), dealer=0)
    log = [None] * 17
    for base in (4, 7, 10, 13):
        log[base] = []
    log[5], log[6] = [11, 12], [21, 22]
    log[8], log[9] = [13, 14], [23]
    log[11], log[12] = [15], [24]
    log[14], log[15] = [16], [25]
    log[16] = ["和了", [0, 0, 0, 0], [1, 1, 1, "x"]]
    reference_turns = [
        {"actor": actor, "rawAction": 11, "discard": 21}
        for actor in [0, 1, 2, 3, 0]
    ] + [{"actor": 1, "rawAction": 11, "discard": None}]
    monkeypatch.setattr(
        "mleague_haihu_creator.turn_timeline.decode_reference_round",
        lambda value: log,
    )
    monkeypatch.setattr(
        "mleague_haihu_creator.turn_timeline.reference_turns",
        lambda value, dealer: reference_turns,
    )
    result = compare_turn_timeline_with_reference(
        timeline,
        {"gameId": "G", "rounds": [{"roundId": "1z1-0"}]},
    )
    assert result["status"] == "exact_structure_match"
    assert result["comparison"]["chronologicalActorStartEndExactCount"] == 6


def test_attach_turn_observations_keeps_review_candidate_unselected() -> None:
    timeline = build_turn_timeline(_river(), dealer=0)
    observation = {
        "artifactType": "first-turn",
        "productionInputEligible": True,
        "referenceRawUsed": False,
        "events": [
            {
                "eventId": "draw-1",
                "type": "draw",
                "tileCandidates": [
                    {"tileCode": 46, "score": 0.1},
                    {"tileCode": 31, "score": 0.2},
                ],
                "verification": {"status": "needs_review"},
            },
            {
                "eventId": "discard-1",
                "type": "discard",
                "tileCandidates": [{"tileCode": 43, "score": 0.1}],
                "verification": {"status": "confirmed"},
            },
        ],
    }
    bindings = {
        "roundId": "1z1-0",
        "source": {"rawUsedForGeneration": False},
        "bindings": [
            {"eventId": "draw-1", "turnIndex": 0, "role": "start"},
            {"eventId": "discard-1", "turnIndex": 0, "role": "end"},
        ],
    }
    value = attach_turn_observations(timeline, [observation], bindings)
    assert value["turns"][0]["start"]["tile"] is None
    assert value["turns"][0]["start"]["tileStatus"] == "needs_review"
    assert value["turns"][0]["end"]["tile"] == 43
    assert value["turns"][0]["end"]["tileStatus"] == "confirmed"
    assert value["summary"]["tileCandidateRoleCount"] == 2
    assert value["summary"]["confirmedTileRoleCount"] == 1
