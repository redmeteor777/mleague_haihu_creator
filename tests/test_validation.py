from __future__ import annotations

from mleague_haihu_creator.validation import validate_reconstructed, validate_round


HANDS = [
    [*range(11, 20), 21, 22, 23, 24],
    [*range(25, 30), *range(31, 39)],
    [39, *range(41, 48), 11, 12, 13, 14, 15],
    [*range(16, 20), *range(21, 30)],
]


def _round() -> dict:
    return {
        "roundId": "1z1-0",
        "status": "inferred",
        "initialHands": [list(hand) for hand in HANDS],
        "events": [
            {"sequence": 0, "type": "draw", "actor": 0, "tile": 31},
            {"sequence": 1, "type": "discard", "actor": 0, "tile": 24},
        ],
        "result": {
            "status": "confirmed",
            "resultType": "agari",
            "winner": 1,
            "target": 0,
            "scoreDelta": [-8000, 8000, 0, 0],
        },
    }


def test_valid_round_replays_without_issues() -> None:
    assert validate_round(_round()) == ()


def test_discard_must_exist_in_actor_hand() -> None:
    value = _round()
    value["events"][1]["tile"] = 47
    issues = validate_round(value)
    assert any(issue.code == "discard_not_in_hand" for issue in issues)


def test_turn_order_is_checked_independently() -> None:
    value = _round()
    value["events"][0]["actor"] = 1
    issues = validate_round(value)
    assert any(issue.code == "illegal_turn_transition" for issue in issues)


def test_physical_fifth_copy_is_rejected_after_red_normalization() -> None:
    value = _round()
    for player in range(4):
        value["initialHands"][player][0] = 15 if player < 3 else 51
    value["initialHands"][0][1] = 15
    issues = validate_round(value)
    assert any(issue.code == "physical_tile_count_exceeded" for issue in issues)


def test_reconstructed_validation_closes_gate_on_review_and_bad_order() -> None:
    first = _round() | {"roundId": "1z2-0", "status": "needs_review"}
    second = _round()
    output = validate_reconstructed(
        {"gameId": "g", "rounds": [first, second]}
    )
    assert output["valid"] is False
    assert output["rawEligible"] is False
    codes = {value["code"] for value in output["issues"]}
    assert "round_order_invalid" in codes
    assert "round_needs_review" in codes


def test_unknown_event_type_is_rejected() -> None:
    value = _round()
    value["events"][0]["type"] = "teleport"
    issues = validate_round(value)
    assert any(issue.code == "unsupported_event_type" for issue in issues)


def test_ankan_consumes_four_concealed_tiles_and_requires_rinshan() -> None:
    value = _round()
    value["initialHands"] = [list(hand) for hand in HANDS]
    value["initialHands"][0] = [11, 11, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22]
    value["initialHands"][2] = [39, *range(41, 48), 39, 12, 13, 14, 15]
    value["events"] = [
        {"sequence": 0, "type": "draw", "actor": 0, "tile": 11},
        {
            "sequence": 1,
            "type": "ankan",
            "actor": 0,
            "tile": 11,
            "consumed": [11, 11, 11],
        },
        {"sequence": 2, "type": "draw", "actor": 0, "tile": 31},
        {"sequence": 3, "type": "discard", "actor": 0, "tile": 31},
    ]
    value["result"] = {
        "status": "confirmed",
        "resultType": "exhaustive_draw",
        "scoreDelta": [0, 0, 0, 0],
    }

    assert validate_round(value) == ()


def test_ankan_rejects_tiles_not_held_in_concealed_hand() -> None:
    value = _round()
    value["events"] = [
        {"sequence": 0, "type": "draw", "actor": 0, "tile": 11},
        {
            "sequence": 1,
            "type": "ankan",
            "actor": 0,
            "tile": 47,
            "consumed": [47, 47, 47],
        },
    ]

    issues = validate_round(value)

    assert any(issue.code == "ankan_tile_not_in_hand" for issue in issues)


def test_kakan_requires_matching_earlier_pon() -> None:
    value = _round()
    value["events"] = [
        {"sequence": 0, "type": "draw", "actor": 0, "tile": 22},
        {
            "sequence": 1,
            "type": "kakan",
            "actor": 0,
            "tile": 22,
            "target": 3,
            "consumed": [22, 22, 22],
        },
    ]

    issues = validate_round(value)

    assert any(issue.code == "kakan_without_matching_pon" for issue in issues)


def test_kakan_consumes_only_added_tile_after_matching_pon() -> None:
    value = _round()
    value["initialHands"][1] = [22, 22, 27, 28, 29, *range(31, 39)]
    value["initialHands"][3] = [16, 17, 18, 19, 21, 41, 23, 24, 25, 26, 27, 28, 29]
    value["events"] = [
        {"sequence": 0, "type": "draw", "actor": 0, "tile": 31},
        {"sequence": 1, "type": "discard", "actor": 0, "tile": 22},
        {"sequence": 2, "type": "pon", "actor": 1, "tile": 22, "target": 0, "consumed": [22, 22]},
        {"sequence": 3, "type": "discard", "actor": 1, "tile": 27},
        {"sequence": 4, "type": "draw", "actor": 2, "tile": 42},
        {"sequence": 5, "type": "discard", "actor": 2, "tile": 42},
        {"sequence": 6, "type": "draw", "actor": 3, "tile": 31},
        {"sequence": 7, "type": "discard", "actor": 3, "tile": 23},
        {"sequence": 8, "type": "draw", "actor": 0, "tile": 32},
        {"sequence": 9, "type": "discard", "actor": 0, "tile": 12},
        {"sequence": 10, "type": "draw", "actor": 1, "tile": 22},
        {
            "sequence": 11,
            "type": "kakan",
            "actor": 1,
            "tile": 22,
            "target": 0,
            "consumed": [22, 22, 22],
        },
        {"sequence": 12, "type": "draw", "actor": 1, "tile": 33},
        {"sequence": 13, "type": "discard", "actor": 1, "tile": 33},
    ]
    value["result"] = {
        "status": "confirmed",
        "resultType": "exhaustive_draw",
        "scoreDelta": [0, 0, 0, 0],
    }

    assert validate_round(value) == ()


def test_reach_must_be_followed_immediately_by_own_discard() -> None:
    value = _round()
    value["events"] = [
        {"sequence": 0, "type": "draw", "actor": 0, "tile": 31},
        {"sequence": 1, "type": "reach", "actor": 0},
        {
            "sequence": 2,
            "type": "ankan",
            "actor": 0,
            "tile": 11,
            "consumed": [11, 11, 11],
        },
    ]

    issues = validate_round(value)

    assert any(issue.code == "reach_not_followed_by_discard" for issue in issues)


def test_reach_followed_by_own_discard_is_valid() -> None:
    value = _round()
    value["events"] = [
        {"sequence": 0, "type": "draw", "actor": 0, "tile": 31},
        {"sequence": 1, "type": "reach", "actor": 0},
        {"sequence": 2, "type": "discard", "actor": 0, "tile": 24},
    ]
    value["result"] = {
        "status": "confirmed",
        "resultType": "exhaustive_draw",
        "scoreDelta": [0, 0, 0, 0],
    }

    assert validate_round(value) == ()
