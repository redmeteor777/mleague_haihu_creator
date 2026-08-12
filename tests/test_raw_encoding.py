from __future__ import annotations

import json
from urllib.parse import unquote

import pytest

from mleague_haihu_creator.raw_encoding import (
    RawAction,
    RawRoundInput,
    encode_added_kan,
    encode_call,
    encode_closed_kan,
    encode_round_log,
    encode_round_payload,
)
from mleague_haihu_creator.result_observation import ResolvedRoundResult


HANDS = tuple((11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 24) for _ in range(4))


def _result(
    *,
    result_type: str = "agari",
    winner: int | None = 2,
    target: int | None = 3,
    status: str = "confirmed",
) -> ResolvedRoundResult:
    return ResolvedRoundResult(
        status=status,  # type: ignore[arg-type]
        result_type=result_type,  # type: ignore[arg-type]
        winner=winner,
        target=target,
        score_delta=(0, 0, 8000, -8000),
        scores_after=None,
        detail_text=None,
        reasons=(),
        evidence_refs=("result-frame",),
    )


def _round(
    *,
    actions: tuple[RawAction, ...],
    result: ResolvedRoundResult | None = None,
    dora: tuple[int, ...] = (41,),
) -> RawRoundInput:
    return RawRoundInput(
        round_id="1z1-0",
        kyotaku=0,
        scores=(25000, 25000, 25000, 25000),
        dora_indicators=dora,
        ura_indicators=(),
        initial_hands=HANDS,  # type: ignore[arg-type]
        actions=actions,
        result=result or _result(),
    )


def test_open_call_strings_preserve_called_and_red_tile_positions() -> None:
    assert encode_call(RawAction("chi", 1, 37, 0, (36, 38))) == "c373638"
    assert encode_call(RawAction("pon", 0, 35, 3, (53, 35))) == "p355335"
    assert encode_call(RawAction("pon", 0, 35, 2, (53, 35))) == "53p3535"
    assert encode_call(RawAction("pon", 0, 35, 1, (53, 35))) == "5335p35"
    assert (
        encode_call(RawAction("daiminkan", 0, 26, 1, (26, 26, 26)))
        == "2626m2626"
    )


def test_kan_strings_follow_measured_raw_forms() -> None:
    assert encode_closed_kan(RawAction("ankan", 0, 51, consumed=(15, 15, 15))) == "511515a15"
    assert encode_added_kan(RawAction("kakan", 0, 52, 1, (25, 25, 25))) == "2525k5225"


def test_chi_must_form_a_suited_sequence() -> None:
    with pytest.raises(ValueError, match="suited sequence"):
        encode_call(RawAction("chi", 1, 37, 0, (35, 38)))


def test_round_log_distributes_global_actions_into_four_player_columns() -> None:
    actions = (
        RawAction("draw", 0, 15),
        RawAction("discard", 0, 15, tsumogiri=True),
        RawAction("draw", 1, 21),
        RawAction("reach", 1),
        RawAction("discard", 1, 22),
        RawAction("pon", 3, 22, 1, (22, 22)),
        RawAction("discard", 3, 31),
    )

    log = encode_round_log(_round(actions=actions))

    assert len(log) == 17
    assert log[0] == [0, 0, 0]
    assert log[5] == [15]
    assert log[6] == [60]
    assert log[8] == [21]
    assert log[9] == ["r22"]
    assert log[14] == ["22p2222"]
    assert log[15] == [31]
    assert log[16] == ["和了", [0, 0, 8000, -8000], [2, 3, 2, "詳細未確定"]]


def test_payload_is_compact_percent_encoded_utf8_json() -> None:
    actions = (
        RawAction("draw", 0, 15),
        RawAction("discard", 0, 15),
        RawAction("draw", 1, 21),
        RawAction("discard", 1, 21),
        RawAction("draw", 2, 31),
    )
    value = _round(
        actions=actions,
        result=_result(winner=2, target=2),
    )

    encoded = encode_round_payload(
        value,
        title="Mリーグ",
        round_name="東1局0本場",
        player_names=("P0", "P1", "P2", "P3"),
    )
    payload = json.loads(unquote(encoded))

    assert payload["title"] == ["Mリーグ", "東1局0本場"]
    assert payload["name"] == ["P0", "P1", "P2", "P3"]
    assert payload["rule"] == {"aka": 1}
    assert len(payload["log"][0]) == 17


def test_ankan_requires_rinshan_draw_and_extra_dora_indicator() -> None:
    actions = (
        RawAction("draw", 0, 51),
        RawAction("ankan", 0, 51, consumed=(15, 15, 15)),
        RawAction("draw", 0, 31),
        RawAction("discard", 0, 31),
    )
    draw = _result(result_type="exhaustive_draw", winner=None, target=None)

    log = encode_round_log(_round(actions=actions, result=draw, dora=(41, 42)))

    assert log[2] == [41, 42]
    assert log[5] == [51, 31]
    assert log[6] == ["511515a15", 31]
    assert log[16] == ["流局", [0, 0, 8000, -8000]]


def test_illegal_turn_order_is_rejected_before_raw_output() -> None:
    with pytest.raises(ValueError, match="illegal raw action sequence"):
        encode_round_log(_round(actions=(RawAction("draw", 1, 21),)))


def test_unresolved_or_chombo_attempt_is_not_raw_eligible() -> None:
    with pytest.raises(ValueError, match="needs_review"):
        _round(actions=(), result=_result(status="needs_review"))
    with pytest.raises(ValueError, match="only a valid"):
        _round(
            actions=(),
            result=ResolvedRoundResult(
                status="confirmed",
                result_type="chombo",
                winner=None,
                target=None,
                score_delta=None,
                scores_after=None,
                detail_text=None,
                reasons=(),
                evidence_refs=(),
            ),
        )
