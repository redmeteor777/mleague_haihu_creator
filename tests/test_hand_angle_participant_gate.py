from __future__ import annotations

from mleague_haihu_creator.hand_angle_participant_gate import (
    resolve_participant_angle_gate,
)


CATALOG = {
    "20260720_1201": (
        "2026-07-20 12-01-33.mp4",
        ("鈴木大介", "本田朋広", "小林剛", "浅井堂岐"),
    ),
    "20260720_1046": (
        "2026-07-20 10-46-21.mp4",
        ("萩原聖人", "瑞原明奈", "東城りお", "醍醐大"),
    ),
}


def test_gate_allows_b_only_when_confirmed_left_hander_is_present() -> None:
    left_handed = frozenset({"鈴木大介"})
    with_daisuke = resolve_participant_angle_gate(
        "meld20260720_1201_w001_hand-shot-0001.jpg",
        catalog=CATALOG,
        confirmed_left_handed_players=left_handed,
    )
    without_daisuke = resolve_participant_angle_gate(
        "meld20260720_1046_w001_hand-shot-0001.jpg",
        catalog=CATALOG,
        confirmed_left_handed_players=left_handed,
    )
    assert with_daisuke.angle_b_possible is True
    assert without_daisuke.angle_b_possible is False


def test_gate_leaves_unknown_candidate_unresolved() -> None:
    result = resolve_participant_angle_gate(
        "legacy_unmapped_keyframe-0041.jpg",
        catalog=CATALOG,
        confirmed_left_handed_players=frozenset({"鈴木大介"}),
    )
    assert result.status == "unresolved"
    assert result.angle_b_possible is None
