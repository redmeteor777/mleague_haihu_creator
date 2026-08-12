from __future__ import annotations

from mleague_haihu_creator.subject_tracking import resolve_subject


def test_unique_color_mapping_is_still_inferred_not_confirmed() -> None:
    value = resolve_subject(
        nameplate_color="blue",
        color_status="confirmed",
        color_confidence=0.9,
        color_to_players={"blue": (3,)},
    )
    assert value.candidates == (3,)
    assert value.status == "inferred"


def test_ambiguous_green_is_resolved_by_turn_constraint() -> None:
    value = resolve_subject(
        nameplate_color="green",
        color_status="confirmed",
        color_confidence=0.8,
        color_to_players={"green": (0, 2)},
        legal_turn_players=(1, 2),
    )
    assert value.candidates == (2,)
    assert value.status == "inferred"


def test_visual_turn_conflict_requires_review() -> None:
    value = resolve_subject(
        nameplate_color="blue",
        color_status="confirmed",
        color_confidence=0.9,
        color_to_players={"blue": (3,)},
        legal_turn_players=(0,),
    )
    assert value.status == "needs_review"
    assert "conflict" in value.reasons[-1]


def test_without_color_multiple_legal_players_are_preserved() -> None:
    value = resolve_subject(
        nameplate_color=None,
        color_status="needs_review",
        color_confidence=0.0,
        color_to_players={},
        legal_turn_players=(0, 1),
    )
    assert value.candidates == (0, 1)
    assert value.status == "needs_review"


def test_hand_continuity_constrains_player_before_color() -> None:
    value = resolve_subject(
        nameplate_color="green",
        color_status="confirmed",
        color_confidence=0.8,
        color_to_players={"green": (0, 2)},
        legal_turn_players=(0, 1, 2, 3),
        hand_continuity_players=(2,),
    )
    assert value.candidates == (2,)
    assert value.status == "inferred"


def test_hand_continuity_turn_conflict_requires_review() -> None:
    value = resolve_subject(
        nameplate_color=None,
        color_status="needs_review",
        color_confidence=0.0,
        color_to_players={},
        legal_turn_players=(1,),
        hand_continuity_players=(2,),
    )
    assert value.status == "needs_review"
    assert "conflict" in value.reasons[-1]


def test_unique_point_display_resolves_ambiguous_nameplate_class() -> None:
    value = resolve_subject(
        nameplate_color="green",
        color_status="confirmed",
        color_confidence=0.8,
        color_to_players={"green": (0, 2)},
        score_players=(2,),
    )
    assert value.candidates == (2,)
    assert value.status == "inferred"
