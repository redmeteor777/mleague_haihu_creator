from __future__ import annotations

from mleague_haihu_creator.hand_continuity import (
    assess_call_transition,
    assess_normal_transition,
    chi_consumed_options,
    rank_hand_owner_candidates,
)


def test_normal_turn_changes_at_most_one_tile_each_way() -> None:
    value = assess_normal_transition(
        [11, 12, 13, 14, 15],
        [11, 12, 13, 14, 19],
    )
    assert value.legal
    assert value.removed == (15,)
    assert value.added == (19,)


def test_normal_turn_rejects_two_replacements() -> None:
    assert not assess_normal_transition(
        [11, 12, 13, 14],
        [11, 12, 18, 19],
    ).legal


def test_red_five_is_same_kind_for_continuity() -> None:
    value = assess_normal_transition([51, 12, 13], [15, 12, 13])
    assert value.legal
    assert value.cost == 0


def test_chi_consumed_options_cover_all_sequences_containing_discard() -> None:
    assert chi_consumed_options(37) == ((35, 36), (36, 38), (38, 39))


def test_pon_consumes_pair_and_optional_following_discard() -> None:
    before = [46, 46, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22]
    after = [12, 13, 14, 15, 16, 17, 18, 19, 21, 22]
    values = assess_call_transition(before, after, kind="pon", called_tile=46)
    assert len(values) == 1
    assert values[0].consumed == (46, 46)
    assert values[0].discard_candidates == (11,)
    assert values[0].phase == "after_call_discard"


def test_chi_rejects_hand_without_any_legal_consumed_pair() -> None:
    before = [31, 32, 33, 34, 41, 42, 43, 44, 45, 46, 47, 11, 12]
    after = before[:-3]
    assert assess_call_transition(before, after, kind="chi", called_tile=37) == []


def test_daiminkan_allows_consumption_plus_rinshan_exchange() -> None:
    before = [41, 41, 41, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21]
    after = [12, 13, 14, 15, 16, 17, 18, 19, 21, 22]
    values = assess_call_transition(before, after, kind="daiminkan", called_tile=41)
    assert len(values) == 1
    assert values[0].consumed == (41, 41, 41)
    assert values[0].removed == (11,)
    assert values[0].added == (22,)


def test_owner_ranking_eliminates_unrelated_hand() -> None:
    observed = [11, 12, 13, 14, 19]
    candidates = rank_hand_owner_candidates(
        observed,
        {
            0: [11, 12, 13, 14, 15],
            1: [21, 22, 23, 24, 25],
        },
    )
    assert [value.player for value in candidates] == [0]
