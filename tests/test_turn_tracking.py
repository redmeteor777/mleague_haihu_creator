from __future__ import annotations

import pytest

from mleague_haihu_creator.turn_tracking import (
    IllegalTurnTransition,
    TurnAction,
    TurnTracker,
)


def test_normal_turn_advances_clockwise_when_next_draw_arrives() -> None:
    tracker = TurnTracker(dealer=0)
    tracker.apply(TurnAction("draw", 0, 46))
    tracker.apply(TurnAction("discard", 0, 43))
    tracker.apply(TurnAction("draw", 1, 41))
    assert tracker.current_actor == 1
    assert tracker.phase == "wait_discard"


def test_pon_interrupts_order_and_caller_must_discard_without_draw() -> None:
    tracker = TurnTracker(dealer=0)
    tracker.apply(TurnAction("draw", 0, 46))
    tracker.apply(TurnAction("discard", 0, 43))
    tracker.apply(TurnAction("draw", 1, 46))
    tracker.apply(TurnAction("discard", 1, 46))
    tracker.apply(TurnAction("pon", 0, 46, target=1))
    assert tracker.current_actor == 0
    assert tracker.phase == "wait_discard"
    with pytest.raises(IllegalTurnTransition, match="discard is required"):
        tracker.apply(TurnAction("draw", 0, 11))
    tracker.apply(TurnAction("discard", 0, 12))
    tracker.apply(TurnAction("draw", 1, 13))


def test_chi_is_rejected_from_non_preceding_player() -> None:
    tracker = TurnTracker(dealer=0)
    tracker.apply(TurnAction("draw", 0, 27))
    tracker.apply(TurnAction("discard", 0, 27))
    with pytest.raises(IllegalTurnTransition, match="chi is only legal"):
        tracker.apply(TurnAction("chi", 2, 27, target=0))


def test_daiminkan_requires_rinshan_draw_by_caller() -> None:
    tracker = TurnTracker(dealer=0)
    tracker.apply(TurnAction("draw", 0, 31))
    tracker.apply(TurnAction("discard", 0, 31))
    tracker.apply(TurnAction("daiminkan", 2, 31, target=0))
    assert tracker.phase == "wait_rinshan"
    with pytest.raises(IllegalTurnTransition, match="draw belongs to P2"):
        tracker.apply(TurnAction("draw", 3, 11))
    tracker.apply(TurnAction("draw", 2, 11))


def test_tsumo_finishes_round_and_rejects_later_actions() -> None:
    tracker = TurnTracker(dealer=0)
    tracker.apply(TurnAction("draw", 0, 11))
    tracker.apply(TurnAction("tsumo_agari", 0, 11))
    assert tracker.phase == "finished"
    with pytest.raises(IllegalTurnTransition, match="already finished"):
        tracker.apply(TurnAction("discard", 0, 11))


def test_fifth_kan_is_rejected() -> None:
    tracker = TurnTracker(dealer=0)
    tracker.apply(TurnAction("draw", 0, 11))
    for tile in (11, 12, 13, 14):
        tracker.apply(TurnAction("ankan", 0, tile))
        tracker.apply(TurnAction("draw", 0, 21))
    assert tracker.kan_count == 4
    with pytest.raises(IllegalTurnTransition, match="maximum number of kans"):
        tracker.apply(TurnAction("ankan", 0, 15))


def test_haitei_draw_forbids_reach_and_kan() -> None:
    tracker = TurnTracker(dealer=0)
    tracker.apply(TurnAction("draw", 0, 11, is_last_live_wall_tile=True))
    with pytest.raises(IllegalTurnTransition, match="reach is forbidden"):
        tracker.apply(TurnAction("reach", 0))
    with pytest.raises(IllegalTurnTransition, match="kan is forbidden"):
        tracker.apply(TurnAction("ankan", 0, 11))


def test_houtei_discard_cannot_be_called_except_by_ron() -> None:
    tracker = TurnTracker(dealer=0)
    tracker.apply(TurnAction("draw", 0, 11, is_last_live_wall_tile=True))
    tracker.apply(TurnAction("discard", 0, 11))
    with pytest.raises(IllegalTurnTransition, match="forbidden on the houtei"):
        tracker.apply(TurnAction("pon", 1, 11, target=0))
    tracker.apply(TurnAction("ron_agari", 2, 11, target=0))
    assert tracker.phase == "finished"


def test_agari_forfeit_allows_draw_discard_but_rejects_restricted_actions() -> None:
    tracker = TurnTracker(dealer=0)
    tracker.mark_agari_forfeit(0)
    tracker.apply(TurnAction("draw", 0, 11))
    with pytest.raises(IllegalTurnTransition, match="forfeited"):
        tracker.apply(TurnAction("reach", 0))
    tracker.apply(TurnAction("discard", 0, 11))
    tracker.mark_agari_forfeit(1)
    with pytest.raises(IllegalTurnTransition, match="forfeited"):
        tracker.apply(TurnAction("pon", 1, 11, target=0))
