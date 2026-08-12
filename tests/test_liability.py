from __future__ import annotations

import pytest

from mleague_haihu_creator.liability import LiabilityTracker, MeldEvent


def test_third_dragon_feed_creates_daisangen_liability_candidate() -> None:
    tracker = LiabilityTracker()
    assert tracker.record(MeldEvent("m1", "ankan", 0, 45)) == ()
    assert tracker.record(MeldEvent("m2", "pon", 0, 46, target=1)) == ()
    created = tracker.record(MeldEvent("m3", "pon", 0, 47, target=2))
    assert len(created) == 1
    assert created[0].kind == "daisangen"
    assert created[0].winner == 0
    assert created[0].liable_player == 2
    assert created[0].trigger_event_ref == "m3"


def test_fourth_wind_feed_creates_daisushi_liability_candidate() -> None:
    tracker = LiabilityTracker()
    tracker.record(MeldEvent("m1", "pon", 1, 41, target=0))
    tracker.record(MeldEvent("m2", "ankan", 1, 42))
    tracker.record(MeldEvent("m3", "pon", 1, 43, target=2))
    created = tracker.record(MeldEvent("m4", "daiminkan", 1, 44, target=3))
    assert {value.kind for value in created} == {"daisushi"}
    assert created[0].liable_player == 3


def test_fourth_kan_feed_creates_suukantsu_liability_candidate() -> None:
    tracker = LiabilityTracker()
    tracker.record(MeldEvent("k1", "ankan", 2, 11))
    tracker.record(MeldEvent("k2", "ankan", 2, 22))
    tracker.record(MeldEvent("p3", "pon", 2, 33, target=1))
    tracker.record(MeldEvent("k3", "kakan", 2, 33))
    created = tracker.record(MeldEvent("k4", "daiminkan", 2, 44, target=0))
    assert {value.kind for value in created} == {"suukantsu"}
    assert created[0].liable_player == 0


def test_kakan_does_not_create_a_new_honor_set_or_feed_liability() -> None:
    tracker = LiabilityTracker()
    tracker.record(MeldEvent("m1", "pon", 0, 45, target=1))
    assert tracker.record(MeldEvent("m2", "kakan", 0, 45)) == ()


def test_kakan_requires_an_existing_pon() -> None:
    tracker = LiabilityTracker()
    with pytest.raises(ValueError, match="upgrade an existing pon"):
        tracker.record(MeldEvent("m1", "kakan", 0, 45))


def test_duplicate_event_reference_is_rejected() -> None:
    tracker = LiabilityTracker()
    tracker.record(MeldEvent("m1", "ankan", 0, 45))
    with pytest.raises(ValueError, match="duplicate meld event_ref"):
        tracker.record(MeldEvent("m1", "ankan", 0, 46))


def test_red_five_pon_can_be_upgraded_by_normal_five_kakan() -> None:
    tracker = LiabilityTracker()
    tracker.record(MeldEvent("m1", "pon", 0, 51, target=1))
    assert tracker.record(MeldEvent("m2", "kakan", 0, 15)) == ()


def test_player_cannot_call_their_own_discard() -> None:
    with pytest.raises(ValueError, match="own discard"):
        MeldEvent("m1", "pon", 0, 45, target=0)
