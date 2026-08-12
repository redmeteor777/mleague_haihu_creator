from __future__ import annotations

from mleague_haihu_creator.score_identity import (
    PointDisplayObservation,
    score_player_candidates,
)


def test_0250_display_matches_all_players_at_opening() -> None:
    observation = PointDisplayObservation(250, confidence=0.9)
    assert score_player_candidates(
        observation, [25000, 25000, 25000, 25000]
    ) == (0, 1, 2, 3)


def test_unique_score_identifies_one_player_candidate() -> None:
    observation = PointDisplayObservation(270, confidence=0.9)
    assert score_player_candidates(
        observation, [24000, 24500, 27000, 24500]
    ) == (2,)


def test_duplicate_score_preserves_both_candidates() -> None:
    observation = PointDisplayObservation(245, confidence=0.9)
    assert score_player_candidates(
        observation, [24000, 24500, 27000, 24500]
    ) == (1, 3)


def test_transitioning_display_is_not_used_for_identity() -> None:
    observation = PointDisplayObservation(240, status="transitioning", confidence=0.9)
    assert score_player_candidates(
        observation, [24000, 24500, 27000, 24500]
    ) == (0, 1, 2, 3)
