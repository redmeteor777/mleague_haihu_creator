from __future__ import annotations

import pytest

from mleague_haihu_creator.round_state import (
    PointPenalty,
    RoundAttempts,
    RoundResult,
)


def test_chombo_replay_keeps_attempts_separate_and_reuses_round_identity() -> None:
    rounds = RoundAttempts(round_id="1z1-0", dealer=0, honba=0)
    first = rounds.start(scores_at_start=(25000, 25000, 25000, 25000), kyotaku_at_start=0)
    first.append_event({"type": "discard", "actor": 0, "tile": 11})
    first.finish(
        RoundResult("chombo", evidence_refs=("obs-chombo",)),
        penalties=(PointPenalty(2, -20.0, "invalid_agari"),),
    )

    replay = rounds.start(
        scores_at_start=(25000, 25000, 25000, 25000),
        kyotaku_at_start=0,
    )
    assert first.attempt_id == "1z1-0@0"
    assert replay.attempt_id == "1z1-0@1"
    assert replay.round_id == first.round_id
    assert replay.dealer == first.dealer
    assert replay.honba == first.honba
    assert replay.events == []
    assert rounds.penalties[0].player == 2
    assert rounds.penalties[0].total_points == -20.0


def test_only_completed_non_chombo_attempt_is_raw_eligible() -> None:
    rounds = RoundAttempts(round_id="2z4-3", dealer=3, honba=3)
    first = rounds.start(scores_at_start=(10000, 20000, 30000, 40000), kyotaku_at_start=1)
    first.finish(RoundResult("chombo"))
    assert rounds.raw_eligible_attempt is None
    replay = rounds.start(scores_at_start=(10000, 20000, 30000, 40000), kyotaku_at_start=1)
    replay.finish(RoundResult("exhaustive_draw"))
    assert rounds.raw_eligible_attempt is replay


def test_valid_round_result_cannot_start_a_replay() -> None:
    rounds = RoundAttempts(round_id="1z2-0", dealer=1, honba=0)
    attempt = rounds.start(scores_at_start=(25000, 25000, 25000, 25000), kyotaku_at_start=0)
    attempt.finish(RoundResult("agari"))
    with pytest.raises(ValueError, match="only a chombo"):
        rounds.start(scores_at_start=(25000, 25000, 25000, 25000), kyotaku_at_start=0)


def test_replay_requires_reobserved_start_state_but_does_not_force_old_values() -> None:
    rounds = RoundAttempts(round_id="1z3-1", dealer=2, honba=1)
    first = rounds.start(scores_at_start=(25000, 25000, 25000, 25000), kyotaku_at_start=2)
    first.finish(RoundResult("chombo"))
    replay = rounds.start(scores_at_start=(24900, 25000, 25100, 25000), kyotaku_at_start=1)
    assert replay.scores_at_start == (24900, 25000, 25100, 25000)
    assert replay.kyotaku_at_start == 1


def test_round_id_honba_must_match() -> None:
    rounds = RoundAttempts(round_id="1z1-2", dealer=0, honba=1)
    with pytest.raises(ValueError, match="round_id honba"):
        rounds.start(scores_at_start=(25000, 25000, 25000, 25000), kyotaku_at_start=0)


def test_abortive_draw_result_is_rejected_at_runtime() -> None:
    with pytest.raises(ValueError, match="unsupported round result"):
        RoundResult("abortive_draw")  # type: ignore[arg-type]


def test_non_chombo_penalty_is_separate_from_round_result() -> None:
    rounds = RoundAttempts(round_id="1z4-0", dealer=3, honba=0)
    attempt = rounds.start(scores_at_start=(25000, 25000, 25000, 25000), kyotaku_at_start=0)
    attempt.finish(
        RoundResult("exhaustive_draw"),
        penalties=(PointPenalty(1, -20.0, "red_card", source="red_card"),),
    )
    assert attempt.result is not None
    assert attempt.result.type == "exhaustive_draw"
    assert rounds.penalties[0].source == "red_card"


def test_intentional_chombo_penalty_applies_multiplier() -> None:
    penalty = PointPenalty(0, -20.0, "intentional_chombo", multiplier=3)
    assert penalty.total_points == -60.0
