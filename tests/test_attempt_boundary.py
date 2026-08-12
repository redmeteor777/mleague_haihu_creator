from __future__ import annotations

import pytest

from mleague_haihu_creator.attempt_boundary import (
    BoundarySignal,
    ReplayBoundaryObservation,
    apply_replay_boundary,
    resolve_replay_boundary,
)
from mleague_haihu_creator.round_state import RoundAttempts, RoundResult


def _signal(
    value: bool,
    *,
    direct: bool = True,
    ref: str | None = None,
) -> BoundarySignal:
    return BoundarySignal(value, 0.95, direct=direct, evidence_ref=ref)


def _observation(
    *,
    current_round_id: str = "1z1-0",
    adjudication: BoundarySignal | None = None,
    fresh: BoundarySignal | None = None,
    cleared: BoundarySignal | None = None,
    resumed: BoundarySignal | None = None,
    color_changed: BoundarySignal | None = None,
    scores=(25000, 25000, 25000, 25000),
    kyotaku: int | None = 0,
) -> ReplayBoundaryObservation:
    return ReplayBoundaryObservation(
        observation_ref="boundary-1",
        previous_round_id="1z1-0",
        current_round_id=current_round_id,
        previous_dealer=0,
        current_dealer=0 if current_round_id == "1z1-0" else 1,
        previous_honba=0,
        current_honba=0,
        adjudication_chombo=adjudication or _signal(False),
        fresh_four_player_deal=fresh or _signal(True, ref="fresh-deal"),
        rivers_and_melds_cleared=cleared or _signal(True, ref="empty-table"),
        live_play_resumed=resumed or _signal(True, ref="live-resumed"),
        tile_back_color_changed=color_changed or _signal(False),
        scores_at_restart=scores,
        kyotaku_at_restart=kyotaku,
    )


def test_normal_next_round_is_confirmed_not_a_replay() -> None:
    result = resolve_replay_boundary(_observation(current_round_id="1z2-0"))
    assert result.status == "confirmed"
    assert result.is_replay_start is False
    assert result.review_item is None


def test_direct_adjudication_and_persistent_reset_confirm_replay() -> None:
    result = resolve_replay_boundary(
        _observation(adjudication=_signal(True, ref="chombo-caption"))
    )
    assert result.status == "confirmed"
    assert result.is_replay_start is True
    assert "chombo-caption" in result.evidence_refs


def test_different_tile_back_set_and_fresh_deal_confirm_replay_without_caption() -> None:
    result = resolve_replay_boundary(
        _observation(color_changed=_signal(True, ref="tile-back-switch"))
    )
    assert result.status == "confirmed"
    assert result.is_replay_start is True


def test_same_round_display_alone_is_sent_to_review() -> None:
    result = resolve_replay_boundary(
        _observation(
            fresh=_signal(False),
            cleared=_signal(False),
            resumed=_signal(False),
        )
    )
    assert result.status == "needs_review"
    assert result.is_replay_start is False
    assert result.review_item is not None
    assert result.review_item.reason_code == "ambiguous_chombo_replay_boundary"


def test_short_opening_replay_does_not_pass_without_live_play_resumption() -> None:
    result = resolve_replay_boundary(
        _observation(
            color_changed=_signal(True),
            resumed=_signal(False),
        )
    )
    assert result.status == "needs_review"


def test_indirect_required_signal_marks_boundary_inferred() -> None:
    result = resolve_replay_boundary(
        _observation(color_changed=_signal(True, direct=False))
    )
    assert result.status == "inferred"
    assert result.is_replay_start is True


def test_apply_boundary_finishes_chombo_and_starts_fresh_attempt() -> None:
    rounds = RoundAttempts(round_id="1z1-0", dealer=0, honba=0)
    first = rounds.start(
        scores_at_start=(26000, 24000, 25000, 25000), kyotaku_at_start=1
    )
    first.append_event({"type": "reach", "actor": 1})
    observation = _observation(
        adjudication=_signal(True, ref="chombo-caption"),
        scores=(25000, 25000, 25000, 25000),
        kyotaku=0,
    )
    resolution = resolve_replay_boundary(observation)

    replay = apply_replay_boundary(rounds, observation, resolution)

    assert first.result is not None
    assert first.result.type == "chombo"
    assert replay.attempt_id == "1z1-0@1"
    assert replay.events == []
    assert replay.scores_at_start == (25000, 25000, 25000, 25000)
    assert replay.kyotaku_at_start == 0


def test_apply_boundary_rejects_non_chombo_finished_attempt() -> None:
    rounds = RoundAttempts(round_id="1z1-0", dealer=0, honba=0)
    first = rounds.start(
        scores_at_start=(25000, 25000, 25000, 25000), kyotaku_at_start=0
    )
    first.finish(RoundResult("agari"))
    observation = _observation(adjudication=_signal(True))
    resolution = resolve_replay_boundary(observation)

    with pytest.raises(ValueError, match="only a chombo"):
        apply_replay_boundary(rounds, observation, resolution)
