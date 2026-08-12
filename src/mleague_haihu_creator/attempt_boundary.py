from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from .review import ReviewItem
from .round_state import RoundAttempts, RoundResult


BoundaryStatus = Literal["confirmed", "inferred", "needs_review"]


@dataclass(frozen=True)
class BoundarySignal:
    value: bool
    confidence: float
    direct: bool = True
    evidence_ref: str | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("signal confidence must be between 0 and 1")


@dataclass(frozen=True)
class ReplayBoundaryObservation:
    observation_ref: str
    previous_round_id: str
    current_round_id: str
    previous_dealer: int
    current_dealer: int
    previous_honba: int
    current_honba: int
    adjudication_chombo: BoundarySignal
    fresh_four_player_deal: BoundarySignal
    rivers_and_melds_cleared: BoundarySignal
    live_play_resumed: BoundarySignal
    tile_back_color_changed: BoundarySignal
    scores_at_restart: tuple[int, int, int, int] | None
    kyotaku_at_restart: int | None

    def __post_init__(self) -> None:
        if not self.observation_ref:
            raise ValueError("observation_ref must not be empty")
        if self.previous_dealer not in range(4) or self.current_dealer not in range(4):
            raise ValueError("dealer must be a player slot from 0 to 3")
        if self.previous_honba < 0 or self.current_honba < 0:
            raise ValueError("honba must be non-negative")
        if self.kyotaku_at_restart is not None and self.kyotaku_at_restart < 0:
            raise ValueError("kyotaku must be non-negative")


@dataclass(frozen=True)
class ReplayBoundaryResolution:
    status: BoundaryStatus
    is_replay_start: bool
    reasons: tuple[str, ...]
    evidence_refs: tuple[str, ...]
    review_item: ReviewItem | None = None


def _positive(signal: BoundarySignal, threshold: float) -> bool:
    return signal.value and signal.confidence >= threshold


def resolve_replay_boundary(
    observation: ReplayBoundaryObservation,
    *,
    minimum_confidence: float = 0.80,
) -> ReplayBoundaryResolution:
    if not 0.0 <= minimum_confidence <= 1.0:
        raise ValueError("minimum_confidence must be between 0 and 1")
    same_identity = (
        observation.previous_round_id == observation.current_round_id
        and observation.previous_dealer == observation.current_dealer
        and observation.previous_honba == observation.current_honba
    )
    adjudication = _positive(observation.adjudication_chombo, minimum_confidence)
    fresh_deal = _positive(observation.fresh_four_player_deal, minimum_confidence)
    cleared = _positive(observation.rivers_and_melds_cleared, minimum_confidence)
    live_resumed = _positive(observation.live_play_resumed, minimum_confidence)
    color_changed = _positive(
        observation.tile_back_color_changed, minimum_confidence
    )
    restart_values_observed = (
        observation.scores_at_restart is not None
        and observation.kyotaku_at_restart is not None
    )
    reasons = (
        f"sameRoundIdentity={same_identity}",
        f"adjudicationChombo={adjudication}",
        f"freshFourPlayerDeal={fresh_deal}",
        f"riversAndMeldsCleared={cleared}",
        f"livePlayResumed={live_resumed}",
        f"tileBackColorChanged={color_changed}",
        f"restartScoresAndKyotakuObserved={restart_values_observed}",
    )
    evidence_refs = tuple(
        signal.evidence_ref
        for signal in (
            observation.adjudication_chombo,
            observation.fresh_four_player_deal,
            observation.rivers_and_melds_cleared,
            observation.live_play_resumed,
            observation.tile_back_color_changed,
        )
        if signal.evidence_ref is not None
    )

    # A normal next round is not a replay candidate.  Returning confirmed false
    # prevents ordinary round progression from filling the review queue.
    if not same_identity:
        return ReplayBoundaryResolution(
            status="confirmed",
            is_replay_start=False,
            reasons=reasons,
            evidence_refs=evidence_refs,
        )

    reset_confirmed = fresh_deal and cleared and live_resumed
    corroborated = adjudication or color_changed
    complete = reset_confirmed and corroborated and restart_values_observed
    if complete:
        required_signals = [
            observation.fresh_four_player_deal,
            observation.rivers_and_melds_cleared,
            observation.live_play_resumed,
            (
                observation.adjudication_chombo
                if adjudication
                else observation.tile_back_color_changed
            ),
        ]
        status: BoundaryStatus = (
            "confirmed" if all(signal.direct for signal in required_signals) else "inferred"
        )
        return ReplayBoundaryResolution(
            status=status,
            is_replay_start=True,
            reasons=reasons,
            evidence_refs=evidence_refs,
        )

    review = ReviewItem(
        review_id=f"review-{observation.observation_ref}-replay-boundary",
        target_ref=observation.observation_ref,
        reason_code="ambiguous_chombo_replay_boundary",
        question="同一局の再出現はチョンボ後の再競技開始ですか",
        checklist=(
            "審判裁定またはチョンボの放送テロップを確認する",
            "4人の配牌、河、副露および牌山が初期化されたか確認する",
            "牌背色が別セットへ切り替わったか確認する",
            "短いリプレイではなく、その後も通常手番が継続するか確認する",
            "再開時点の4人の点数と供託を確認する",
        ),
        candidates=(
            {"isReplayStart": True, "reasons": list(reasons)},
            {"isReplayStart": False, "reasons": ["replay_or_overlay"]},
        ),
        images=(),
    )
    return ReplayBoundaryResolution(
        status="needs_review",
        is_replay_start=False,
        reasons=reasons,
        evidence_refs=evidence_refs,
        review_item=review,
    )


def apply_replay_boundary(
    rounds: RoundAttempts,
    observation: ReplayBoundaryObservation,
    resolution: ReplayBoundaryResolution,
):
    if resolution.status == "needs_review" or not resolution.is_replay_start:
        raise ValueError("cannot start a replay from an unresolved boundary")
    if observation.current_round_id != rounds.round_id:
        raise ValueError("boundary round_id does not match round attempts")
    current = rounds.current
    if current.status == "active":
        current.finish(
            RoundResult("chombo", evidence_refs=resolution.evidence_refs)
        )
    elif current.result is None or current.result.type != "chombo":
        raise ValueError("only a chombo attempt can be followed by replay")
    assert observation.scores_at_restart is not None
    assert observation.kyotaku_at_restart is not None
    return rounds.start(
        scores_at_start=observation.scores_at_restart,
        kyotaku_at_start=observation.kyotaku_at_restart,
    )
