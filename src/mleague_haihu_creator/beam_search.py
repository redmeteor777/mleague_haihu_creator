from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from time import monotonic
from typing import Callable, Iterable

from .liability import LiabilityCandidate, LiabilityTracker
from .review import ReviewItem
from .state_reconstruction import (
    CallSequenceEvidence,
    LastDiscard,
    TransitionProposal,
    apply_transition_proposal,
    propose_observation_transitions,
)
from .turn_tracking import TurnTracker


@dataclass(frozen=True)
class BeamSearchConfig:
    beam_width: int = 64
    maximum_expanded_hypotheses_per_observation: int = 4096
    maximum_reconstruction_seconds_per_round: float = 300.0
    inferred_transition_penalty: float = 0.1
    needs_review_penalty: float = 1.0
    discard_evidence_mismatch_penalty: float = 1.0

    def __post_init__(self) -> None:
        if self.beam_width < 1:
            raise ValueError("beam_width must be positive")
        if self.maximum_expanded_hypotheses_per_observation < 1:
            raise ValueError("maximum expanded hypotheses must be positive")
        if self.maximum_reconstruction_seconds_per_round <= 0:
            raise ValueError("maximum reconstruction seconds must be positive")
        if (
            self.inferred_transition_penalty < 0
            or self.needs_review_penalty < 0
            or self.discard_evidence_mismatch_penalty < 0
        ):
            raise ValueError("penalties must be non-negative")


@dataclass(frozen=True)
class ObservedHandCandidate:
    tiles: tuple[int, ...]
    log_score: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.log_score):
            raise ValueError("hand candidate log_score must be finite")


@dataclass(frozen=True)
class HandObservation:
    observation_ref: str
    hand_candidates: tuple[ObservedHandCandidate, ...]
    subject_log_scores: tuple[tuple[int, float], ...] = ()
    discard_log_scores: tuple[tuple[int, float], ...] = ()
    call_sequence_evidence: tuple[CallSequenceEvidence, ...] = ()

    def __post_init__(self) -> None:
        if not self.observation_ref:
            raise ValueError("observation_ref must not be empty")
        if not self.hand_candidates:
            raise ValueError("at least one hand candidate is required")
        players = [player for player, _ in self.subject_log_scores]
        if len(players) != len(set(players)) or any(player not in range(4) for player in players):
            raise ValueError("subject candidates must contain unique player slots")
        if any(not math.isfinite(score) for _, score in self.subject_log_scores):
            raise ValueError("subject log scores must be finite")
        discard_tiles = [tile for tile, _ in self.discard_log_scores]
        if len(discard_tiles) != len(set(discard_tiles)):
            raise ValueError("discard candidates must contain unique tile codes")
        if any(not math.isfinite(score) for _, score in self.discard_log_scores):
            raise ValueError("discard log scores must be finite")


@dataclass(frozen=True)
class BeamHypothesis:
    path: tuple[str, ...]
    opening_hands: tuple[tuple[int, ...] | None, ...]
    hands: tuple[tuple[int, ...] | None, ...]
    turn_tracker: TurnTracker
    liability_tracker: LiabilityTracker
    physical_counts: tuple[tuple[int, int], ...]
    score: float = 0.0
    proposals: tuple[TransitionProposal, ...] = ()
    liability_candidates: tuple[LiabilityCandidate, ...] = ()
    unresolved_reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if len(self.opening_hands) != 4 or len(self.hands) != 4:
            raise ValueError("opening_hands and hands must contain four player slots")
        if not math.isfinite(self.score):
            raise ValueError("hypothesis score must be finite")


@dataclass(frozen=True)
class BeamStepResult:
    hypotheses: tuple[BeamHypothesis, ...]
    expanded_count: int
    budget_exceeded: bool
    review_item: ReviewItem | None = None


@dataclass(frozen=True)
class _Expansion:
    parent: BeamHypothesis
    hand: ObservedHandCandidate
    proposal: TransitionProposal
    subject_log_score: float
    discard_evidence_log_score: float

    @property
    def estimated_increment(self) -> float:
        return (
            self.hand.log_score
            + self.subject_log_score
            + self.discard_evidence_log_score
            - self.proposal.cost
        )


def _normalized_tile(tile: int) -> int:
    return {51: 15, 52: 25, 53: 35}.get(tile, tile)


def _discard_evidence_score(
    proposal: TransitionProposal,
    observation: HandObservation,
    *,
    mismatch_penalty: float,
) -> float:
    if not observation.discard_log_scores:
        return 0.0
    evidence = {
        _normalized_tile(tile): score
        for tile, score in observation.discard_log_scores
    }
    discarded = [
        _normalized_tile(action.tile)
        for action in proposal.actions
        if action.type == "discard" and action.tile is not None
    ]
    if len(discarded) != 1:
        return min(evidence.values()) - mismatch_penalty
    return evidence.get(discarded[0], min(evidence.values()) - mismatch_penalty)


def initial_hypothesis(
    *,
    dealer: int,
    hands: Iterable[Iterable[int] | None],
    maximum_kans: int = 4,
) -> BeamHypothesis:
    normalized = tuple(None if hand is None else tuple(hand) for hand in hands)
    physical = Counter(
        {51: 15, 52: 25, 53: 35}.get(tile, tile)
        for hand in normalized
        if hand is not None
        for tile in hand
    )
    if any(count > 4 for count in physical.values()):
        raise ValueError("initial hands exceed four physical copies of a tile")
    return BeamHypothesis(
        path=(),
        opening_hands=normalized,
        hands=normalized,
        turn_tracker=TurnTracker(dealer=dealer, maximum_kans=maximum_kans),
        liability_tracker=LiabilityTracker(),
        physical_counts=tuple(sorted(physical.items())),
    )


def _legal_normal_players(tracker: TurnTracker) -> tuple[int, ...]:
    if tracker.phase in {"wait_draw", "wait_discard", "wait_rinshan"}:
        return (tracker.current_actor,)
    if tracker.phase == "wait_call" and tracker.last_discard_actor is not None:
        return ((tracker.last_discard_actor + 1) % 4,)
    return ()


def _last_discard(tracker: TurnTracker) -> LastDiscard | None:
    if tracker.phase != "wait_call":
        return None
    if tracker.last_discard_actor is None or tracker.last_discard_tile is None:
        return None
    return LastDiscard(tracker.last_discard_actor, tracker.last_discard_tile)


def _candidate_expansions(
    hypothesis: BeamHypothesis,
    observation: HandObservation,
    *,
    discard_evidence_mismatch_penalty: float,
) -> list[_Expansion]:
    previous_hands = {
        player: hand
        for player, hand in enumerate(hypothesis.hands)
        if hand is not None
    }
    subject_scores = dict(observation.subject_log_scores)
    subject_candidates = tuple(subject_scores) if subject_scores else tuple(previous_hands)
    expansions: list[_Expansion] = []
    for hand in observation.hand_candidates:
        proposals = propose_observation_transitions(
            hand.tiles,
            previous_hands,
            subject_candidates=subject_candidates,
            legal_turn_players=_legal_normal_players(hypothesis.turn_tracker),
            last_discard=_last_discard(hypothesis.turn_tracker),
            call_sequence_evidence=observation.call_sequence_evidence,
        )
        for proposal in proposals:
            expansions.append(
                _Expansion(
                    parent=hypothesis,
                    hand=hand,
                    proposal=proposal,
                    subject_log_score=subject_scores.get(proposal.player, 0.0),
                    discard_evidence_log_score=_discard_evidence_score(
                        proposal,
                        observation,
                        mismatch_penalty=discard_evidence_mismatch_penalty,
                    ),
                )
            )
    return expansions


def _updated_hands(
    hypothesis: BeamHypothesis,
    player: int,
    tiles: tuple[int, ...],
) -> tuple[tuple[int, ...] | None, ...]:
    values = list(hypothesis.hands)
    values[player] = tiles
    return tuple(values)


def _state_key(hypothesis: BeamHypothesis) -> tuple[object, ...]:
    tracker = hypothesis.turn_tracker
    actions = tuple(
        (action.kind, action.actor, action.tile, action.target)
        for action in tracker.actions
    )
    return (
        hypothesis.hands,
        tracker.phase,
        tracker.current_actor,
        tracker.last_discard_actor,
        tracker.last_discard_tile,
        tracker.kan_count,
        hypothesis.physical_counts,
        tuple(sorted(tracker.agari_forfeit)),
        actions,
    )


def _review_item(
    observation: HandObservation,
    *,
    reason_code: str,
    hypotheses: Iterable[BeamHypothesis],
) -> ReviewItem:
    candidates = tuple(
        {
            "path": list(hypothesis.path),
            "score": hypothesis.score,
            "unresolvedReasons": list(hypothesis.unresolved_reasons),
        }
        for hypothesis in hypotheses
    )
    return ReviewItem(
        review_id=f"review-{observation.observation_ref}-{reason_code}",
        target_ref=observation.observation_ref,
        reason_code=reason_code,
        question="この観測区間の選手・牌・行動順を確認してください",
        checklist=("元フレームを確認する", "前後の手牌・河・手番を確認する"),
        candidates=candidates,
        images=(),
    )


def expand_hand_observation(
    hypotheses: Iterable[BeamHypothesis],
    observation: HandObservation,
    *,
    config: BeamSearchConfig = BeamSearchConfig(),
    round_started_at: float | None = None,
    clock: Callable[[], float] = monotonic,
) -> BeamStepResult:
    parents = tuple(hypotheses)
    if not parents:
        raise ValueError("at least one parent hypothesis is required")
    started = clock() if round_started_at is None else round_started_at
    work = [
        expansion
        for parent in parents
        for expansion in _candidate_expansions(
            parent,
            observation,
            discard_evidence_mismatch_penalty=(
                config.discard_evidence_mismatch_penalty
            ),
        )
    ]
    work.sort(
        key=lambda value: (
            -(value.parent.score + value.estimated_increment),
            value.proposal.status == "needs_review",
            value.proposal.player,
        )
    )

    expanded = 0
    budget_exceeded = False
    children: list[BeamHypothesis] = []
    for item in work:
        if expanded >= config.maximum_expanded_hypotheses_per_observation:
            budget_exceeded = True
            break
        if clock() - started >= config.maximum_reconstruction_seconds_per_round:
            budget_exceeded = True
            break
        expanded += 1
        applied = apply_transition_proposal(
            item.proposal,
            turn_tracker=item.parent.turn_tracker,
            liability_tracker=item.parent.liability_tracker,
            observation_ref=observation.observation_ref,
        )
        if applied is None:
            continue
        physical = Counter(dict(item.parent.physical_counts))
        for action in item.proposal.actions:
            if action.type == "draw" and action.tile is not None:
                physical[{51: 15, 52: 25, 53: 35}.get(action.tile, action.tile)] += 1
        if any(count > 4 for count in physical.values()):
            continue
        penalty = config.inferred_transition_penalty
        unresolved = item.parent.unresolved_reasons
        if item.proposal.status == "needs_review":
            penalty += config.needs_review_penalty
            unresolved += (f"{observation.observation_ref}: {item.proposal.reasons[-1]}",)
        score = (
            item.parent.score
            + item.hand.log_score
            + item.subject_log_score
            + item.discard_evidence_log_score
            - item.proposal.cost
            - penalty
        )
        children.append(
            BeamHypothesis(
                path=item.parent.path + (observation.observation_ref,),
                opening_hands=item.parent.opening_hands,
                hands=_updated_hands(
                    item.parent, item.proposal.player, item.hand.tiles
                ),
                turn_tracker=applied.turn_tracker,
                liability_tracker=applied.liability_tracker,
                physical_counts=tuple(sorted(physical.items())),
                score=score,
                proposals=item.parent.proposals + (item.proposal,),
                liability_candidates=(
                    item.parent.liability_candidates
                    + applied.liability_candidates
                ),
                unresolved_reasons=unresolved,
            )
        )

    deduplicated: dict[tuple[object, ...], BeamHypothesis] = {}
    for child in children:
        key = _state_key(child)
        current = deduplicated.get(key)
        if current is None or child.score > current.score:
            deduplicated[key] = child
    kept = tuple(
        sorted(deduplicated.values(), key=lambda value: value.score, reverse=True)[
            : config.beam_width
        ]
    )

    if budget_exceeded:
        review = _review_item(
            observation,
            reason_code="search_budget_exceeded",
            hypotheses=kept or parents,
        )
    elif not kept:
        review = _review_item(
            observation,
            reason_code="no_legal_hypothesis",
            hypotheses=parents,
        )
    else:
        review = None
    return BeamStepResult(
        hypotheses=kept,
        expanded_count=expanded,
        budget_exceeded=budget_exceeded,
        review_item=review,
    )
