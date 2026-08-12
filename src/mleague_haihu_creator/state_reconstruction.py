from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Iterable, Literal, Mapping

from .hand_continuity import (
    HandTransitionAssessment,
    assess_call_transition,
    assess_normal_transition,
)
from .liability import LiabilityCandidate, LiabilityTracker, MeldEvent
from .turn_tracking import IllegalTurnTransition, TurnAction, TurnTracker


ActionType = Literal["draw", "discard", "chi", "pon", "daiminkan"]
CallType = Literal["chi", "pon", "daiminkan"]


@dataclass(frozen=True)
class LastDiscard:
    actor: int
    tile: int


@dataclass(frozen=True)
class CallSequenceEvidence:
    evidence_ref: str
    actor: int
    target: int
    target_discard_tile: int
    target_discard_at: float
    exposed_at: float
    caller_discard_at: float
    kind_candidates: tuple[CallType, ...]
    meld_tiles: tuple[int, ...]
    direct: bool = True

    def __post_init__(self) -> None:
        if not self.evidence_ref:
            raise ValueError("call sequence evidence_ref must not be empty")
        if self.actor not in range(4) or self.target not in range(4):
            raise ValueError("call sequence players must be slots from 0 to 3")
        if self.actor == self.target:
            raise ValueError("a player cannot call their own discard")
        if not self.target_discard_at < self.exposed_at < self.caller_discard_at:
            raise ValueError("call evidence must be ordered discard < exposure < caller discard")
        if not self.kind_candidates:
            raise ValueError("call evidence requires a kind candidate")

    def supports(self, kind: CallType, player: int, discard: LastDiscard) -> bool:
        if (
            kind not in self.kind_candidates
            or self.actor != player
            or self.target != discard.actor
            or self.target_discard_tile != discard.tile
        ):
            return False
        normalized = tuple(sorted({51: 15, 52: 25, 53: 35}.get(tile, tile) for tile in self.meld_tiles))
        called = {51: 15, 52: 25, 53: 35}.get(discard.tile, discard.tile)
        if kind == "chi":
            return (
                len(normalized) == 3
                and called in normalized
                and normalized[0] // 10 == normalized[2] // 10
                and normalized[2] - normalized[0] == 2
                and len(set(normalized)) == 3
            )
        expected = 3 if kind == "pon" else 4
        return len(normalized) == expected and set(normalized) == {called}


@dataclass(frozen=True)
class ProposedAction:
    type: ActionType
    actor: int
    tile: int | None = None
    target: int | None = None
    consumed: tuple[int, ...] = ()


@dataclass(frozen=True)
class TransitionProposal:
    player: int
    actions: tuple[ProposedAction, ...]
    assessment: HandTransitionAssessment
    status: str
    cost: float
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class AppliedTransition:
    proposal: TransitionProposal
    turn_tracker: TurnTracker
    liability_tracker: LiabilityTracker
    liability_candidates: tuple[LiabilityCandidate, ...]


def _normal_actions(
    player: int,
    before: tuple[int, ...],
    after: tuple[int, ...],
    assessment: HandTransitionAssessment,
) -> tuple[ProposedAction, ...]:
    size_change = len(after) - len(before)
    if size_change == 1 and len(assessment.added) == 1:
        return (ProposedAction("draw", player, assessment.added[0]),)
    if size_change == -1 and len(assessment.removed) == 1:
        return (ProposedAction("discard", player, assessment.removed[0]),)
    if size_change == 0 and assessment.added and assessment.removed:
        return (
            ProposedAction("draw", player, assessment.added[0]),
            ProposedAction("discard", player, assessment.removed[0]),
        )
    # An unchanged stable hand is compatible with no new action or with a
    # tsumogiri whose tile never entered the standing row.  Keep it ambiguous.
    return ()


def propose_normal_transition(
    *,
    player: int,
    before: Iterable[int],
    after: Iterable[int],
) -> TransitionProposal | None:
    before_tiles = tuple(before)
    after_tiles = tuple(after)
    assessment = assess_normal_transition(before_tiles, after_tiles)
    if not assessment.legal:
        return None
    actions = _normal_actions(player, before_tiles, after_tiles, assessment)
    ambiguous_unchanged = not actions and before_tiles == after_tiles
    return TransitionProposal(
        player=player,
        actions=actions,
        assessment=assessment,
        status="needs_review" if ambiguous_unchanged else "inferred",
        cost=float(assessment.cost + (1 if ambiguous_unchanged else 0)),
        reasons=(
            assessment.reason,
            (
                "unchanged hand may be no action or an unseen tsumogiri"
                if ambiguous_unchanged
                else "draw/discard follows the one-tile multiset delta"
            ),
        ),
    )


def _call_actions(
    player: int,
    kind: Literal["chi", "pon", "daiminkan"],
    discard: LastDiscard,
    assessment: HandTransitionAssessment,
) -> tuple[ProposedAction, ...]:
    actions = [
        ProposedAction(
            kind,
            player,
            discard.tile,
            target=discard.actor,
            consumed=assessment.consumed,
        )
    ]
    if kind == "daiminkan" and assessment.added:
        actions.append(ProposedAction("draw", player, assessment.added[0]))
    if assessment.discard_candidates:
        actions.append(
            ProposedAction("discard", player, assessment.discard_candidates[0])
        )
    return tuple(actions)


def propose_call_transitions(
    *,
    player: int,
    before: Iterable[int],
    after: Iterable[int],
    last_discard: LastDiscard,
    sequence_evidence: Iterable[CallSequenceEvidence] = (),
) -> list[TransitionProposal]:
    if player == last_discard.actor:
        return []
    results: list[TransitionProposal] = []
    evidence_values = tuple(sequence_evidence)
    for kind in ("chi", "pon", "daiminkan"):
        if kind == "chi" and player != (last_discard.actor + 1) % 4:
            continue
        matching_evidence = tuple(
            value
            for value in evidence_values
            if value.supports(kind, player, last_discard)
        )
        if not matching_evidence:
            continue
        assessments = assess_call_transition(
            before,
            after,
            kind=kind,
            called_tile=last_discard.tile,
        )
        for assessment in assessments:
            results.append(
                TransitionProposal(
                    player=player,
                    actions=_call_actions(player, kind, last_discard, assessment),
                    assessment=assessment,
                    status="inferred",
                    cost=float(assessment.cost),
                    reasons=(
                        assessment.reason,
                        f"call target is P{last_discard.actor}'s latest discard",
                        (
                            "chi caller is the next player"
                            if kind == "chi"
                            else "caller is different from the discarder"
                        ),
                        "call exposure precedes caller discard: "
                        + matching_evidence[0].evidence_ref,
                    ),
                )
            )
    return results


def propose_observation_transitions(
    observed_hand: Iterable[int],
    previous_hands: Mapping[int, Iterable[int]],
    *,
    subject_candidates: Iterable[int] = range(4),
    legal_turn_players: Iterable[int] = range(4),
    last_discard: LastDiscard | None = None,
    call_sequence_evidence: Iterable[CallSequenceEvidence] = (),
) -> list[TransitionProposal]:
    """Generate all legal owner/action hypotheses for one hand observation."""
    subjects = set(subject_candidates)
    legal_turns = set(legal_turn_players)
    players = subjects & set(previous_hands)
    proposals: list[TransitionProposal] = []
    for player in players:
        before = previous_hands[player]
        if player in legal_turns:
            normal = propose_normal_transition(
                player=player, before=before, after=observed_hand
            )
            if normal is not None:
                proposals.append(normal)
        if last_discard is not None:
            proposals.extend(
                propose_call_transitions(
                    player=player,
                    before=before,
                    after=observed_hand,
                    last_discard=last_discard,
                    sequence_evidence=call_sequence_evidence,
                )
            )
    return sorted(
        proposals,
        key=lambda value: (
            value.cost,
            value.status == "needs_review",
            value.player,
            tuple(action.type for action in value.actions),
        ),
    )


def apply_transition_proposal(
    proposal: TransitionProposal,
    *,
    turn_tracker: TurnTracker,
    liability_tracker: LiabilityTracker,
    observation_ref: str,
) -> AppliedTransition | None:
    """Apply a proposal to cloned rule state, leaving the source branch intact.

    Beam-search expansion calls this once per proposal.  An illegal action or
    liability-state contradiction prunes only that branch and never partially
    mutates the parent hypothesis.
    """
    if not observation_ref:
        raise ValueError("observation_ref must not be empty")
    next_turn = deepcopy(turn_tracker)
    next_liability = deepcopy(liability_tracker)
    created: list[LiabilityCandidate] = []
    try:
        for index, action in enumerate(proposal.actions):
            next_turn.apply(
                TurnAction(
                    kind=action.type,
                    actor=action.actor,
                    tile=action.tile,
                    target=action.target,
                )
            )
            if action.type in {"pon", "daiminkan"}:
                if action.tile is None:
                    return None
                created.extend(
                    next_liability.record(
                        MeldEvent(
                            event_ref=f"{observation_ref}:{index}",
                            kind=action.type,
                            actor=action.actor,
                            tile=action.tile,
                            target=action.target,
                        )
                    )
                )
    except (IllegalTurnTransition, ValueError):
        return None
    return AppliedTransition(
        proposal=proposal,
        turn_tracker=next_turn,
        liability_tracker=next_liability,
        liability_candidates=tuple(created),
    )
