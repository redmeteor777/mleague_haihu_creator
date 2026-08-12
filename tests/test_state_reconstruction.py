from __future__ import annotations

import pytest

from mleague_haihu_creator.state_reconstruction import (
    CallSequenceEvidence,
    LastDiscard,
    apply_transition_proposal,
    propose_normal_transition,
    propose_observation_transitions,
)
from mleague_haihu_creator.liability import LiabilityTracker, MeldEvent
from mleague_haihu_creator.turn_tracking import TurnAction, TurnTracker


def _call_evidence(
    kind: str, *, actor: int, target: int, tile: int, meld_tiles: tuple[int, ...]
) -> CallSequenceEvidence:
    return CallSequenceEvidence(
        evidence_ref="exposure-1",
        actor=actor,
        target=target,
        target_discard_tile=tile,
        target_discard_at=1.0,
        exposed_at=1.5,
        caller_discard_at=2.0,
        kind_candidates=(kind,),  # type: ignore[arg-type]
        meld_tiles=meld_tiles,
    )


def test_normal_stable_snapshots_become_draw_and_discard() -> None:
    proposal = propose_normal_transition(
        player=2,
        before=[11, 12, 13, 14, 15],
        after=[11, 12, 13, 14, 19],
    )
    assert proposal is not None
    assert [(value.type, value.tile) for value in proposal.actions] == [
        ("draw", 19),
        ("discard", 15),
    ]


def test_unchanged_hand_does_not_invent_tsumogiri_tile() -> None:
    proposal = propose_normal_transition(
        player=0,
        before=[11, 12, 13],
        after=[11, 12, 13],
    )
    assert proposal is not None
    assert proposal.actions == ()
    assert proposal.status == "needs_review"


def test_pon_owner_is_identified_by_pair_consumption() -> None:
    p0 = [46, 46, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22]
    p2 = [31, 32, 33, 34, 35, 36, 37, 38, 39, 41, 42, 43, 44]
    observed = [12, 13, 14, 15, 16, 17, 18, 19, 21, 22]
    proposals = propose_observation_transitions(
        observed,
        {0: p0, 2: p2},
        subject_candidates=(0, 2),
        legal_turn_players=(2,),
        last_discard=LastDiscard(actor=1, tile=46),
        call_sequence_evidence=(
            _call_evidence("pon", actor=0, target=1, tile=46, meld_tiles=(46, 46, 46)),
        ),
    )
    pon = [value for value in proposals if value.actions and value.actions[0].type == "pon"]
    assert len(pon) == 1
    assert pon[0].player == 0
    assert pon[0].actions[0].consumed == (46, 46)
    assert pon[0].actions[1].type == "discard"
    assert pon[0].actions[1].tile == 11


def test_chi_requires_next_player_and_legal_sequence_pair() -> None:
    before = [35, 36, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22]
    after = [12, 13, 14, 15, 16, 17, 18, 19, 21, 22]
    proposals = propose_observation_transitions(
        after,
        {2: before, 3: before},
        subject_candidates=(2, 3),
        last_discard=LastDiscard(actor=1, tile=37),
        call_sequence_evidence=(
            _call_evidence("chi", actor=2, target=1, tile=37, meld_tiles=(35, 36, 37)),
        ),
    )
    chi = [value for value in proposals if value.actions and value.actions[0].type == "chi"]
    assert len(chi) == 1
    assert chi[0].player == 2
    assert chi[0].actions[0].consumed == (35, 36)


def test_call_compatible_hand_delta_without_exposure_evidence_is_rejected() -> None:
    before = [46, 46, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22]
    after = [12, 13, 14, 15, 16, 17, 18, 19, 21, 22]

    proposals = propose_observation_transitions(
        after,
        {0: before},
        subject_candidates=(0,),
        legal_turn_players=(),
        last_discard=LastDiscard(actor=1, tile=46),
    )

    assert proposals == []


def test_call_sequence_evidence_rejects_wrong_event_order() -> None:
    with pytest.raises(ValueError, match="discard < exposure < caller discard"):
        CallSequenceEvidence(
            evidence_ref="wrong-order",
            actor=0,
            target=1,
            target_discard_tile=46,
            target_discard_at=1.0,
            exposed_at=2.0,
            caller_discard_at=1.5,
            kind_candidates=("pon",),
            meld_tiles=(46, 46, 46),
        )


def test_subject_candidates_are_a_prefilter_not_an_identity_decision() -> None:
    proposals = propose_observation_transitions(
        [11, 12, 13, 14, 19],
        {
            0: [11, 12, 13, 14, 15],
            1: [11, 12, 13, 14, 16],
        },
        subject_candidates=(1,),
    )
    assert {value.player for value in proposals} == {1}


def test_transition_application_is_atomic_and_advances_cloned_rule_state() -> None:
    proposal = propose_normal_transition(
        player=0,
        before=[11, 12, 13, 14, 15],
        after=[11, 12, 13, 14, 19],
    )
    assert proposal is not None
    source_turn = TurnTracker(dealer=0)
    source_liability = LiabilityTracker()
    applied = apply_transition_proposal(
        proposal,
        turn_tracker=source_turn,
        liability_tracker=source_liability,
        observation_ref="obs-1",
    )
    assert applied is not None
    assert source_turn.phase == "wait_draw"
    assert source_turn.actions == []
    assert applied.turn_tracker.phase == "wait_call"
    assert [value.kind for value in applied.turn_tracker.actions] == ["draw", "discard"]


def test_illegal_transition_prunes_branch_without_mutating_parent() -> None:
    proposal = propose_normal_transition(
        player=1,
        before=[11, 12, 13],
        after=[11, 12, 19],
    )
    assert proposal is not None
    source_turn = TurnTracker(dealer=0)
    applied = apply_transition_proposal(
        proposal,
        turn_tracker=source_turn,
        liability_tracker=LiabilityTracker(),
        observation_ref="obs-illegal",
    )
    assert applied is None
    assert source_turn.phase == "wait_draw"
    assert source_turn.actions == []


def test_pon_application_updates_liability_candidates() -> None:
    before = [47, 47, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22]
    after = [12, 13, 14, 15, 16, 17, 18, 19, 21, 22]
    proposals = propose_observation_transitions(
        after,
        {0: before},
        subject_candidates=(0,),
        legal_turn_players=(),
        last_discard=LastDiscard(actor=1, tile=47),
        call_sequence_evidence=(
            _call_evidence("pon", actor=0, target=1, tile=47, meld_tiles=(47, 47, 47)),
        ),
    )
    proposal = next(value for value in proposals if value.actions[0].type == "pon")

    turn = TurnTracker(dealer=1)
    turn.apply(TurnAction("draw", 1, 31))
    turn.apply(TurnAction("discard", 1, 47))
    liability = LiabilityTracker()
    liability.record(MeldEvent("prior-1", "ankan", 0, 45))
    liability.record(MeldEvent("prior-2", "pon", 0, 46, target=2))

    applied = apply_transition_proposal(
        proposal,
        turn_tracker=turn,
        liability_tracker=liability,
        observation_ref="obs-pao",
    )
    assert applied is not None
    assert {value.kind for value in applied.liability_candidates} == {"daisangen"}
    assert applied.liability_candidates[0].liable_player == 1
    assert liability.candidates == []
