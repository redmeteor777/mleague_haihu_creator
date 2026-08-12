from __future__ import annotations

from mleague_haihu_creator.beam_search import (
    BeamSearchConfig,
    HandObservation,
    ObservedHandCandidate,
    expand_hand_observation,
    initial_hypothesis,
)
from mleague_haihu_creator.state_reconstruction import CallSequenceEvidence
from mleague_haihu_creator.turn_tracking import TurnAction


def _hands() -> tuple[tuple[int, ...], ...]:
    return (
        (11, 12, 13, 14, 15),
        (21, 22, 23, 24, 25),
        (31, 32, 33, 34, 35),
        (41, 42, 43, 44, 45),
    )


def test_observation_expands_and_updates_only_the_legal_players_hand() -> None:
    parent = initial_hypothesis(dealer=0, hands=_hands())
    observation = HandObservation(
        observation_ref="obs-1",
        hand_candidates=(
            ObservedHandCandidate((11, 12, 13, 14, 19), -0.05),
        ),
        subject_log_scores=((0, -0.01), (1, -2.0)),
    )
    result = expand_hand_observation((parent,), observation)
    assert len(result.hypotheses) == 1
    child = result.hypotheses[0]
    assert child.hands[0] == (11, 12, 13, 14, 19)
    assert child.hands[1] == _hands()[1]
    assert [action.kind for action in child.turn_tracker.actions] == ["draw", "discard"]
    assert child.score == -2.16
    assert result.review_item is None


def test_beam_width_keeps_highest_scoring_candidate() -> None:
    parent = initial_hypothesis(dealer=0, hands=_hands())
    observation = HandObservation(
        observation_ref="obs-ranked",
        hand_candidates=(
            ObservedHandCandidate((11, 12, 13, 14, 19), -0.1),
            ObservedHandCandidate((11, 12, 13, 14, 18), -1.0),
        ),
        subject_log_scores=((0, 0.0),),
    )
    result = expand_hand_observation(
        (parent,), observation, config=BeamSearchConfig(beam_width=1)
    )
    assert len(result.hypotheses) == 1
    assert result.hypotheses[0].hands[0] == (11, 12, 13, 14, 19)


def test_river_discard_evidence_reranks_two_legal_hand_transitions() -> None:
    parent = initial_hypothesis(dealer=0, hands=_hands())
    observation = HandObservation(
        observation_ref="obs-river-ranked",
        hand_candidates=(
            # Image-only score prefers discarding 15.
            ObservedHandCandidate((11, 12, 13, 14, 19), 0.0),
            # River evidence observes 14, so this legal transition must win.
            ObservedHandCandidate((11, 12, 13, 15, 19), -0.1),
        ),
        subject_log_scores=((0, 0.0),),
        discard_log_scores=((14, 0.0),),
    )

    result = expand_hand_observation(
        (parent,), observation, config=BeamSearchConfig(beam_width=1)
    )

    assert result.hypotheses[0].hands[0] == (11, 12, 13, 15, 19)
    assert result.hypotheses[0].proposals[-1].actions[-1].tile == 14


def test_realistic_river_top_k_resolves_first_discard_despite_wrong_visual_top1() -> None:
    opening = tuple(sorted((28, 24, 25, 26, 47, 31, 32, 12, 12, 12, 14, 38, 39)))
    parent = initial_hypothesis(dealer=2, hands=((), (), opening, ()))
    observation = HandObservation(
        observation_ref="east1-first-discard",
        hand_candidates=(
            # Image-only hand score narrowly prefers retaining the red dragon.
            ObservedHandCandidate(
                tuple(sorted((12, 12, 14, 16, 24, 25, 26, 28, 31, 32, 38, 39, 47))),
                -3.171808,
            ),
            ObservedHandCandidate(
                tuple(sorted((12, 12, 12, 14, 16, 24, 25, 26, 28, 31, 32, 38, 39))),
                -3.178722,
            ),
        ),
        subject_log_scores=((2, 0.0),),
        # Real river crop: 47 is top-3, while the visual top-1 is wrong.
        discard_log_scores=(
            (14, 0.0),
            (15, -0.049940),
            (47, -0.113391),
            (32, -0.115174),
            (12, -0.321623),
        ),
    )

    result = expand_hand_observation((parent,), observation)

    assert result.hypotheses[0].hands[2] == observation.hand_candidates[1].tiles
    assert result.hypotheses[0].proposals[-1].actions[-1].tile == 47


def test_no_legal_branch_creates_review_item() -> None:
    parent = initial_hypothesis(dealer=0, hands=_hands())
    observation = HandObservation(
        observation_ref="obs-impossible",
        hand_candidates=(
            ObservedHandCandidate((41, 41, 41, 41, 41), 0.0),
        ),
        subject_log_scores=((0, 0.0),),
    )
    result = expand_hand_observation((parent,), observation)
    assert result.hypotheses == ()
    assert result.review_item is not None
    assert result.review_item.reason_code == "no_legal_hypothesis"


def test_fifth_physical_draw_is_pruned_across_all_players() -> None:
    hands = list(_hands())
    hands[1] = (19, 19, 19, 19, 25)
    parent = initial_hypothesis(dealer=0, hands=hands)
    observation = HandObservation(
        observation_ref="obs-fifth-draw",
        hand_candidates=(ObservedHandCandidate((11, 12, 13, 14, 19), 0.0),),
        subject_log_scores=((0, 0.0),),
    )

    result = expand_hand_observation((parent,), observation)

    assert result.hypotheses == ()
    assert result.review_item is not None


def test_expansion_budget_stops_search_and_requires_review() -> None:
    parent = initial_hypothesis(dealer=0, hands=_hands())
    observation = HandObservation(
        observation_ref="obs-budget",
        hand_candidates=(
            ObservedHandCandidate((11, 12, 13, 14, 19), -0.1),
            ObservedHandCandidate((11, 12, 13, 14, 18), -0.2),
        ),
        subject_log_scores=((0, 0.0),),
    )
    result = expand_hand_observation(
        (parent,),
        observation,
        config=BeamSearchConfig(
            maximum_expanded_hypotheses_per_observation=1
        ),
    )
    assert result.expanded_count == 1
    assert result.budget_exceeded is True
    assert result.review_item is not None
    assert result.review_item.reason_code == "search_budget_exceeded"


def test_call_branch_interrupts_turn_order() -> None:
    hands = list(_hands())
    hands[0] = (46, 46, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22)
    parent = initial_hypothesis(dealer=1, hands=hands)
    parent.turn_tracker.apply(TurnAction("draw", 1, 31))
    parent.turn_tracker.apply(TurnAction("discard", 1, 46))
    observation = HandObservation(
        observation_ref="obs-pon",
        hand_candidates=(
            ObservedHandCandidate((12, 13, 14, 15, 16, 17, 18, 19, 21, 22), 0.0),
        ),
        subject_log_scores=((0, 0.0),),
        call_sequence_evidence=(
            CallSequenceEvidence(
                evidence_ref="exposure-pon",
                actor=0,
                target=1,
                target_discard_tile=46,
                target_discard_at=1.0,
                exposed_at=1.5,
                caller_discard_at=2.0,
                kind_candidates=("pon",),
                meld_tiles=(46, 46, 46),
            ),
        ),
    )
    result = expand_hand_observation((parent,), observation)
    pon = [
        hypothesis
        for hypothesis in result.hypotheses
        if hypothesis.proposals[-1].actions
        and hypothesis.proposals[-1].actions[0].type == "pon"
    ]
    assert len(pon) == 1
    assert pon[0].turn_tracker.current_actor == 0
    assert pon[0].turn_tracker.phase == "wait_call"


def test_hand_count_drop_without_exposure_evidence_does_not_create_call() -> None:
    hands = list(_hands())
    hands[0] = (46, 46, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22)
    parent = initial_hypothesis(dealer=1, hands=hands)
    parent.turn_tracker.apply(TurnAction("draw", 1, 31))
    parent.turn_tracker.apply(TurnAction("discard", 1, 46))
    observation = HandObservation(
        observation_ref="obs-count-drop-only",
        hand_candidates=(
            ObservedHandCandidate((12, 13, 14, 15, 16, 17, 18, 19, 21, 22), 0.0),
        ),
        subject_log_scores=((0, 0.0),),
    )

    result = expand_hand_observation((parent,), observation)

    assert result.hypotheses == ()
    assert result.review_item is not None
    assert result.review_item.reason_code == "no_legal_hypothesis"


def test_round_time_budget_is_reported_without_mutating_parent() -> None:
    parent = initial_hypothesis(dealer=0, hands=_hands())
    observation = HandObservation(
        observation_ref="obs-time",
        hand_candidates=(
            ObservedHandCandidate((11, 12, 13, 14, 19), 0.0),
        ),
        subject_log_scores=((0, 0.0),),
    )
    result = expand_hand_observation(
        (parent,),
        observation,
        config=BeamSearchConfig(maximum_reconstruction_seconds_per_round=1.0),
        round_started_at=0.0,
        clock=lambda: 2.0,
    )
    assert result.hypotheses == ()
    assert result.budget_exceeded is True
    assert result.review_item is not None
    assert parent.turn_tracker.actions == []
