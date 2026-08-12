from __future__ import annotations

import pytest

from mleague_haihu_creator.result_observation import (
    RoundResultObservation,
    ScoredValue,
    finish_round_attempt,
    resolve_round_result,
)
from mleague_haihu_creator.round_state import RoundAttempt


def _attempt() -> RoundAttempt:
    return RoundAttempt(
        round_id="1z1-0",
        attempt_index=0,
        dealer=0,
        honba=0,
        kyotaku_at_start=0,
        scores_at_start=(25000, 25000, 25000, 25000),
    )


def test_confirmed_tsumo_is_cross_checked_and_finishes_attempt() -> None:
    observation = RoundResultObservation(
        observation_ref="result-001",
        result_types=(ScoredValue("agari", 0.98),),
        winners=(ScoredValue(2, 0.95),),
        is_tsumo=(ScoredValue(True, 0.96),),
        score_deltas=(ScoredValue((-1000, -500, 2000, -500), 0.94),),
        scores_after=(ScoredValue((24000, 24500, 27000, 24500), 0.91),),
        detail_texts=(ScoredValue("ツモ", 0.90),),
        evidence_refs=("frame-100", "frame-110"),
    )

    resolution = resolve_round_result(
        observation,
        scores_before=(25000, 25000, 25000, 25000),
    )

    assert resolution.status == "confirmed"
    assert resolution.winner == 2
    assert resolution.target == 2
    assert resolution.review_item is None
    attempt = _attempt()
    finish_round_attempt(attempt, resolution)
    assert attempt.result is not None
    assert attempt.result.type == "agari"
    assert attempt.result.evidence_refs == ("frame-100", "frame-110")


def test_ron_uses_discarder_as_target() -> None:
    observation = RoundResultObservation(
        observation_ref="result-ron",
        result_types=(ScoredValue("agari", 0.99),),
        winners=(ScoredValue(2, 0.95),),
        discarders=(ScoredValue(1, 0.94),),
        is_tsumo=(ScoredValue(False, 0.96),),
        score_deltas=(ScoredValue((0, -8000, 8000, 0), 0.93),),
    )

    resolution = resolve_round_result(observation)

    assert resolution.status == "confirmed"
    assert resolution.target == 1


def test_close_winner_candidates_require_review() -> None:
    observation = RoundResultObservation(
        observation_ref="result-ambiguous",
        result_types=(ScoredValue("agari", 0.99),),
        winners=(ScoredValue(0, 0.80), ScoredValue(1, 0.75)),
        is_tsumo=(ScoredValue(True, 0.90),),
        score_deltas=(ScoredValue((3000, -1000, -1000, -1000), 0.90),),
    )

    resolution = resolve_round_result(observation)

    assert resolution.status == "needs_review"
    assert resolution.review_item is not None
    assert resolution.review_item.reason_code == "ambiguous_round_result"
    with pytest.raises(ValueError, match="unresolved result"):
        finish_round_attempt(_attempt(), resolution)


def test_score_mismatch_requires_review() -> None:
    observation = RoundResultObservation(
        observation_ref="result-mismatch",
        result_types=(ScoredValue("exhaustive_draw", 0.99),),
        score_deltas=(ScoredValue((1500, -1500, 1500, -1500), 0.95),),
        scores_after=(ScoredValue((26500, 23500, 26000, 24000), 0.95),),
    )

    resolution = resolve_round_result(
        observation,
        scores_before=(25000, 25000, 25000, 25000),
    )

    assert resolution.status == "needs_review"
    assert resolution.review_item is not None
    assert resolution.review_item.reason_code == "round_result_inconsistent"


def test_exhaustive_draw_does_not_require_winner() -> None:
    observation = RoundResultObservation(
        observation_ref="result-draw",
        result_types=(ScoredValue("exhaustive_draw", 0.95),),
        score_deltas=(ScoredValue((1500, -1500, 1500, -1500), 0.95),),
    )

    resolution = resolve_round_result(observation)

    assert resolution.status == "confirmed"
    assert resolution.winner is None
    assert resolution.target is None


def test_chombo_can_finish_without_a_table_score_delta() -> None:
    observation = RoundResultObservation(
        observation_ref="result-chombo",
        result_types=(ScoredValue("chombo", 0.95),),
        evidence_refs=("frame-chombo",),
    )

    resolution = resolve_round_result(observation)

    assert resolution.status == "confirmed"
    assert resolution.score_delta is None
    attempt = _attempt()
    finish_round_attempt(attempt, resolution)
    assert attempt.result is not None
    assert attempt.result.type == "chombo"


def test_indirect_required_candidate_produces_inferred_result() -> None:
    observation = RoundResultObservation(
        observation_ref="result-inferred",
        result_types=(ScoredValue("exhaustive_draw", 0.95, direct=False),),
        score_deltas=(ScoredValue((0, 0, 0, 0), 0.95),),
    )

    assert resolve_round_result(observation).status == "inferred"


def test_ambiguous_optional_text_does_not_block_core_result() -> None:
    observation = RoundResultObservation(
        observation_ref="result-optional",
        result_types=(ScoredValue("exhaustive_draw", 0.95),),
        score_deltas=(ScoredValue((0, 0, 0, 0), 0.95),),
        detail_texts=(ScoredValue("候補A", 0.60), ScoredValue("候補B", 0.59)),
    )

    resolution = resolve_round_result(observation)

    assert resolution.status == "confirmed"
    assert resolution.detail_text is None
