from __future__ import annotations

import json
from datetime import date

import pytest

from mleague_haihu_creator.game_export import (
    ExportGame,
    ExportPlayer,
    ExportRound,
    build_compatible_game,
    build_evidence_sidecar,
    write_game_exports,
)
from mleague_haihu_creator.raw_encoding import RawAction, RawRoundInput
from mleague_haihu_creator.result_observation import ResolvedRoundResult
from mleague_haihu_creator.review import ReviewItem
from mleague_haihu_creator.round_state import PointPenalty, RoundAttempts, RoundResult


HANDS = tuple((11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 24) for _ in range(4))
PLAYERS = (
    ExportPlayer("P0", "T0", 10.0, 1),
    ExportPlayer("P1", "T1", 5.0, 2),
    ExportPlayer("P2", "T2", -5.0, 3),
    ExportPlayer("P3", "T3", -10.0, 4),
)


def _raw_round(round_id: str, *, dealer: int, winner: int) -> RawRoundInput:
    discarder = dealer
    result = ResolvedRoundResult(
        status="confirmed",
        result_type="agari",
        winner=winner,
        target=discarder,
        score_delta=tuple(8000 if player == winner else -8000 if player == discarder else 0 for player in range(4)),  # type: ignore[arg-type]
        scores_after=None,
        detail_text="ロン",
        reasons=(),
        evidence_refs=(f"result-{round_id}",),
    )
    return RawRoundInput(
        round_id=round_id,
        kyotaku=0,
        scores=(25000, 25000, 25000, 25000),
        dora_indicators=(41,),
        ura_indicators=(),
        initial_hands=HANDS,  # type: ignore[arg-type]
        actions=(
            RawAction("draw", dealer, 15),
            RawAction("discard", dealer, 15),
        ),
        result=result,
    )


def _game(*rounds: ExportRound) -> ExportGame:
    return ExportGame(
        game_id="ML_S022_20250925_07_01",
        game_date=date(2025, 9, 25),
        title="Mリーグ",
        players=PLAYERS,
        rounds=tuple(rounds),
    )


def test_compatible_game_has_exact_top_level_shape_and_numeric_round_order() -> None:
    later = ExportRound(_raw_round("1z1-10", dealer=0, winner=1), "1z1-10@0", "confirmed")
    earlier = ExportRound(_raw_round("1z1-6", dealer=0, winner=1), "1z1-6@0", "inferred")

    output = build_compatible_game(_game(later, earlier))

    assert list(output) == ["gameId", "date", "players", "rounds"]
    assert output["date"] == "2025-09-25"
    assert [value["roundId"] for value in output["rounds"]] == ["1z1-6", "1z1-10"]  # type: ignore[index]
    assert output["rounds"][0]["round"] == "東1局6本場"  # type: ignore[index]


def test_duplicate_round_and_open_review_close_output_gate() -> None:
    round_value = ExportRound(_raw_round("1z1-0", dealer=0, winner=1), "1z1-0@0", "confirmed")
    with pytest.raises(ValueError, match="duplicate exported round_id"):
        build_compatible_game(_game(round_value, round_value))

    review = ReviewItem(
        review_id="review-1",
        target_ref="1z1-0",
        reason_code="ambiguous_tile",
        question="牌を確認してください",
        checklist=(),
        candidates=(),
        images=(),
    )
    with pytest.raises(ValueError, match="blocked by open reviews"):
        build_compatible_game(_game(round_value), review_items=(review,))


def test_player_points_must_sum_to_zero() -> None:
    invalid = list(PLAYERS)
    invalid[3] = ExportPlayer("P3", "T3", -9.9, 4)
    with pytest.raises(ValueError, match="sum to zero"):
        ExportGame(
            game_id="g",
            game_date=date(2025, 9, 25),
            title="Mリーグ",
            players=tuple(invalid),  # type: ignore[arg-type]
            rounds=(),
        )


def test_sidecar_marks_chombo_attempt_statistically_ineligible() -> None:
    group = RoundAttempts(round_id="1z1-0", dealer=0, honba=0)
    chombo = group.start(
        scores_at_start=(25000, 25000, 25000, 25000), kyotaku_at_start=0
    )
    chombo.append_event(RawAction("draw", 0, 15))
    chombo.finish(
        RoundResult("chombo", evidence_refs=("chombo-frame",)),
        penalties=(PointPenalty(2, -20.0, "invalid_agari"),),
    )
    replay = group.start(
        scores_at_start=(25000, 25000, 25000, 25000), kyotaku_at_start=0
    )
    replay.finish(RoundResult("agari", evidence_refs=("result-frame",)))

    output = build_evidence_sidecar(
        game_id="g", round_attempts=(group,)
    )

    assert output["roundAttempts"][0]["roundAttemptId"] == "1z1-0@0"  # type: ignore[index]
    assert output["roundAttempts"][0]["statisticsEligible"] is False  # type: ignore[index]
    assert output["roundAttempts"][1]["statisticsEligible"] is True  # type: ignore[index]
    assert output["roundAttempts"][0]["events"][0]["kind"] == "draw"  # type: ignore[index]
    assert output["penalties"][0]["totalPoints"] == -20.0  # type: ignore[index]


def test_write_game_exports_writes_raw_and_evidence_sidecar(tmp_path) -> None:
    raw_round = _raw_round("1z1-0", dealer=0, winner=1)
    exported = ExportRound(raw_round, "1z1-0@0", "confirmed")
    attempts = RoundAttempts(round_id="1z1-0", dealer=0, honba=0)
    attempt = attempts.start(
        scores_at_start=(25000, 25000, 25000, 25000), kyotaku_at_start=0
    )
    attempt.finish(RoundResult("agari"))

    raw_path, evidence_path = write_game_exports(
        _game(exported), output_dir=tmp_path, round_attempts=(attempts,)
    )

    assert raw_path.name == "ML_S022_20250925_07_01.json"
    assert evidence_path.name == "ML_S022_20250925_07_01.evidence.json"
    assert json.loads(raw_path.read_text(encoding="utf-8"))["rounds"][0]["roundId"] == "1z1-0"
    assert json.loads(evidence_path.read_text(encoding="utf-8"))["roundAttempts"][0]["statisticsEligible"] is True


def test_write_gate_requires_the_final_raw_eligible_attempt(tmp_path) -> None:
    raw_round = _raw_round("1z1-0", dealer=0, winner=1)
    attempts = RoundAttempts(round_id="1z1-0", dealer=0, honba=0)
    chombo = attempts.start(
        scores_at_start=(25000, 25000, 25000, 25000), kyotaku_at_start=0
    )
    chombo.finish(RoundResult("chombo"))
    replay = attempts.start(
        scores_at_start=(25000, 25000, 25000, 25000), kyotaku_at_start=0
    )
    replay.finish(RoundResult("agari"))
    wrong_attempt = ExportRound(raw_round, "1z1-0@0", "confirmed")

    with pytest.raises(ValueError, match="final eligible attempt is 1z1-0@1"):
        write_game_exports(
            _game(wrong_attempt), output_dir=tmp_path, round_attempts=(attempts,)
        )
