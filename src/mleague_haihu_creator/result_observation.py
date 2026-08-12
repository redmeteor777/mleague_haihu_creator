from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Generic, Literal, TypeVar

from .review import ReviewItem
from .round_state import RoundAttempt, RoundResult, ResultType


T = TypeVar("T")
ResolutionStatus = Literal["confirmed", "inferred", "needs_review"]
_RESULT_TYPES = frozenset({"agari", "exhaustive_draw", "chombo"})


@dataclass(frozen=True)
class ScoredValue(Generic[T]):
    value: T
    score: float
    direct: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(self.score) or not 0.0 <= self.score <= 1.0:
            raise ValueError("candidate score must be between 0 and 1")


@dataclass(frozen=True)
class RoundResultObservation:
    observation_ref: str
    result_types: tuple[ScoredValue[ResultType], ...]
    winners: tuple[ScoredValue[int], ...] = ()
    discarders: tuple[ScoredValue[int], ...] = ()
    is_tsumo: tuple[ScoredValue[bool], ...] = ()
    score_deltas: tuple[ScoredValue[tuple[int, int, int, int]], ...] = ()
    scores_after: tuple[ScoredValue[tuple[int, int, int, int]], ...] = ()
    detail_texts: tuple[ScoredValue[str], ...] = ()
    evidence_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.observation_ref:
            raise ValueError("observation_ref must not be empty")
        if not self.result_types:
            raise ValueError("at least one result type candidate is required")
        if any(value.value not in _RESULT_TYPES for value in self.result_types):
            raise ValueError("unsupported result type candidate")
        for values in (self.winners, self.discarders):
            if any(value.value not in range(4) for value in values):
                raise ValueError("player candidates must be slots from 0 to 3")


@dataclass(frozen=True)
class ResultResolutionConfig:
    minimum_score: float = 0.7
    minimum_margin: float = 0.15

    def __post_init__(self) -> None:
        if not 0.0 <= self.minimum_score <= 1.0:
            raise ValueError("minimum_score must be between 0 and 1")
        if not 0.0 <= self.minimum_margin <= 1.0:
            raise ValueError("minimum_margin must be between 0 and 1")


@dataclass(frozen=True)
class ResolvedRoundResult:
    status: ResolutionStatus
    result_type: ResultType | None
    winner: int | None
    target: int | None
    score_delta: tuple[int, int, int, int] | None
    scores_after: tuple[int, int, int, int] | None
    detail_text: str | None
    reasons: tuple[str, ...]
    evidence_refs: tuple[str, ...]
    review_item: ReviewItem | None = None


@dataclass(frozen=True)
class _Choice(Generic[T]):
    value: T | None
    direct: bool
    reason: str
    ambiguous: bool


def _choose(
    values: tuple[ScoredValue[T], ...],
    *,
    field: str,
    config: ResultResolutionConfig,
    required: bool,
) -> _Choice[T]:
    if not values:
        return _Choice(
            None,
            False,
            f"{field} is missing" if required else f"{field} is not available",
            required,
        )
    ordered = sorted(values, key=lambda value: value.score, reverse=True)
    best = ordered[0]
    second_score = ordered[1].score if len(ordered) > 1 else 0.0
    margin = best.score - second_score
    ambiguous = best.score < config.minimum_score or margin < config.minimum_margin
    return _Choice(
        best.value,
        best.direct,
        f"{field}: score={best.score:.4f}, margin={margin:.4f}",
        ambiguous,
    )


def _review(
    observation: RoundResultObservation,
    *,
    reason_code: str,
    reasons: tuple[str, ...],
) -> ReviewItem:
    return ReviewItem(
        review_id=f"review-{observation.observation_ref}-{reason_code}",
        target_ref=observation.observation_ref,
        reason_code=reason_code,
        question="局結果、和了者・放銃者、点棒移動を確認してください",
        checklist=("局結果画面を見る", "次局開始点と比較する"),
        candidates=({"reasons": list(reasons)},),
        images=(),
    )


def resolve_round_result(
    observation: RoundResultObservation,
    *,
    scores_before: tuple[int, int, int, int] | None = None,
    config: ResultResolutionConfig = ResultResolutionConfig(),
) -> ResolvedRoundResult:
    result = _choose(
        observation.result_types,
        field="resultType",
        config=config,
        required=True,
    )
    reasons = [result.reason]
    ambiguous = result.ambiguous
    winner: _Choice[int] = _Choice(None, False, "winner is not required", False)
    discarder: _Choice[int] = _Choice(None, False, "discarder is not required", False)
    tsumo: _Choice[bool] = _Choice(None, False, "isTsumo is not required", False)

    if result.value == "agari":
        winner = _choose(
            observation.winners, field="winner", config=config, required=True
        )
        tsumo = _choose(
            observation.is_tsumo, field="isTsumo", config=config, required=True
        )
        reasons.extend((winner.reason, tsumo.reason))
        ambiguous = ambiguous or winner.ambiguous or tsumo.ambiguous
        if tsumo.value is False:
            discarder = _choose(
                observation.discarders,
                field="discarder",
                config=config,
                required=True,
            )
            reasons.append(discarder.reason)
            ambiguous = ambiguous or discarder.ambiguous

    delta = _choose(
        observation.score_deltas,
        field="scoreDelta",
        config=config,
        required=result.value != "chombo",
    )
    after = _choose(
        observation.scores_after,
        field="scoresAfter",
        config=config,
        required=False,
    )
    detail = _choose(
        observation.detail_texts,
        field="detailText",
        config=config,
        required=False,
    )
    reasons.extend((delta.reason, after.reason, detail.reason))
    # scoresAfter と detailText は補助証跡であり、欠落や低信頼だけを理由に
    # 局結果そのものを未確定へ戻さない。確定に必須なのは局種別と点棒差分、
    # 和了時の winner/isTsumo/discarder である。
    ambiguous = ambiguous or delta.ambiguous

    inconsistent = False
    usable_after = after.value if not after.ambiguous else None
    usable_detail = detail.value if not detail.ambiguous else None
    if scores_before is not None and delta.value is not None and usable_after is not None:
        expected = tuple(
            score + change for score, change in zip(scores_before, delta.value)
        )
        if expected != usable_after:
            inconsistent = True
            reasons.append(
                f"scoresBefore + scoreDelta is {expected}, but scoresAfter is {usable_after}"
            )
    if result.value == "agari" and winner.value is not None:
        if tsumo.value is True:
            target = winner.value
        else:
            target = discarder.value
            if target == winner.value:
                inconsistent = True
                reasons.append("ron winner and discarder must differ")
    else:
        target = None

    if ambiguous or inconsistent:
        reason_code = (
            "round_result_inconsistent" if inconsistent else "ambiguous_round_result"
        )
        review = _review(
            observation, reason_code=reason_code, reasons=tuple(reasons)
        )
        return ResolvedRoundResult(
            status="needs_review",
            result_type=result.value,
            winner=winner.value,
            target=target,
            score_delta=delta.value,
            scores_after=usable_after,
            detail_text=usable_detail,
            reasons=tuple(reasons),
            evidence_refs=observation.evidence_refs,
            review_item=review,
        )

    required_choices = [result]
    if result.value != "chombo":
        required_choices.append(delta)
    if result.value == "agari":
        required_choices.extend((winner, tsumo))
        if tsumo.value is False:
            required_choices.append(discarder)
    status: ResolutionStatus = (
        "confirmed" if all(choice.direct for choice in required_choices) else "inferred"
    )
    return ResolvedRoundResult(
        status=status,
        result_type=result.value,
        winner=winner.value,
        target=target,
        score_delta=delta.value,
        scores_after=usable_after,
        detail_text=usable_detail,
        reasons=tuple(reasons),
        evidence_refs=observation.evidence_refs,
    )


def finish_round_attempt(
    attempt: RoundAttempt,
    resolution: ResolvedRoundResult,
) -> None:
    if resolution.status == "needs_review" or resolution.result_type is None:
        raise ValueError("a round attempt cannot finish from an unresolved result")
    attempt.finish(
        RoundResult(
            resolution.result_type,
            evidence_refs=resolution.evidence_refs,
        )
    )
