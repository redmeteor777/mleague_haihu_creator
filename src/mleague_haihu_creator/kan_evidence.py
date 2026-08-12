from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal

from .liability import LiabilityCandidate, LiabilityTracker, MeldEvent
from .review import ReviewImage, ReviewItem
from .turn_tracking import IllegalTurnTransition, TurnAction, TurnTracker


KanKind = Literal["daiminkan", "ankan", "kakan"]
SignalKind = Literal[
    "open_four_tile_meld",
    "concealed_four_tile_meld",
    "prior_pon",
    "matching_discard",
    "rinshan_draw",
    "dora_indicator_increase",
]
ResolutionStatus = Literal["confirmed", "inferred", "needs_review"]


@dataclass(frozen=True)
class KanSignal:
    kind: SignalKind
    score: float
    evidence_ref: str
    actor: int | None = None
    tile: int | None = None
    target: int | None = None
    direct: bool = True
    image: str | None = None
    timestamp_seconds: float | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise ValueError("kan signal score must be between zero and one")
        if self.actor is not None and self.actor not in range(4):
            raise ValueError("actor must be a player slot from 0 to 3")
        if self.target is not None and self.target not in range(4):
            raise ValueError("target must be a player slot from 0 to 3")
        if not self.evidence_ref:
            raise ValueError("evidence ref must not be empty")


@dataclass(frozen=True)
class KanCandidate:
    kind: KanKind
    actor: int
    tile: int
    target: int | None
    score: float
    direct_core: bool
    evidence_refs: tuple[str, ...]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        value: dict[str, Any] = {
            "kind": self.kind,
            "actor": self.actor,
            "tile": self.tile,
            "score": round(self.score, 6),
            "evidenceRefs": list(self.evidence_refs),
            "reasons": list(self.reasons),
        }
        if self.target is not None:
            value["target"] = self.target
        return value


@dataclass(frozen=True)
class ResolvedKanEvent:
    event_ref: str
    status: ResolutionStatus
    selected: KanCandidate | None
    candidates: tuple[KanCandidate, ...]
    review_item: ReviewItem | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "eventRef": self.event_ref,
            "status": self.status,
            "selected": self.selected.to_dict() if self.selected else None,
            "candidates": [value.to_dict() for value in self.candidates],
            "review": self.review_item.to_dict() if self.review_item else None,
        }


@dataclass(frozen=True)
class AppliedKanEvent:
    resolved: ResolvedKanEvent
    turn_tracker: TurnTracker
    liability_tracker: LiabilityTracker
    liability_candidates: tuple[LiabilityCandidate, ...]


def _same_action(left: KanSignal, right: KanSignal) -> bool:
    return (
        left.actor is not None
        and right.actor == left.actor
        and left.tile is not None
        and right.tile == left.tile
    )


def _sequence_support(
    core: tuple[KanSignal, ...], signals: tuple[KanSignal, ...]
) -> tuple[float, tuple[KanSignal, ...]]:
    actor = core[0].actor
    matching = tuple(
        value
        for value in signals
        if value.kind in {"rinshan_draw", "dora_indicator_increase"}
        and (value.actor is None or value.actor == actor)
    )
    by_kind = {
        kind: max((value.score for value in matching if value.kind == kind), default=0.0)
        for kind in ("rinshan_draw", "dora_indicator_increase")
    }
    return 0.15 * by_kind["rinshan_draw"] + 0.15 * by_kind["dora_indicator_increase"], matching


def _candidate(
    kind: KanKind,
    core: tuple[KanSignal, ...],
    signals: tuple[KanSignal, ...],
    *,
    target: int | None,
) -> KanCandidate:
    sequence_score, sequence = _sequence_support(core, signals)
    core_score = min(value.score for value in core)
    score = 0.70 * core_score + sequence_score
    evidence = tuple(dict.fromkeys(value.evidence_ref for value in core + sequence))
    reasons = [f"{value.kind}: score={value.score:.3f}" for value in core]
    if sequence:
        reasons.extend(f"{value.kind}: score={value.score:.3f}" for value in sequence)
    return KanCandidate(
        kind=kind,
        actor=int(core[0].actor),
        tile=int(core[0].tile),
        target=target,
        score=score,
        direct_core=all(value.direct for value in core),
        evidence_refs=evidence,
        reasons=tuple(reasons),
    )


def _review(
    event_ref: str,
    candidates: tuple[KanCandidate, ...],
    signals: tuple[KanSignal, ...],
) -> ReviewItem:
    images = tuple(
        ReviewImage(
            image_id=f"{event_ref}-kan-{index}",
            path=signal.image,
            role="context",
            timestamp_seconds=signal.timestamp_seconds,
        )
        for index, signal in enumerate(signals, start=1)
        if signal.image
    )
    return ReviewItem(
        review_id=f"review-{event_ref}-kan-kind",
        target_ref=event_ref,
        reason_code="ambiguous_kan_kind",
        question="この槓が大明槓・暗槓・加槓のどれか確認してください",
        checklist=(
            "4枚組の伏せ方と横向き牌を確認する",
            "同じ選手に同種牌の既存ポンがあるか確認する",
            "直前の捨て牌と鳴いた選手を確認する",
            "嶺上ツモとドラ表示枠の増加を確認する",
        ),
        candidates=tuple(value.to_dict() for value in candidates),
        images=images,
    )


def resolve_kan_evidence(
    event_ref: str,
    signals: tuple[KanSignal, ...],
    *,
    minimum_score: float = 0.60,
    minimum_margin: float = 0.12,
) -> ResolvedKanEvent:
    """Classify a kan from visual form plus round history.

    A dora increase or concealed-count drop is deliberately not sufficient.
    Kakan is tied to an earlier matching pon, daiminkan to the immediately
    matching discard, and ankan to a concealed-four visual signature.
    """

    candidates: list[KanCandidate] = []
    open_melds = tuple(value for value in signals if value.kind == "open_four_tile_meld")
    concealed = tuple(value for value in signals if value.kind == "concealed_four_tile_meld")
    pons = tuple(value for value in signals if value.kind == "prior_pon")
    discards = tuple(value for value in signals if value.kind == "matching_discard")
    for form in concealed:
        if form.actor is not None and form.tile is not None:
            candidates.append(_candidate("ankan", (form,), signals, target=None))
    for form in open_melds:
        if form.actor is None or form.tile is None:
            continue
        for pon in pons:
            if _same_action(form, pon):
                candidates.append(_candidate("kakan", (form, pon), signals, target=None))
        for discard in discards:
            if _same_action(form, discard) and discard.target is not None:
                candidates.append(
                    _candidate(
                        "daiminkan",
                        (form, discard),
                        signals,
                        target=discard.target,
                    )
                )
    ordered = tuple(sorted(candidates, key=lambda value: value.score, reverse=True))
    if not ordered or ordered[0].score < minimum_score:
        review = _review(event_ref, ordered, signals)
        return ResolvedKanEvent(event_ref, "needs_review", None, ordered, review)
    margin = ordered[0].score - ordered[1].score if len(ordered) > 1 else 1.0
    if margin < minimum_margin:
        review = _review(event_ref, ordered, signals)
        return ResolvedKanEvent(event_ref, "needs_review", None, ordered, review)
    selected = ordered[0]
    common_kinds = {value.kind for value in signals}
    has_sequence = bool(
        common_kinds & {"rinshan_draw", "dora_indicator_increase"}
    )
    status: ResolutionStatus = (
        "confirmed" if selected.direct_core and has_sequence else "inferred"
    )
    return ResolvedKanEvent(event_ref, status, selected, ordered, None)


def apply_resolved_kan_event(
    resolved: ResolvedKanEvent,
    *,
    turn_tracker: TurnTracker,
    liability_tracker: LiabilityTracker,
) -> AppliedKanEvent | None:
    """Atomically join an unambiguous visual kan to rule state."""
    selected = resolved.selected
    if resolved.status == "needs_review" or selected is None:
        return None
    next_turn = deepcopy(turn_tracker)
    next_liability = deepcopy(liability_tracker)
    try:
        next_turn.apply(
            TurnAction(
                selected.kind,
                selected.actor,
                tile=selected.tile,
                target=selected.target,
            )
        )
        created = next_liability.record(
            MeldEvent(
                event_ref=resolved.event_ref,
                kind=selected.kind,
                actor=selected.actor,
                tile=selected.tile,
                target=selected.target,
            )
        )
    except (IllegalTurnTransition, ValueError):
        return None
    return AppliedKanEvent(
        resolved=resolved,
        turn_tracker=next_turn,
        liability_tracker=next_liability,
        liability_candidates=created,
    )


def build_kan_candidate_windows(
    dora_artifact: dict[str, Any],
    meld_inset_artifact: dict[str, Any],
    *,
    lookback_seconds: float = 20.0,
    followup_seconds: float = 5.0,
) -> dict[str, Any]:
    """Turn each added-dora trigger into a fine-scan kan window.

    The declaration can precede the broadcast's added-dora graphic by several
    seconds (notably for kakan), so the entire lookback interval is retained.
    Detected meld insets are attached as supplemental evidence but are not
    required; an ankan may switch to a full-screen four-tile close-up instead.
    """

    if lookback_seconds < 0 or followup_seconds < 0:
        raise ValueError("kan window durations must be non-negative")
    insets = tuple(meld_inset_artifact.get("observations", []))
    windows = []
    for index, increase in enumerate(dora_artifact.get("increases", []), start=1):
        trigger = float(increase["timestampSeconds"])
        start = max(0.0, trigger - lookback_seconds)
        end = trigger + followup_seconds
        matching = tuple(
            value
            for value in insets
            if start <= float(value["timestampSeconds"]) <= end
        )
        windows.append(
            {
                "windowRef": f"kan-window-{index:04d}",
                "startSeconds": round(start, 6),
                "endSeconds": round(end, 6),
                "trigger": dict(increase),
                "meldInsetObservations": [dict(value) for value in matching],
                "requiredFollowup": [
                    "scan at 4 fps or faster",
                    "detect full-screen and inset four-tile layouts",
                    "join prior pon or immediately matching discard history",
                    "confirm rinshan draw",
                ],
            }
        )
    return {
        "schemaVersion": 1,
        "artifactType": "kan_candidate_windows",
        "profileId": dora_artifact.get("profileId"),
        "windows": windows,
        "config": {
            "lookbackSeconds": lookback_seconds,
            "followupSeconds": followup_seconds,
        },
    }
