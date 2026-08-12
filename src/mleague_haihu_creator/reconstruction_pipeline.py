from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
from itertools import product
from typing import Any, Iterable, Literal

from .beam_search import (
    BeamHypothesis,
    BeamSearchConfig,
    HandObservation,
    ObservedHandCandidate,
    expand_hand_observation,
    initial_hypothesis,
)
from .result_observation import (
    ResolvedRoundResult,
    RoundResultObservation,
    ScoredValue,
    resolve_round_result,
)
from .review import ReviewItem
from .state_reconstruction import CallSequenceEvidence
from .physical_timeline import validate_physical_timeline


RoundReconstructionStatus = Literal["inferred", "needs_review"]


@dataclass(frozen=True)
class RoundReconstructionInput:
    round_id: str
    dealer: int
    initial_hand_candidates: tuple[
        tuple[ObservedHandCandidate, ...],
        tuple[ObservedHandCandidate, ...],
        tuple[ObservedHandCandidate, ...],
        tuple[ObservedHandCandidate, ...],
    ]
    observations: tuple[HandObservation, ...]
    result_observation: RoundResultObservation | None
    scores_before: tuple[int, int, int, int] | None = None

    def __post_init__(self) -> None:
        if self.dealer not in range(4):
            raise ValueError("dealer must be a player slot from 0 to 3")
        if len(self.initial_hand_candidates) != 4:
            raise ValueError("initial hand candidates must contain four players")
        if any(not values for values in self.initial_hand_candidates):
            raise ValueError("every player requires an initial hand candidate")
        if any(
            len(candidate.tiles) != 13
            for values in self.initial_hand_candidates
            for candidate in values
        ):
            raise ValueError("opening hand candidates must contain 13 tiles")


@dataclass(frozen=True)
class RoundReconstructionResult:
    round_id: str
    status: RoundReconstructionStatus
    selected: BeamHypothesis | None
    result: ResolvedRoundResult | None
    expanded_hypotheses: int
    initial_hypotheses: int
    final_hypotheses: int
    review_items: tuple[ReviewItem, ...]

    def to_dict(self) -> dict[str, Any]:
        selected = self.selected
        events: list[dict[str, Any]] = []
        if selected is not None:
            sequence = 0
            for observation_ref, proposal in zip(
                selected.path, selected.proposals, strict=True
            ):
                for action in proposal.actions:
                    event: dict[str, Any] = {
                        "sequence": sequence,
                        "observationRef": observation_ref,
                        "type": action.type,
                        "actor": action.actor,
                        "status": proposal.status,
                    }
                    if action.tile is not None:
                        event["tile"] = action.tile
                    if action.target is not None:
                        event["target"] = action.target
                    if action.consumed:
                        event["consumed"] = list(action.consumed)
                    events.append(event)
                    sequence += 1
        result_value = None
        if self.result is not None:
            result_value = {
                "status": self.result.status,
                "resultType": self.result.result_type,
                "winner": self.result.winner,
                "target": self.result.target,
                "scoreDelta": (
                    list(self.result.score_delta)
                    if self.result.score_delta is not None
                    else None
                ),
                "scoresAfter": (
                    list(self.result.scores_after)
                    if self.result.scores_after is not None
                    else None
                ),
                "detailText": self.result.detail_text,
                "reasons": list(self.result.reasons),
                "evidenceRefs": list(self.result.evidence_refs),
            }
        return {
            "roundId": self.round_id,
            "status": self.status,
            "initialHands": (
                [
                    list(hand) if hand is not None else None
                    for hand in selected.opening_hands
                ]
                if selected is not None
                else None
            ),
            "events": events,
            "result": result_value,
            "search": {
                "initialHypothesisCount": self.initial_hypotheses,
                "expandedHypothesisCount": self.expanded_hypotheses,
                "finalHypothesisCount": self.final_hypotheses,
                "selectedScore": selected.score if selected is not None else None,
                "unresolvedReasons": (
                    list(selected.unresolved_reasons) if selected is not None else []
                ),
            },
            "liabilityCandidates": (
                [
                    {
                        "kind": value.kind,
                        "winner": value.winner,
                        "liablePlayer": value.liable_player,
                        "triggerEventRef": value.trigger_event_ref,
                        "triggerTile": value.trigger_tile,
                    }
                    for value in selected.liability_candidates
                ]
                if selected is not None
                else []
            ),
            "reviewIds": [item.review_id for item in self.review_items],
        }


def _opening_hypotheses(
    value: RoundReconstructionInput,
    config: BeamSearchConfig,
) -> tuple[BeamHypothesis, ...]:
    ranked: list[BeamHypothesis] = []
    for combination in product(*value.initial_hand_candidates):
        physical = Counter(
            {51: 15, 52: 25, 53: 35}.get(tile, tile)
            for candidate in combination
            for tile in candidate.tiles
        )
        if any(count > 4 for count in physical.values()):
            continue
        hypothesis = initial_hypothesis(
            dealer=value.dealer,
            hands=(candidate.tiles for candidate in combination),
        )
        ranked.append(
            BeamHypothesis(
                path=hypothesis.path,
                opening_hands=hypothesis.opening_hands,
                hands=hypothesis.hands,
                turn_tracker=hypothesis.turn_tracker,
                liability_tracker=hypothesis.liability_tracker,
                physical_counts=hypothesis.physical_counts,
                score=sum(candidate.log_score for candidate in combination),
            )
        )
    return tuple(
        sorted(ranked, key=lambda hypothesis: hypothesis.score, reverse=True)[
            : config.beam_width
        ]
    )


def _invalid_opening_review(round_id: str) -> ReviewItem:
    return ReviewItem(
        review_id=f"review-{round_id}-no-physical-opening-hypothesis",
        target_ref=f"{round_id}.initialHands",
        reason_code="no_physical_opening_hypothesis",
        question="4人の配牌候補に同種牌5枚以上の誤認識がないか確認してください",
        checklist=(
            "赤5を通常5と同種として4枚以下か確認する",
            "各選手の配牌cropと候補順位を確認する",
            "遮蔽または手牌分割位置ずれを確認する",
        ),
        candidates=(),
        images=(),
    )


def _ambiguous_final_review(
    round_id: str,
    hypotheses: Iterable[BeamHypothesis],
) -> ReviewItem:
    values = tuple(hypotheses)
    return ReviewItem(
        review_id=f"review-{round_id}-ambiguous-final-hypothesis",
        target_ref=round_id,
        reason_code="ambiguous_final_hypothesis",
        question="局全体のどの摸打・副露仮説を採用しますか",
        checklist=("候補ごとのイベント列を比較する", "元フレームと河を確認する"),
        candidates=tuple(
            {
                "score": value.score,
                "path": list(value.path),
                "unresolvedReasons": list(value.unresolved_reasons),
            }
            for value in values[:5]
        ),
        images=(),
    )


def _missing_result_review(round_id: str) -> ReviewItem:
    return ReviewItem(
        review_id=f"review-{round_id}-missing-result",
        target_ref=round_id,
        reason_code="missing_round_result_observation",
        question="局結果画面と点棒移動を確認してください",
        checklist=("和了または荒牌流局を確認する", "4人の点棒差分を確認する"),
        candidates=(),
        images=(),
    )


def reconstruct_round(
    value: RoundReconstructionInput,
    *,
    config: BeamSearchConfig = BeamSearchConfig(),
    final_score_margin: float = 0.15,
) -> RoundReconstructionResult:
    if final_score_margin < 0:
        raise ValueError("final_score_margin must be non-negative")
    hypotheses = _opening_hypotheses(value, config)
    initial_count = len(hypotheses)
    expanded = 0
    reviews: list[ReviewItem] = []
    if not hypotheses:
        reviews.append(_invalid_opening_review(value.round_id))
    for observation in value.observations:
        if not hypotheses:
            break
        step = expand_hand_observation(hypotheses, observation, config=config)
        expanded += step.expanded_count
        if step.review_item is not None:
            reviews.append(step.review_item)
        hypotheses = step.hypotheses
        if not hypotheses:
            break

    selected = hypotheses[0] if hypotheses else None
    if len(hypotheses) > 1:
        margin = hypotheses[0].score - hypotheses[1].score
        if margin < final_score_margin:
            reviews.append(_ambiguous_final_review(value.round_id, hypotheses))
    if selected is not None and selected.unresolved_reasons:
        reviews.append(_ambiguous_final_review(value.round_id, hypotheses))

    if value.result_observation is None:
        result = None
        reviews.append(_missing_result_review(value.round_id))
    else:
        result = resolve_round_result(
            value.result_observation,
            scores_before=value.scores_before,
        )
        if result.review_item is not None:
            reviews.append(result.review_item)

    # De-duplicate reviews that can be raised by both score margin and an
    # unresolved transition in the selected branch.
    unique_reviews = tuple({item.review_id: item for item in reviews}.values())
    status: RoundReconstructionStatus = (
        "needs_review"
        if selected is None
        or unique_reviews
        or result is None
        or result.status == "needs_review"
        else "inferred"
    )
    return RoundReconstructionResult(
        round_id=value.round_id,
        status=status,
        selected=selected,
        result=result,
        expanded_hypotheses=expanded,
        initial_hypotheses=initial_count,
        final_hypotheses=len(hypotheses),
        review_items=unique_reviews,
    )


def _scored_values(values: Iterable[dict[str, Any]]) -> tuple[ScoredValue[Any], ...]:
    return tuple(
        ScoredValue(
            item["value"],
            float(item["score"]),
            bool(item.get("direct", True)),
        )
        for item in values
    )


def round_input_from_dict(value: dict[str, Any]) -> RoundReconstructionInput:
    opening: list[tuple[ObservedHandCandidate, ...]] = []
    for player, candidates in enumerate(value["initialHands"]):
        if int(candidates.get("player", player)) != player:
            raise ValueError("initialHands must be ordered by player slot")
        opening.append(
            tuple(
                ObservedHandCandidate(
                    tuple(int(tile) for tile in item["tiles"]),
                    float(item["logScore"]),
                )
                for item in candidates["candidates"]
            )
        )
    observations = tuple(
        HandObservation(
            observation_ref=item["observationRef"],
            hand_candidates=tuple(
                ObservedHandCandidate(
                    tuple(int(tile) for tile in candidate["tiles"]),
                    float(candidate["logScore"]),
                )
                for candidate in item["handCandidates"]
            ),
            subject_log_scores=tuple(
                (int(candidate["player"]), float(candidate["logScore"]))
                for candidate in item.get("subjectCandidates", [])
            ),
            discard_log_scores=tuple(
                (int(candidate["tile"]), float(candidate["logScore"]))
                for candidate in item.get("discardCandidates", [])
            ),
            call_sequence_evidence=tuple(
                CallSequenceEvidence(
                    evidence_ref=evidence["evidenceRef"],
                    actor=int(evidence["actor"]),
                    target=int(evidence["target"]),
                    target_discard_tile=int(evidence["targetDiscardTile"]),
                    target_discard_at=float(evidence["targetDiscardAt"]),
                    exposed_at=float(evidence["exposedAt"]),
                    caller_discard_at=float(evidence["callerDiscardAt"]),
                    kind_candidates=tuple(evidence["kindCandidates"]),
                    meld_tiles=tuple(int(tile) for tile in evidence["meldTiles"]),
                    direct=bool(evidence.get("direct", True)),
                )
                for evidence in item.get("callSequenceEvidence", [])
            ),
        )
        for item in value.get("observations", [])
    )
    raw_result = value.get("resultObservation")
    result = None
    if raw_result is not None:
        result = RoundResultObservation(
            observation_ref=raw_result["observationRef"],
            result_types=_scored_values(raw_result["resultTypes"]),
            winners=_scored_values(raw_result.get("winners", [])),
            discarders=_scored_values(raw_result.get("discarders", [])),
            is_tsumo=_scored_values(raw_result.get("isTsumo", [])),
            score_deltas=tuple(
                ScoredValue(tuple(item["value"]), float(item["score"]), bool(item.get("direct", True)))
                for item in raw_result.get("scoreDeltas", [])
            ),
            scores_after=tuple(
                ScoredValue(tuple(item["value"]), float(item["score"]), bool(item.get("direct", True)))
                for item in raw_result.get("scoresAfter", [])
            ),
            detail_texts=_scored_values(raw_result.get("detailTexts", [])),
            evidence_refs=tuple(raw_result.get("evidenceRefs", [])),
        )
    scores_before = value.get("scoresBefore")
    return RoundReconstructionInput(
        round_id=value["roundId"],
        dealer=int(value["dealer"]),
        initial_hand_candidates=tuple(opening),  # type: ignore[arg-type]
        observations=observations,
        result_observation=result,
        scores_before=(
            tuple(int(score) for score in scores_before)
            if scores_before is not None
            else None
        ),  # type: ignore[arg-type]
    )


def reconstruct_manifest(
    manifest: dict[str, Any],
    *,
    config: BeamSearchConfig = BeamSearchConfig(),
) -> tuple[dict[str, Any], dict[str, Any]]:
    eligible_rounds = []
    gated_rounds: list[tuple[str, dict[str, Any]]] = []
    for value in manifest["rounds"]:
        timeline = value.get("physicalTimeline")
        if timeline is None:
            eligible_rounds.append(value)
            continue
        round_id = str(value["roundId"])
        gate = validate_physical_timeline(timeline, round_id=round_id)
        if gate["reconstructionEligible"]:
            eligible_rounds.append(value)
        else:
            gated_rounds.append((round_id, gate))

    results = [
        reconstruct_round(round_input_from_dict(value), config=config)
        for value in eligible_rounds
    ]
    reviews = [item for result in results for item in result.review_items]
    for round_id, gate in gated_rounds:
        reviews.append(
            ReviewItem(
                review_id=f"review-{round_id}-physical-timeline-gate",
                target_ref=f"{round_id}.physicalTimeline",
                reason_code="physical_timeline_gate_failed",
                question="ツモ・鳴き・打牌の検出、重複統合、前後画像を確認してください",
                checklist=(
                    "各動作にbefore/action/after画像があるか確認する",
                    "同一動作の重複と隣接動作の誤統合を確認する",
                    "終局種別に応じた開始動作数と打牌数を確認する",
                ),
                candidates=tuple(gate["issues"]),
                images=(),
            )
        )
    for pending in manifest.get("pendingRounds", []):
        round_id = str(pending["roundId"])
        reviews.append(
            ReviewItem(
                review_id=f"review-{round_id}-pending-reconstruction-input",
                target_ref=round_id,
                reason_code=str(pending.get("reason", "pending_reconstruction_input")),
                question="この局の認識manifestを完成させてください",
                checklist=("4人の配牌候補を確認する", "局内観測を再実行する"),
                candidates=(),
                images=(),
            )
        )
    artifact = {
        "schemaVersion": 1,
        "artifactType": "reconstructed_game",
        "producerVersion": "0.1.0",
        "gameId": manifest["gameId"],
        "rounds": [result.to_dict() for result in results],
        "summary": {
            "roundCount": len(results),
            "requestedRoundCount": (
                len(results)
                + len(gated_rounds)
                + len(manifest.get("pendingRounds", []))
            ),
            "reviewRoundCount": (
                sum(result.status == "needs_review" for result in results)
                + len(gated_rounds)
                + len(manifest.get("pendingRounds", []))
            ),
            "status": "needs_review" if reviews else "inferred",
        },
    }
    review_artifact = {
        "schemaVersion": 1,
        "artifactType": "review_queue",
        "gameId": manifest["gameId"],
        "items": [item.to_dict() for item in reviews],
    }
    return artifact, review_artifact
