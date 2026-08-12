from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any, Iterable, Mapping

from .review import ReviewItem


def attach_river_evidence(
    recognition: Mapping[str, Any],
    river_evidence: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Attach independently observed river tiles to matching hand shots."""
    evidence_by_ref: dict[str, Mapping[str, Any]] = {}
    for value in river_evidence:
        observation_ref = str(value["observationRef"])
        if observation_ref in evidence_by_ref:
            raise ValueError(f"duplicate river evidence for {observation_ref}")
        evidence_by_ref[observation_ref] = value

    result = dict(recognition)
    observations = []
    seen: set[str] = set()
    for original in recognition.get("observations", []):
        value = dict(original)
        observation_ref = str(value["observationRef"])
        river = evidence_by_ref.get(observation_ref)
        if river is not None:
            value["discardCandidates"] = list(river.get("discardCandidates", []))
            value["riverRecognitionEvidence"] = {
                "sourceFrames": list(river.get("sourceFrames", [])),
                "changeCandidate": dict(river.get("changeCandidate", {})),
                "patchBoxes": list(river.get("patchBoxes", [])),
                "predictions": list(river.get("predictions", [])),
            }
            seen.add(observation_ref)
        observations.append(value)
    missing = sorted(set(evidence_by_ref) - seen)
    if missing:
        raise ValueError(f"river evidence references unknown observations: {missing}")
    result["observations"] = observations
    return result


@dataclass(frozen=True)
class _OpeningOption:
    player: int
    observation: Mapping[str, Any]
    score: float

    @property
    def observation_ref(self) -> str:
        return str(self.observation["observationRef"])


@dataclass(frozen=True)
class _OpeningAssignment:
    options: tuple[_OpeningOption, _OpeningOption, _OpeningOption, _OpeningOption]
    score: float


def _subject_score(observation: Mapping[str, Any], player: int) -> float | None:
    for value in observation.get("subjectCandidates", []):
        if int(value["player"]) == player:
            return float(value["logScore"])
    return None


def _opening_hands(observation: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [
        value
        for value in observation.get("handCandidates", [])
        if int(value.get("visibleTileCount", len(value["tiles"]))) == 13
        and len(value["tiles"]) == 13
    ]


def _opening_assignments(
    observations: Iterable[Mapping[str, Any]],
    *,
    candidate_limit_per_player: int,
) -> tuple[_OpeningAssignment, ...]:
    values = tuple(observations)
    options_by_player: list[list[_OpeningOption]] = []
    for player in range(4):
        options: list[_OpeningOption] = []
        for observation in values:
            hands = _opening_hands(observation)
            subject_score = _subject_score(observation, player)
            if not hands or subject_score is None:
                continue
            options.append(
                _OpeningOption(
                    player,
                    observation,
                    float(hands[0]["logScore"]) + subject_score,
                )
            )
        options.sort(key=lambda value: value.score, reverse=True)
        options_by_player.append(options[:candidate_limit_per_player])
    if any(not values for values in options_by_player):
        return ()
    assignments = []
    for combination in product(*options_by_player):
        refs = {value.observation_ref for value in combination}
        if len(refs) != 4:
            continue
        assignments.append(
            _OpeningAssignment(
                combination,  # type: ignore[arg-type]
                sum(value.score for value in combination),
            )
        )
    return tuple(sorted(assignments, key=lambda value: value.score, reverse=True))


def _review(
    round_id: str,
    *,
    reason_code: str,
    assignments: Iterable[_OpeningAssignment] = (),
) -> ReviewItem:
    return ReviewItem(
        review_id=f"review-{round_id}-{reason_code}",
        target_ref=f"{round_id}.initialHands",
        reason_code=reason_code,
        question="4人それぞれの開局時13枚配牌に対応するshotを確認してください",
        checklist=(
            "親の第1ツモが加わる前の13枚か確認する",
            "ネームプレート、手番、点棒表示から選手を確認する",
            "同じshotを複数選手へ割り当てていないか確認する",
        ),
        candidates=tuple(
            {
                "score": value.score,
                "playerToObservation": {
                    str(option.player): option.observation_ref
                    for option in value.options
                },
            }
            for value in tuple(assignments)[:5]
        ),
        images=(),
    )


def assemble_round_manifest(
    round_spec: Mapping[str, Any],
    recognition: Mapping[str, Any],
    *,
    opening_window_seconds: float = 30.0,
    assignment_margin: float = 0.15,
    candidate_limit_per_player: int = 8,
) -> tuple[dict[str, Any] | None, ReviewItem | None]:
    if opening_window_seconds <= 0 or candidate_limit_per_player < 1:
        raise ValueError("opening window and candidate limit must be positive")
    round_id = str(round_spec["roundId"])
    observations = sorted(
        recognition.get("observations", []),
        key=lambda value: (
            float(value.get("startSeconds") or 0.0),
            str(value["observationRef"]),
        ),
    )
    if observations:
        first_time = float(observations[0].get("startSeconds") or 0.0)
        opening_values = [
            value
            for value in observations
            if float(value.get("startSeconds") or first_time) - first_time
            <= opening_window_seconds
        ]
    else:
        opening_values = []
    assignments = _opening_assignments(
        opening_values,
        candidate_limit_per_player=candidate_limit_per_player,
    )
    if not assignments:
        return None, _review(round_id, reason_code="missing_opening_hand_assignment")
    best = assignments[0]
    margin = (
        best.score - assignments[1].score
        if len(assignments) > 1
        else float("inf")
    )
    review = (
        _review(
            round_id,
            reason_code="ambiguous_opening_hand_assignment",
            assignments=assignments,
        )
        if margin < assignment_margin
        else None
    )
    assigned_refs = {value.observation_ref for value in best.options}
    initial_hands = []
    for option in best.options:
        subject_score = _subject_score(option.observation, option.player) or 0.0
        candidates = [
            {
                "tiles": list(value["tiles"]),
                "logScore": float(value["logScore"]) + subject_score,
            }
            for value in _opening_hands(option.observation)
        ]
        initial_hands.append(
            {
                "player": option.player,
                "observationRef": option.observation_ref,
                "candidates": candidates,
                "recognitionEvidence": {
                    "sourceFrames": list(option.observation.get("sourceFrames", [])),
                    "tilePositionCandidates": dict(
                        option.observation.get("tilePositionCandidates", {})
                    ),
                    "verification": dict(option.observation.get("verification", {})),
                },
            }
        )
    remaining = []
    for value in observations:
        if value["observationRef"] in assigned_refs:
            continue
        remaining.append(
            {
                "observationRef": value["observationRef"],
                "handCandidates": [
                    {
                        "tiles": list(candidate["tiles"]),
                        "logScore": float(candidate["logScore"]),
                    }
                    for candidate in value.get("handCandidates", [])
                ],
                "subjectCandidates": list(value.get("subjectCandidates", [])),
                "discardCandidates": list(value.get("discardCandidates", [])),
                "callSequenceEvidence": list(value.get("callSequenceEvidence", [])),
                "startSeconds": value.get("startSeconds"),
                "endSeconds": value.get("endSeconds"),
                "recognitionEvidence": {
                    "sourceFrames": list(value.get("sourceFrames", [])),
                    "tilePositionCandidates": dict(
                        value.get("tilePositionCandidates", {})
                    ),
                    "verification": dict(value.get("verification", {})),
                },
                "riverRecognitionEvidence": dict(
                    value.get("riverRecognitionEvidence", {})
                ),
            }
        )
    manifest = {
        "roundId": round_id,
        "dealer": int(round_spec["dealer"]),
        "scoresBefore": round_spec.get("scoresBefore"),
        "initialHands": initial_hands,
        "observations": remaining,
        "resultObservation": round_spec.get("resultObservation"),
        "openingAssignment": {
            "status": "needs_review" if review else "inferred",
            "score": best.score,
            "margin": margin,
            "playerToObservation": {
                str(value.player): value.observation_ref for value in best.options
            },
        },
    }
    return manifest, review


def assemble_game_manifest(
    spec: Mapping[str, Any],
    recognitions: Iterable[Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    by_round: dict[str, Mapping[str, Any]] = {}
    for value in recognitions:
        round_id = value.get("roundId")
        if not round_id:
            raise ValueError("recognition artifact is missing roundId")
        if round_id in by_round:
            raise ValueError(f"duplicate recognition artifact for {round_id}")
        by_round[str(round_id)] = value
    rounds = []
    pending = []
    reviews = []
    for round_spec in spec["rounds"]:
        round_id = str(round_spec["roundId"])
        recognition = by_round.get(round_id)
        if recognition is None:
            review = _review(round_id, reason_code="missing_round_recognition")
            pending.append({"roundId": round_id, "reason": review.reason_code})
            reviews.append(review)
            continue
        assembled, review = assemble_round_manifest(round_spec, recognition)
        if assembled is None:
            pending.append(
                {
                    "roundId": round_id,
                    "reason": review.reason_code if review else "assembly_failed",
                }
            )
        else:
            rounds.append(assembled)
        if review is not None:
            reviews.append(review)
    manifest = {
        "schemaVersion": 1,
        "artifactType": "reconstruction_manifest",
        "gameId": spec["gameId"],
        "rounds": rounds,
        "pendingRounds": pending,
        "summary": {
            "requestedRoundCount": len(spec["rounds"]),
            "assembledRoundCount": len(rounds),
            "pendingRoundCount": len(pending),
            "status": "needs_review" if reviews else "inferred",
        },
    }
    review_queue = {
        "schemaVersion": 1,
        "artifactType": "review_queue",
        "gameId": spec["gameId"],
        "items": [value.to_dict() for value in reviews],
    }
    return manifest, review_queue
