from __future__ import annotations

from collections import Counter
from typing import Any, Mapping


def _normal_tile(value: int) -> int:
    return {51: 15, 52: 25, 53: 35}.get(int(value), int(value))


def _evaluation_status(evaluated: int, requested: int) -> str:
    if requested == 0 or evaluated == 0:
        return "not_evaluable"
    if evaluated < requested:
        return "partially_evaluated"
    return "evaluated"


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def _multiset(values: list[int]) -> Counter[int]:
    return Counter(_normal_tile(value) for value in values)


def _hand_stages(
    recognition: Mapping[str, Any] | None,
    ground_truth: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    observations = {
        str(value["observationRef"]): value
        for value in (recognition or {}).get("observations", [])
    }
    truth_rows = list((ground_truth or {}).get("handObservations", []))
    extraction_rows: list[dict[str, Any]] = []
    classification_rows: list[dict[str, Any]] = []
    hand_rows: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []

    for ref, observation in observations.items():
        positions = observation.get("tilePositionCandidates", {})
        trace.append(
            {
                "observationRef": ref,
                "startSeconds": observation.get("startSeconds"),
                "endSeconds": observation.get("endSeconds"),
                "sourceFrames": list(observation.get("sourceFrames", [])),
                "fittedVisibleTileCounts": sorted(int(value) for value in positions),
                "positionCounts": {
                    str(count): len(values) for count, values in positions.items()
                },
                "handCandidateCount": len(observation.get("handCandidates", [])),
                "topHandCandidate": (
                    observation["handCandidates"][0]
                    if observation.get("handCandidates")
                    else None
                ),
                "verification": observation.get("verification"),
                "extractionTrace": observation.get("extractionTrace"),
            }
        )

    extraction_evaluated = 0
    extraction_hits = 0
    classification_evaluated = 0
    classification_top1 = 0
    classification_top3 = 0
    classification_positions = 0
    hand_evaluated = 0
    hand_top1 = 0
    hand_top3 = 0
    hand_any = 0

    for truth in truth_rows:
        ref = str(truth["observationRef"])
        observation = observations.get(ref)
        visible_tiles = [_normal_tile(value) for value in truth.get("visibleTiles", [])]
        expected_count = int(truth.get("visibleTileCount", len(visible_tiles)))
        positions_by_count = (
            observation.get("tilePositionCandidates", {}) if observation else {}
        )
        position_candidates = positions_by_count.get(str(expected_count))
        extraction_evaluated += 1
        split_available = (
            position_candidates is not None
            and len(position_candidates) == expected_count
        )
        annotated_split_valid = truth.get("splitValid")
        split_success = split_available and annotated_split_valid is not False
        extraction_hits += int(split_success)
        extraction_rows.append(
            {
                "observationRef": ref,
                "expectedVisibleTileCount": expected_count,
                "automaticObservationPresent": observation is not None,
                "availableVisibleTileCounts": sorted(
                    int(value) for value in positions_by_count
                ),
                "expectedCountSplitAvailable": split_available,
                "annotatedSplitValid": annotated_split_valid,
                "splitEvaluationPass": split_success,
            }
        )

        ordered_tiles = truth.get("positionTiles")
        if ordered_tiles is not None and split_available:
            expected_positions = [_normal_tile(value) for value in ordered_tiles]
            if len(expected_positions) != expected_count:
                raise ValueError(
                    f"positionTiles length mismatch for {ref}: "
                    f"{len(expected_positions)} != {expected_count}"
                )
            top1_hits = 0
            top3_hits = 0
            for expected, candidates in zip(
                expected_positions, position_candidates, strict=True
            ):
                predicted = [_normal_tile(value["tile"]) for value in candidates]
                top1_hits += int(bool(predicted) and predicted[0] == expected)
                top3_hits += int(expected in predicted[:3])
            classification_evaluated += 1
            classification_positions += expected_count
            classification_top1 += top1_hits
            classification_top3 += top3_hits
            classification_rows.append(
                {
                    "observationRef": ref,
                    "positionCount": expected_count,
                    "top1ExactCount": top1_hits,
                    "top3ExactCount": top3_hits,
                }
            )

        if visible_tiles and observation is not None:
            candidates = list(observation.get("handCandidates", []))
            expected = _multiset(visible_tiles)
            matches = [
                _multiset(list(value.get("tiles", []))) == expected
                for value in candidates
            ]
            hand_evaluated += 1
            hand_top1 += int(bool(matches) and matches[0])
            hand_top3 += int(any(matches[:3]))
            hand_any += int(any(matches))
            hand_rows.append(
                {
                    "observationRef": ref,
                    "expectedVisibleTileCount": expected_count,
                    "candidateCount": len(candidates),
                    "top1MultisetExact": bool(matches) and matches[0],
                    "top3ContainsExactMultiset": any(matches[:3]),
                    "anyCandidateContainsExactMultiset": any(matches),
                }
            )

    extraction = {
        "status": _evaluation_status(extraction_evaluated, len(truth_rows)),
        "outcome": (
            "pass"
            if extraction_evaluated and extraction_hits == extraction_evaluated
            else "fail" if extraction_evaluated else "unknown"
        ),
        "automaticObservationCount": len(observations),
        "annotatedObservationCount": len(truth_rows),
        "evaluatedObservationCount": extraction_evaluated,
        "expectedCountSplitAvailableCount": extraction_hits,
        "expectedCountSplitCoverage": _rate(
            extraction_hits, extraction_evaluated
        ),
        "expectedCountSplitCoverageByBand": {
            band: _rate(
                sum(
                    bool(row["splitEvaluationPass"])
                    for row in extraction_rows
                    if int(row["expectedVisibleTileCount"]) in counts
                ),
                sum(
                    int(row["expectedVisibleTileCount"]) in counts
                    for row in extraction_rows
                ),
            )
            for band, counts in (
                ("13_14", (13, 14)),
                ("10_11", (10, 11)),
                ("7_8", (7, 8)),
                ("4_5", (4, 5)),
                ("1_2", (1, 2)),
            )
        },
        "metricScope": (
            "automatic expected-count split availability plus splitValid when "
            "annotated; omitted splitValid measures structural availability only"
        ),
        "rows": extraction_rows,
    }
    ordered_truth_count = sum(
        value.get("positionTiles") is not None for value in truth_rows
    )
    classification = {
        "status": _evaluation_status(
            classification_evaluated, ordered_truth_count
        ),
        "outcome": (
            "pass"
            if classification_positions
            and classification_top1 == classification_positions
            else "fail" if classification_positions else "unknown"
        ),
        "annotatedObservationCount": ordered_truth_count,
        "evaluatedObservationCount": classification_evaluated,
        "evaluatedPositionCount": classification_positions,
        "top1ExactCount": classification_top1,
        "top1Accuracy": _rate(classification_top1, classification_positions),
        "top3ExactCount": classification_top3,
        "top3Accuracy": _rate(classification_top3, classification_positions),
        "rows": classification_rows,
    }
    hand_truth_count = sum(bool(value.get("visibleTiles")) for value in truth_rows)
    hand = {
        "status": _evaluation_status(hand_evaluated, hand_truth_count),
        "outcome": (
            "pass"
            if hand_evaluated and hand_top1 == hand_evaluated
            else "fail" if hand_evaluated else "unknown"
        ),
        "annotatedObservationCount": hand_truth_count,
        "evaluatedObservationCount": hand_evaluated,
        "top1MultisetExactCount": hand_top1,
        "top1MultisetExactRate": _rate(hand_top1, hand_evaluated),
        "top3ContainsExactCount": hand_top3,
        "top3ContainsExactRate": _rate(hand_top3, hand_evaluated),
        "anyCandidateContainsExactCount": hand_any,
        "anyCandidateContainsExactRate": _rate(hand_any, hand_evaluated),
        "comparisonIgnoresTileOrder": True,
        "rows": hand_rows,
    }
    return extraction, classification, hand, trace


def _discard_stage(
    automatic_discards: Mapping[str, Any] | None,
    actor_evaluation: Mapping[str, Any] | None,
    tile_evaluation: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    events = list((automatic_discards or {}).get("events", []))
    actor_comparison = (actor_evaluation or {}).get("comparison", {})
    actor_total = actor_comparison.get("actorSequenceTotal")
    actor_exact = actor_comparison.get("actorSequenceExactCount")
    actor_available = actor_total is not None and actor_exact is not None
    turn = {
        "status": "evaluated" if actor_available else "not_evaluable",
        "outcome": (
            "pass"
            if actor_available and actor_comparison.get("actorSequenceExact") is True
            else "fail" if actor_available else "unknown"
        ),
        "automaticDiscardCount": len(events),
        "actorSequenceExactCount": actor_exact,
        "actorSequenceTotal": actor_total,
        "actorSequenceExactRate": (
            _rate(int(actor_exact), int(actor_total)) if actor_available else None
        ),
        "discardCountExact": actor_comparison.get("discardCountExact"),
        "perSeatDiscardCountExact": actor_comparison.get(
            "perSeatDiscardCountExact"
        ),
        "startKindCompared": actor_comparison.get("startKindCompared"),
        "startKindExact": actor_comparison.get("startKindExact"),
    }

    metrics = dict((tile_evaluation or {}).get("metrics", {}))
    tile_evaluated = bool(metrics)
    discard = {
        "status": "evaluated" if actor_available or tile_evaluated else "not_evaluable",
        "outcome": (
            "pass"
            if actor_available
            and actor_comparison.get("discardCountExact") is True
            and all(
                value.get("top1EndToEndRate") == 1.0 for value in metrics.values()
            )
            else "fail" if actor_available or tile_evaluated else "unknown"
        ),
        "automaticDiscardCount": len(events),
        "countComparison": {
            "discardCountExact": actor_comparison.get("discardCountExact"),
            "perSeatDiscardCountExact": actor_comparison.get(
                "perSeatDiscardCountExact"
            ),
        },
        "tileClassifiers": metrics,
        "tileComparisonAvailable": tile_evaluated,
    }
    return discard, turn


def build_pipeline_stage_evaluation(
    *,
    recognition: Mapping[str, Any] | None = None,
    grouped_events: Mapping[str, Any] | None = None,
    automatic_discards: Mapping[str, Any] | None = None,
    discard_actor_evaluation: Mapping[str, Any] | None = None,
    discard_tile_evaluation: Mapping[str, Any] | None = None,
    reconstructed: Mapping[str, Any] | None = None,
    ground_truth: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    extraction, classification, hand, hand_trace = _hand_stages(
        recognition, ground_truth
    )
    discard, turn = _discard_stage(
        automatic_discards, discard_actor_evaluation, discard_tile_evaluation
    )
    reconstructed_summary = dict((reconstructed or {}).get("summary", {}))
    reconstruction = {
        "status": "generated_only" if reconstructed is not None else "not_evaluable",
        "outcome": "unknown",
        "summary": reconstructed_summary,
        "reason": (
            "a post-freeze raw comparison artifact is required for exactness"
            if reconstructed is not None
            else "no reconstructed artifact was supplied"
        ),
    }
    grouped = list((grouped_events or {}).get("events", []))
    discard_trace = [
        {
            "eventId": value.get("eventId"),
            "timestampSeconds": value.get("timestampSeconds"),
            "actor": value.get("actor"),
            "turnStart": value.get("turnStart"),
            "sourceFrames": {
                key: value.get(key)
                for key in ("beforeImage", "actionImage", "afterImage")
                if value.get(key) is not None
            },
        }
        for value in (automatic_discards or {}).get("events", [])
    ]
    stages = {
        "tileExtraction": extraction,
        "tileClassification": classification,
        "handConstruction": hand,
        "discardConstruction": discard,
        "turnIdentification": turn,
        "haifuReconstruction": reconstruction,
    }
    first_problem = next(
        (
            name
            for name, value in stages.items()
            if value["status"] in {"not_evaluable", "partially_evaluated"}
            or value["outcome"] == "fail"
        ),
        None,
    )
    return {
        "schemaVersion": 1,
        "artifactType": "pipeline_stage_evaluation",
        "roundId": (
            (recognition or {}).get("roundId")
            or (automatic_discards or {}).get("roundId")
        ),
        "evaluationPolicy": {
            "automaticArtifactsUsedWithoutManualCorrection": True,
            "groundTruthUsedForPostFreezeComparisonOnly": True,
            "unknownIsNotCountedAsFailure": True,
            "tileOrderIgnoredForHandMultisetComparison": True,
        },
        "stages": stages,
        "firstUnresolvedOrFailedStage": first_problem,
        "generationFacts": {
            "recognitionObservationCount": len(
                (recognition or {}).get("observations", [])
            ),
            "groupedHandEventCount": len(grouped),
            "automaticDiscardCount": len(
                (automatic_discards or {}).get("events", [])
            ),
        },
        "trace": {
            "tilePredictionDiagnostics": (recognition or {}).get(
                "predictionDiagnostics"
            ),
            "handObservations": hand_trace,
            "groupedHandEvents": grouped,
            "discardEvents": discard_trace,
        },
    }
