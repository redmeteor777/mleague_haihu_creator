from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from .artifacts import write_json_atomic


def compare_discard_motion_timestamps(
    automatic: Mapping[str, Any],
    reviewed_timeline: Mapping[str, Any],
    *,
    maximum_delta_seconds: float = 2.0,
) -> dict[str, Any]:
    """Compare ordered motion candidates with a diagnostic reviewed timeline.

    The reviewed timeline is never a generation input.  This evaluator is
    deliberately marked unusable for goal decisions because its reference may
    contain manual judgments.
    """

    if automatic.get("manualLabelsUsed") is not False:
        raise ValueError("automatic artifact must explicitly forbid manual labels")
    if maximum_delta_seconds <= 0:
        raise ValueError("maximum_delta_seconds must be positive")

    events = sorted(
        automatic.get("events", []),
        key=lambda value: float(value["timestampSeconds"]),
    )
    reference_turns = [
        value
        for value in reviewed_timeline.get("turns", [])
        if value.get("end", {}).get("kind") == "discard"
        and value.get("end", {}).get("observedAt") is not None
    ]
    rows = []
    for index in range(max(len(events), len(reference_turns))):
        event = events[index] if index < len(events) else None
        turn = reference_turns[index] if index < len(reference_turns) else None
        candidate_time = (
            None if event is None else float(event["timestampSeconds"])
        )
        reference_time = (
            None if turn is None else float(turn["end"]["observedAt"])
        )
        delta = (
            None
            if candidate_time is None or reference_time is None
            else abs(candidate_time - reference_time)
        )
        rows.append(
            {
                "index": index,
                "eventRef": None if event is None else event.get("eventRef"),
                "candidateTimestampSeconds": candidate_time,
                "referenceTimestampSeconds": reference_time,
                "absoluteDeltaSeconds": None if delta is None else round(delta, 6),
                "withinTolerance": (
                    False if delta is None else delta <= maximum_delta_seconds
                ),
            }
        )

    deltas = [
        float(value["absoluteDeltaSeconds"])
        for value in rows
        if value["absoluteDeltaSeconds"] is not None
    ]
    count_exact = len(events) == len(reference_turns)
    all_within = count_exact and all(value["withinTolerance"] for value in rows)
    return {
        "schemaVersion": 1,
        "artifactType": "discard_motion_reviewed_timeline_evaluation",
        "roundId": automatic.get("roundId"),
        "evaluationPolicy": {
            "referencePurpose": "post_generation_diagnostic_only",
            "reviewedReferenceUsed": True,
            "referenceUsedForGeneration": False,
            "usableForGoalDecision": False,
            "maximumDeltaSeconds": maximum_delta_seconds,
        },
        "automatic": {"eventCount": len(events)},
        "reference": {"discardCount": len(reference_turns)},
        "comparison": {
            "countExact": count_exact,
            "orderedWithinToleranceCount": sum(
                value["withinTolerance"] for value in rows
            ),
            "orderedAllWithinTolerance": all_within,
            "meanAbsoluteDeltaSeconds": (
                None if not deltas else round(sum(deltas) / len(deltas), 6)
            ),
            "maximumAbsoluteDeltaSeconds": (
                None if not deltas else round(max(deltas), 6)
            ),
            "rows": rows,
        },
        "status": "diagnostic_match" if all_within else "diagnostic_mismatch",
    }


def write_discard_motion_timestamp_evaluation(
    automatic: Mapping[str, Any],
    reviewed_timeline: Mapping[str, Any],
    output_path: str | Path,
    *,
    maximum_delta_seconds: float = 2.0,
) -> Path:
    return write_json_atomic(
        output_path,
        compare_discard_motion_timestamps(
            automatic,
            reviewed_timeline,
            maximum_delta_seconds=maximum_delta_seconds,
        ),
    )
