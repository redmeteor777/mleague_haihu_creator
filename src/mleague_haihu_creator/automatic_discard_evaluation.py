from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from .artifacts import write_json_atomic
from .reference_round_evaluation import (
    align_actor_sequences,
    decode_reference_round,
    reference_actor_sequences,
    reference_turns,
)


def _is_tsumo_result(log: list[Any]) -> bool:
    if len(log) <= 16 or not isinstance(log[16], list) or not log[16]:
        return False
    result = log[16]
    if result[0] != "和了" or len(result) < 3:
        return False
    details = result[2]
    return (
        isinstance(details, list)
        and len(details) >= 2
        and details[0] == details[1]
    )


def _reference_discard_actors(log: list[Any]) -> list[int]:
    """Resolve a unique actor sequence without greedy call attachment."""

    dealer = int(log[0][0])
    sequences = reference_actor_sequences(log, dealer=dealer)
    if _is_tsumo_result(log):
        sequences = [value[:-1] for value in sequences]
    unique = {tuple(value) for value in sequences}
    if len(unique) != 1:
        raise ValueError(
            "raw round does not resolve to one discard actor sequence"
        )
    return list(next(iter(unique)))


def compare_automatic_discards_with_raw(
    automatic: Mapping[str, Any],
    raw_game: Mapping[str, Any],
    *,
    reference_round_id: str | None = None,
) -> dict[str, Any]:
    manual_labels_used = automatic.get("automaticSelection", {}).get(
        "manualLabelsUsed",
        automatic.get("generationPolicy", {}).get("manualLabelsUsed"),
    )
    if manual_labels_used is not False:
        raise ValueError("automatic artifact must explicitly forbid manual labels")
    round_id = automatic.get("roundId")
    raw_round_id = reference_round_id or round_id
    round_value = next(
        (
            value
            for value in raw_game.get("rounds", [])
            if value.get("roundId") == raw_round_id
        ),
        None,
    )
    if round_value is None:
        raise ValueError(f"raw game has no round {raw_round_id!r}")
    decoded = decode_reference_round(round_value)
    expected_actors = _reference_discard_actors(decoded)
    try:
        reference = [
            value
            for value in reference_turns(decoded)
            if value["discard"] is not None
        ]
    except ValueError:
        reference = []
    events = list(automatic.get("events", []))
    actors = [int(value["actor"]) for value in events]
    has_turn_starts = bool(reference) and bool(events) and all(
        value.get("turnStart", {}).get("kind") in {"draw", "call"}
        for value in events
    )
    start_kinds = (
        [str(value["turnStart"]["kind"]) for value in events]
        if has_turn_starts
        else []
    )
    expected_start_kinds = [str(value["kind"]) for value in reference]
    alignment = align_actor_sequences(actors, expected_actors)
    rows = []
    exact = 0
    start_exact = 0
    for automatic_index, reference_index in alignment:
        automatic_actor = (
            None if automatic_index is None else actors[automatic_index]
        )
        reference_actor = (
            None
            if reference_index is None
            else expected_actors[reference_index]
        )
        matches = (
            automatic_index is not None
            and reference_index is not None
            and automatic_actor == reference_actor
        )
        exact += int(matches)
        automatic_start = (
            None
            if not has_turn_starts or automatic_index is None
            else start_kinds[automatic_index]
        )
        reference_start = (
            None
            if not has_turn_starts or reference_index is None
            else expected_start_kinds[reference_index]
        )
        start_matches = (
            has_turn_starts
            and automatic_index is not None
            and reference_index is not None
            and automatic_start == reference_start
        )
        start_exact += int(start_matches)
        rows.append(
            {
                "automaticIndex": automatic_index,
                "referenceIndex": reference_index,
                "automaticActor": automatic_actor,
                "referenceActor": reference_actor,
                "exact": matches,
                "automaticStartKind": automatic_start,
                "referenceStartKind": reference_start,
                "startKindExact": start_matches if has_turn_starts else None,
            }
        )
    automatic_counts = [actors.count(value) for value in range(4)]
    reference_counts = [expected_actors.count(value) for value in range(4)]
    actor_all_exact = (
        len(events) == len(expected_actors)
        and exact == len(expected_actors)
        and len(alignment) == len(expected_actors)
    )
    all_exact = actor_all_exact and (
        not has_turn_starts or start_exact == len(expected_actors)
    )
    return {
        "schemaVersion": 1,
        "artifactType": "automatic_discard_raw_evaluation",
        "roundId": round_id,
        "referenceRoundId": raw_round_id,
        "sourceAutomaticArtifact": automatic.get("artifactType"),
        "referenceGameId": raw_game.get("gameId"),
        "comparisonPolicy": {
            "rawUsedForGeneration": False,
            "rawUsedPostFreezeForEvaluation": True,
            "manualLabelsUsedForGeneration": False,
        },
        "manualLabelsUsed": False,
        "automaticEvaluationEligible": (
            automatic.get("automaticEvaluationEligible") is True
        ),
        "goalDecisionEligible": False,
        "automatic": {
            "discardCount": len(events),
            "perSeatDiscardCount": automatic_counts,
        },
        "reference": {
            "discardCount": len(expected_actors),
            "perSeatDiscardCount": reference_counts,
        },
        "comparison": {
            "discardCountExact": len(events) == len(expected_actors),
            "perSeatDiscardCountExact": automatic_counts == reference_counts,
            "actorSequenceExactCount": exact,
            "actorSequenceTotal": len(expected_actors),
            "actorSequenceExact": actor_all_exact,
            "startKindCompared": has_turn_starts,
            "startKindExactCount": start_exact if has_turn_starts else None,
            "startKindTotal": len(expected_actors) if has_turn_starts else None,
            "startKindExact": (
                start_exact == len(expected_actors) if has_turn_starts else None
            ),
            "rows": rows,
        },
        "status": "exact_match" if all_exact else "mismatch",
    }


def write_automatic_discard_raw_evaluation(
    automatic: Mapping[str, Any],
    raw_game: Mapping[str, Any],
    output_path: str | Path,
    *,
    reference_round_id: str | None = None,
) -> Path:
    return write_json_atomic(
        output_path,
        compare_automatic_discards_with_raw(
            automatic,
            raw_game,
            reference_round_id=reference_round_id,
        ),
    )
