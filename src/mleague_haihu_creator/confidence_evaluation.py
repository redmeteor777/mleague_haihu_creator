from __future__ import annotations

from collections import Counter
from statistics import median
from typing import Any, Mapping


def _margin(values: list[Mapping[str, Any]], field: str) -> float | None:
    if len(values) < 2:
        return None
    return float(values[0][field]) - float(values[1][field])


def _tile_margins(
    observation: Mapping[str, Any], visible_count: int | None
) -> list[float]:
    if visible_count is None:
        return []
    positions = observation.get("tilePositionCandidates", {}).get(
        str(visible_count), []
    )
    return [
        float(values[1]["score"]) - float(values[0]["score"])
        for values in positions
        if len(values) >= 2
    ]


def _best_count_scores(
    candidates: list[Mapping[str, Any]],
) -> dict[int, float]:
    result: dict[int, float] = {}
    for value in candidates:
        count = int(value.get("visibleTileCount", len(value.get("tiles", []))))
        result[count] = max(result.get(count, float("-inf")), float(value["logScore"]))
    return result


def build_confidence_evaluation(
    recognition: Mapping[str, Any],
    shot_index: Mapping[str, Any],
) -> dict[str, Any]:
    """Describe confidence symptoms without deciding a production review gate.

    Diagnostic tags use intentionally provisional bands. They are only for
    stratifying samples and must not be interpreted as confirmed error labels.
    """
    shots = {str(value["shotId"]): value for value in shot_index.get("shots", [])}
    rows = []
    tag_counts: Counter[str] = Counter()
    for observation in recognition.get("observations", []):
        ref = str(observation["observationRef"])
        shot = shots.get(ref, {})
        candidates = list(observation.get("handCandidates", []))
        subjects = list(observation.get("subjectCandidates", []))
        visible_count = (
            int(candidates[0].get("visibleTileCount", len(candidates[0]["tiles"])))
            if candidates
            else None
        )
        supporting = observation.get("verification", {}).get(
            "countSupportingFrames", {}
        )
        supporting_count = max((int(value) for value in supporting.values()), default=0)
        available_count = len(shot.get("recognitionFrames", []))
        support_ratio = supporting_count / available_count if available_count else 0.0
        hand_margin = _margin(candidates, "logScore")
        subject_margin = _margin(subjects, "logScore")
        tile_margins = _tile_margins(observation, visible_count)
        serialized_count_scores = observation.get("verification", {}).get(
            "countBestLogScores", {}
        )
        count_scores = (
            {int(key): float(value) for key, value in serialized_count_scores.items()}
            if serialized_count_scores
            else _best_count_scores(candidates)
        )
        ordered_count_scores = sorted(count_scores.values(), reverse=True)
        count_margin = (
            ordered_count_scores[0] - ordered_count_scores[1]
            if len(ordered_count_scores) >= 2
            else None
        )
        tags = []
        if not candidates:
            tags.append("no_hand_hypothesis")
        if available_count <= 1:
            tags.append("single_source_frame")
        if available_count >= 3 and support_ratio < 0.5:
            tags.append("low_temporal_alignment_support")
        if hand_margin is not None and hand_margin < 0.005:
            tags.append("flat_hand_candidate_scores")
        if count_margin is not None and count_margin < 0.02:
            tags.append("competing_visible_tile_counts")
        if len(subjects) > 1 and (subject_margin is None or subject_margin < 0.10):
            tags.append("ambiguous_subject")
        if tile_margins and min(tile_margins) < 0.002:
            tags.append("one_or_more_close_tile_positions")
        tag_counts.update(tags)
        box = shot.get("representative", {}).get("handBox")
        rows.append(
            {
                "observationRef": ref,
                "sourceFrameCount": available_count,
                "supportingFrameCount": supporting_count,
                "temporalSupportRatio": round(support_ratio, 6),
                "hasHandHypothesis": bool(candidates),
                "bestVisibleTileCount": visible_count,
                "handCandidateMargin": (
                    round(hand_margin, 6) if hand_margin is not None else None
                ),
                "visibleCountMargin": (
                    round(count_margin, 6) if count_margin is not None else None
                ),
                "subjectCandidateCount": len(subjects),
                "subjectMargin": (
                    round(subject_margin, 6) if subject_margin is not None else None
                ),
                "minimumTilePositionMargin": (
                    round(min(tile_margins), 6) if tile_margins else None
                ),
                "medianTilePositionMargin": (
                    round(median(tile_margins), 6) if tile_margins else None
                ),
                "representativeImage": shot.get("representative", {}).get("image"),
                "handBox": list(box) if box else None,
                "diagnosticTags": tags,
            }
        )
    return {
        "schemaVersion": 1,
        "artifactType": "confidence_evaluation",
        "roundId": recognition.get("roundId"),
        "sampleCount": len(rows),
        "diagnosticTagCounts": dict(sorted(tag_counts.items())),
        "provisionalBands": {
            "minimumTemporalSupportRatio": 0.5,
            "flatHandCandidateMargin": 0.005,
            "competingVisibleCountMargin": 0.02,
            "ambiguousSubjectMargin": 0.10,
            "closeTilePositionMargin": 0.002,
            "note": "sampling labels only; these values do not trigger production review",
        },
        "observations": rows,
    }
