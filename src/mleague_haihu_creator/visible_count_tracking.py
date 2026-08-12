from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Mapping


def _count_scores(observation: Mapping[str, Any]) -> dict[int, float]:
    raw = observation.get("verification", {}).get("countBestLogScores", {})
    return {
        int(count): float(score) / int(count)
        for count, score in raw.items()
        if int(count) > 0
    }


def track_visible_counts(
    *,
    events_artifact: Mapping[str, Any],
    class_artifact: Mapping[str, Any],
    recognition_artifacts: Iterable[Mapping[str, Any]],
    class_to_player: Mapping[str, int],
) -> dict[str, Any]:
    """Record image-level face-count candidates without changing rule state.

    A short detected row can be caused by occlusion, cropping or a false ROI.
    It is therefore an observation only.  Logical concealed counts and calls
    are derived later from validated turn/meld sequence evidence.
    """
    observations: dict[str, Mapping[str, Any]] = {}
    for artifact in recognition_artifacts:
        for value in artifact.get("observations", []):
            observations[str(value["observationRef"])] = value
    classes = {
        str(value["eventRef"]): str(value["plateClass"])
        for value in class_artifact.get("events", [])
    }
    by_player: dict[int, list[dict[str, Any]]] = defaultdict(list)
    unassigned: list[str] = []
    for event in events_artifact.get("events", []):
        event_ref = str(event["eventRef"])
        plate_class = classes.get(event_ref)
        if plate_class not in class_to_player:
            unassigned.append(event_ref)
            continue
        by_count: dict[int, dict[str, Any]] = {}
        for ref in event.get("observationRefs", []):
            observation = observations.get(str(ref))
            if observation is None:
                continue
            for count, score in _count_scores(observation).items():
                candidate = {
                    "observedFaceCount": count,
                    "score": score,
                    "observationRef": str(ref),
                }
                previous = by_count.get(count)
                if previous is None or score > float(previous["score"]):
                    by_count[count] = candidate
        candidates = sorted(
            by_count.values(), key=lambda value: float(value["score"]), reverse=True
        )
        selected = candidates[0] if candidates else None
        by_player[int(class_to_player[plate_class])].append(
            {
                "eventRef": event_ref,
                "startSeconds": float(event["startSeconds"]),
                "observedFaceCount": (
                    int(selected["observedFaceCount"]) if selected else None
                ),
                "observationRef": selected["observationRef"] if selected else None,
                "observedFaceCountCandidates": [
                    {
                        "count": int(value["observedFaceCount"]),
                        "score": round(float(value["score"]), 6),
                        "observationRef": value["observationRef"],
                    }
                    for value in candidates
                ],
                "status": "observation_only" if selected else "needs_review",
            }
        )

    players: list[dict[str, Any]] = []
    count_changes: list[dict[str, Any]] = []
    for player, events in sorted(by_player.items()):
        previous: dict[str, Any] | None = None
        for event in events:
            if (
                previous is not None
                and previous["observedFaceCount"] is not None
                and event["observedFaceCount"] is not None
                and previous["observedFaceCount"] != event["observedFaceCount"]
            ):
                count_changes.append(
                    {
                        "player": player,
                        "beforeEventRef": previous["eventRef"],
                        "eventRef": event["eventRef"],
                        "fromObservedFaceCount": previous["observedFaceCount"],
                        "toObservedFaceCount": event["observedFaceCount"],
                        "reasonCode": "observed_count_change",
                        "stateMutationAllowed": False,
                    }
                )
            previous = event
        players.append(
            {
                "player": player,
                "status": "observation_only",
                "events": events,
            }
        )

    return {
        "schemaVersion": 2,
        "artifactType": "visible_count_observations",
        "roundId": events_artifact.get("roundId"),
        "players": players,
        "observedCountChanges": count_changes,
        "unassignedEventRefs": unassigned,
        "scoreNormalization": "countBestLogScore / observedFaceCount",
        "stateMutationAllowed": False,
        "limitations": [
            "observed face counts do not determine logical concealed counts",
            "observed count drops do not create chi, pon or kan events",
        ],
    }
