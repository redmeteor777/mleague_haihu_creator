from __future__ import annotations

from typing import Any, Mapping


def _box_iou(left: list[int], right: list[int]) -> float:
    x0 = max(left[0], right[0])
    y0 = max(left[1], right[1])
    x1 = min(left[2], right[2])
    y1 = min(left[3], right[3])
    intersection = max(0, x1 - x0) * max(0, y1 - y0)
    left_area = max(0, left[2] - left[0]) * max(0, left[3] - left[1])
    right_area = max(0, right[2] - right[0]) * max(0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union else 0.0


def _shot_color(shot: Mapping[str, Any]) -> str | None:
    value = shot.get("subjectObservation", {}).get("nameplateColor")
    return str(value) if value else None


def _can_join(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    *,
    maximum_time_gap_seconds: float,
    minimum_hand_box_iou: float,
) -> bool:
    gap = float(right.get("startSeconds", 0.0)) - float(left.get("endSeconds", 0.0))
    if gap < 0 or gap > maximum_time_gap_seconds:
        return False
    left_color, right_color = _shot_color(left), _shot_color(right)
    if left_color and right_color and left_color != right_color:
        return False
    left_box = left.get("representative", {}).get("handBox")
    right_box = right.get("representative", {}).get("handBox")
    if not left_box or not right_box:
        return False
    return _box_iou(list(left_box), list(right_box)) >= minimum_hand_box_iou


def group_hand_events(
    shot_index: Mapping[str, Any],
    recognition: Mapping[str, Any],
    *,
    maximum_time_gap_seconds: float = 1.0,
    minimum_hand_box_iou: float = 0.70,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
) -> dict[str, Any]:
    """Merge movement-fragmented hand shots into candidate action events.

    This stage deliberately does not decide the draw or discard. It only
    prevents multiple visual phases of one action from becoming multiple
    mahjong actions downstream.
    """
    if maximum_time_gap_seconds < 0:
        raise ValueError("maximum_time_gap_seconds must be non-negative")
    if not 0.0 <= minimum_hand_box_iou <= 1.0:
        raise ValueError("minimum_hand_box_iou must be between zero and one")
    observations = {
        str(value["observationRef"]): value
        for value in recognition.get("observations", [])
    }
    shots = [
        value
        for value in shot_index.get("shots", [])
        if str(value["shotId"]) in observations
        and (start_seconds is None or float(value.get("startSeconds", 0.0)) >= start_seconds)
        and (end_seconds is None or float(value.get("startSeconds", 0.0)) < end_seconds)
    ]
    shots.sort(key=lambda value: (float(value.get("startSeconds", 0.0)), str(value["shotId"])))

    excluded = []
    groups: list[list[Mapping[str, Any]]] = []
    force_new_group = False
    for shot in shots:
        ref = str(shot["shotId"])
        observation = observations[ref]
        if not observation.get("handCandidates"):
            excluded.append(
                {
                    "observationRef": ref,
                    "reason": "no_hand_hypothesis",
                    "representativeImage": shot.get("representative", {}).get("image"),
                }
            )
            force_new_group = True
        else:
            if not force_new_group and groups and _can_join(
                groups[-1][-1],
                shot,
                maximum_time_gap_seconds=maximum_time_gap_seconds,
                minimum_hand_box_iou=minimum_hand_box_iou,
            ):
                groups[-1].append(shot)
            else:
                groups.append([shot])
            force_new_group = False

    events = []
    for index, group in enumerate(groups, start=1):
        refs = [str(value["shotId"]) for value in group]
        colors = sorted({value for shot in group if (value := _shot_color(shot))})
        nameplate_crops = []
        for shot in group:
            candidates = shot.get("representative", {}).get(
                "nameplateColorCandidates", []
            )
            hand_box = shot.get("representative", {}).get("handBox", [0, 0, 1, 1])
            frame_width_hint = max(1, int(hand_box[2]))
            candidate_width = (
                int(candidates[0]["box"][2]) - int(candidates[0]["box"][0])
                if candidates
                else 0
            )
            if (
                candidates
                and float(candidates[0].get("confidence", 0.0)) >= 0.30
                and candidate_width >= frame_width_hint * 0.19
            ):
                nameplate_crops.append(
                    {
                        "path": shot.get("representative", {}).get("image"),
                        "box": list(candidates[0]["box"]),
                    }
                )
        events.append(
            {
                "eventRef": f"hand-event-{index:04d}",
                "observationRefs": refs,
                "startSeconds": float(group[0].get("startSeconds", 0.0)),
                "endSeconds": float(group[-1].get("endSeconds", 0.0)),
                "shotCount": len(group),
                "nameplateColors": colors,
                "sourceFrames": [
                    value.get("representative", {}).get("image") for value in group
                ],
                "nameplateCrops": nameplate_crops,
            }
        )
    return {
        "schemaVersion": 1,
        "artifactType": "grouped_hand_events",
        "roundId": recognition.get("roundId"),
        "events": events,
        "excludedObservations": excluded,
        "summary": {
            "inputObservationCount": len(shots),
            "eventCount": len(events),
            "mergedObservationCount": sum(max(0, len(value) - 1) for value in groups),
            "excludedObservationCount": len(excluded),
        },
        "groupingConfig": {
            "maximumTimeGapSeconds": maximum_time_gap_seconds,
            "minimumHandBoxIou": minimum_hand_box_iou,
        },
    }
