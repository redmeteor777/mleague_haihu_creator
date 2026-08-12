from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image

from .artifacts import write_json_atomic
from .scene_scan import analyze_frame


def _resolve_image(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def _motion_mask(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    delta = np.max(
        np.abs(right.astype(np.int16) - left.astype(np.int16)), axis=2
    )
    return delta >= 24


def _yellow_back_mask(rgb: np.ndarray) -> np.ndarray:
    red = rgb[:, :, 0].astype(np.float32)
    green = rgb[:, :, 1].astype(np.float32)
    blue = rgb[:, :, 2].astype(np.float32)
    return (
        (red > 130)
        & (green > 90)
        & (red > blue * 1.50)
        & (green > blue * 1.25)
    )


def _centroid_y(mask: np.ndarray) -> float | None:
    rows = np.nonzero(mask)[0]
    if not len(rows):
        return None
    return float(rows.mean() / mask.shape[0])


def measure_pickup_evidence(
    event: Mapping[str, Any], *, image_root: str | Path
) -> dict[str, Any]:
    """Measure wall-contact and handward transport without deciding a draw."""

    by_role = {
        str(value.get("role")): value
        for value in event.get("evidence", [])
        if isinstance(value, Mapping)
    }
    if not {"before", "action", "after"} <= by_role.keys():
        return {
            "featureStatus": "incomplete_evidence",
            "strongPickupCandidate": False,
        }
    root = Path(image_root)
    paths = [
        _resolve_image(root, str(by_role[role]["image"]))
        for role in ("before", "action", "after")
    ]
    frames = [_rgb(path) for path in paths]
    table_flags = [
        analyze_frame(index, float(index), path).scene_class == "table"
        for index, path in enumerate(paths)
    ]
    height, width = frames[0].shape[:2]
    box = (
        slice(round(0.03 * height), round(0.55 * height)),
        slice(round(0.03 * width), round(0.97 * width)),
    )
    before, action, after = [value[box] for value in frames]
    entering_motion = _motion_mask(before, action)
    leaving_motion = _motion_mask(action, after)
    yellow = _yellow_back_mask(before)
    contact = entering_motion & yellow
    contact_pixels = int(np.count_nonzero(contact))
    yellow_pixels = int(np.count_nonzero(yellow))
    contact_fraction = contact_pixels / max(yellow_pixels, 1)
    entering_y = _centroid_y(entering_motion)
    leaving_y = _centroid_y(leaving_motion)
    transport_delta = (
        None
        if entering_y is None or leaving_y is None
        else leaving_y - entering_y
    )

    # This deliberately produces a strong *candidate*, not a confirmed draw.
    # The thresholds select broad motion that touches the yellow wall and then
    # proceeds toward the player's lower hand area.  Validation on untouched
    # video is required before automatic promotion is allowed.
    strong = (
        all(table_flags)
        and contact_pixels >= 750
        and contact_fraction >= 0.06
        and transport_delta is not None
        and transport_delta >= 0.0
    )
    return {
        "featureStatus": "measured",
        "tableSceneAllRoles": all(table_flags),
        "yellowWallContactPixels": contact_pixels,
        "yellowWallContactFraction": round(contact_fraction, 6),
        "enteringMotionCentroidY": (
            None if entering_y is None else round(entering_y, 6)
        ),
        "leavingMotionCentroidY": (
            None if leaving_y is None else round(leaving_y, 6)
        ),
        "handwardTransportDeltaY": (
            None if transport_delta is None else round(transport_delta, 6)
        ),
        "strongPickupCandidate": strong,
        "automaticallyPromotable": False,
    }


def classify_draw_pickup_evidence(
    coarse: Mapping[str, Any],
    refined: Mapping[str, Any],
    *,
    coarse_image_root: str | Path,
    refined_image_root: str | Path,
) -> dict[str, Any]:
    """Attach pickup features to coarse and refined motion candidates."""

    for source in (coarse, refined):
        if source.get("manualLabelsUsed") is not False:
            raise ValueError("draw candidate artifacts must forbid manual labels")
    events: list[dict[str, Any]] = []
    for source_name, source, root in (
        ("coarse_8fps", coarse, coarse_image_root),
        ("refined_30fps", refined, refined_image_root),
    ):
        for value in source.get("events", []):
            features = measure_pickup_evidence(value, image_root=root)
            events.append(
                {
                    "searchWindowRef": value.get("searchWindowRef"),
                    "sourceEventRef": value.get("eventRef"),
                    "source": source_name,
                    "timestampSeconds": value.get("timestampSeconds"),
                    "evidence": value.get("evidence", []),
                    "pickupEvidence": features,
                    "observationStatus": (
                        "strong_candidate"
                        if features.get("strongPickupCandidate") is True
                        else "candidate"
                    ),
                }
            )
    strong_count = sum(
        value["pickupEvidence"].get("strongPickupCandidate") is True
        for value in events
    )
    return {
        "schemaVersion": 1,
        "artifactType": "automatic_draw_pickup_evidence_candidates",
        "roundId": coarse.get("roundId"),
        "events": events,
        "summary": {
            "motionCandidateCount": len(events),
            "featureCompleteCount": sum(
                value["pickupEvidence"].get("featureStatus") == "measured"
                for value in events
            ),
            "strongPickupCandidateCount": strong_count,
            "automaticallyPromotableCount": 0,
            "status": "candidates_only",
        },
        "thresholds": {
            "yellowWallContactPixels": 750,
            "yellowWallContactFraction": 0.06,
            "minimumHandwardTransportDeltaY": 0.0,
        },
        "limitations": [
            "strong candidates are not confirmed draws",
            "thresholds have not passed untouched-video validation",
            "wall contact can also be caused by an arm crossing the wall",
        ],
        "manualLabelsUsed": False,
        "automaticEvaluationEligible": True,
    }


def write_draw_pickup_evidence(
    coarse: Mapping[str, Any],
    refined: Mapping[str, Any],
    *,
    coarse_image_root: str | Path,
    refined_image_root: str | Path,
    output_path: str | Path,
) -> Path:
    return write_json_atomic(
        output_path,
        classify_draw_pickup_evidence(
            coarse,
            refined,
            coarse_image_root=coarse_image_root,
            refined_image_root=refined_image_root,
        ),
    )
