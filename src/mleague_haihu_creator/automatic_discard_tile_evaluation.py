from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image

from .artifacts import write_json_atomic
from .reference_round_evaluation import (
    decode_reference_round,
    normalize_tile,
    reference_turns,
)
from .river_tracking import (
    NewRiverTileCandidate,
    RiverLayout,
    classify_river_tile_candidate,
)
from .tile_classifier import (
    TileGlyphTemplateClassifier,
    TileNormalizedGlyphClassifier,
    TileTemplateClassifier,
)


def _resolve_action_scan(automatic_path: Path, value: str) -> Path:
    candidate = Path(value)
    if candidate.exists():
        return candidate
    relative = automatic_path.parent / candidate
    if relative.exists():
        return relative
    raise FileNotFoundError(candidate)


def _layout(value: Mapping[str, Any]) -> RiverLayout:
    return RiverLayout(
        change_roi=tuple(float(item) for item in value["changeRoi"]),
        patch_padding=tuple(float(item) for item in value["patchPadding"]),
        patch_padding_variants=tuple(
            tuple(float(item) for item in variant)
            for variant in value.get("patchPaddingVariants", [])
        ),
        exclusions=tuple(
            tuple(float(item) for item in box)
            for box in value.get("exclusions", [])
        ),
        reject_roi_border=bool(value.get("rejectRoiBorder", False)),
    )


def _classification_frame(event: Mapping[str, Any]) -> Mapping[str, Any] | None:
    evidence = list(event.get("evidence", []))
    for preferred in ("confirmation", "after"):
        for value in evidence:
            if value.get("role") == preferred:
                return value
    return None


def classify_automatic_discard_tiles(
    automatic: Mapping[str, Any],
    *,
    automatic_path: str | Path,
    template_dir: str | Path,
    limit: int = 10,
) -> dict[str, Any]:
    """Classify frozen river candidates without raw or labelled exemplars."""
    if limit < 1:
        raise ValueError("limit must be positive")
    manual_labels_used = automatic.get("automaticSelection", {}).get(
        "manualLabelsUsed",
        automatic.get("generationPolicy", {}).get("manualLabelsUsed"),
    )
    if manual_labels_used is not False:
        raise ValueError("automatic artifact must explicitly forbid manual labels")

    automatic_path = Path(automatic_path)
    action_scan = _resolve_action_scan(
        automatic_path, str(automatic["sourceActionScan"])
    )
    frame_root = action_scan.parent
    layout_values = automatic["detectorConfiguration"]["layouts"]
    classifiers = {
        "glyph_template": TileGlyphTemplateClassifier(template_dir),
        "normalized_glyph": TileNormalizedGlyphClassifier(template_dir),
        "face_template": TileTemplateClassifier(template_dir),
    }
    rows = []
    recognized = 0
    for index, event in enumerate(automatic.get("events", [])):
        candidate_value = event.get("changeCandidate")
        frame_value = _classification_frame(event)
        row: dict[str, Any] = {
            "discardIndex": index,
            "eventRef": event.get("eventRef"),
            "timestampSeconds": event.get("timestampSeconds"),
            "actor": (
                event.get("actor")
                if event.get("actor") is not None
                else (
                    event.get("actorCandidates", [None])[0]
                    if len(event.get("actorCandidates", [])) == 1
                    else None
                )
            ),
            "predictions": {},
        }
        if candidate_value is None:
            row["recognitionStatus"] = "unavailable"
            row["unavailableReason"] = "no_persistent_tile_candidate"
            rows.append(row)
            continue
        if frame_value is None:
            row["recognitionStatus"] = "unavailable"
            row["unavailableReason"] = "no_stable_after_frame"
            rows.append(row)
            continue

        image_path = frame_root / str(frame_value["image"])
        with Image.open(image_path) as image:
            rgb = np.asarray(image.convert("RGB"))
        candidate = NewRiverTileCandidate(
            box=tuple(int(item) for item in candidate_value["box"]),
            changed_pixels=int(candidate_value["changedPixels"]),
            fill_ratio=float(candidate_value["fillRatio"]),
            score=float(candidate_value["score"]),
        )
        camera_class = str(event["cameraClass"])
        layout = _layout(layout_values[camera_class])
        patch_boxes: list[list[int]] = []
        for name, classifier in classifiers.items():
            classified = classify_river_tile_candidate(
                rgb,
                candidate,
                layout,
                classifier,
                limit=limit,
            )
            if not patch_boxes:
                patch_boxes = [list(value) for value in classified.patch_boxes]
            row["predictions"][name] = [
                {
                    "tile": int(value.code),
                    "score": round(float(value.score), 6),
                    "quarterTurns": int(value.quarter_turns),
                }
                for value in classified.predictions
            ]
        row["recognitionStatus"] = "classified"
        row["classificationFrame"] = {
            "role": frame_value["role"],
            "image": str(image_path),
        }
        row["changeCandidate"] = dict(candidate_value)
        row["patchBoxes"] = patch_boxes
        recognized += 1
        rows.append(row)

    return {
        "schemaVersion": 1,
        "artifactType": "automatic_discard_tile_predictions",
        "roundId": automatic.get("roundId"),
        "sourceAutomaticArtifact": str(automatic_path),
        "templateDirectory": str(template_dir),
        "generationPolicy": {
            "rawUsedForGeneration": False,
            "labelledExemplarsUsedForGeneration": False,
            "manualLabelsUsed": False,
            "classifierSelectedUsingRaw": False,
        },
        "classifiers": list(classifiers),
        "summary": {
            "discardCount": len(rows),
            "classifiedCount": recognized,
            "unavailableCount": len(rows) - recognized,
            "coverage": round(recognized / len(rows), 6) if rows else 0.0,
        },
        "events": rows,
    }


def compare_discard_tile_predictions_with_raw(
    predictions: Mapping[str, Any],
    raw_game: Mapping[str, Any],
    *,
    reference_round_id: str | None = None,
    allow_labelled_exemplars_for_diagnostic: bool = False,
) -> dict[str, Any]:
    policy = predictions.get("generationPolicy", {})
    if (
        policy.get("rawUsedForGeneration") is not False
        or policy.get("manualLabelsUsed") is not False
        or policy.get("classifierSelectedUsingRaw") is not False
    ):
        raise ValueError("tile predictions are not eligible for automatic evaluation")
    labelled_exemplars = policy.get("labelledExemplarsUsedForGeneration")
    diagnostic_labelled_model = (
        allow_labelled_exemplars_for_diagnostic
        and labelled_exemplars is True
        and policy.get("diagnosticClassifierComparison") is True
        and policy.get("productionPathModified") is False
    )
    if labelled_exemplars is not False and not diagnostic_labelled_model:
        raise ValueError("labelled exemplars require explicit diagnostic mode")
    raw_round_id = reference_round_id or predictions.get("roundId")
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
    reference = [
        value
        for value in reference_turns(decode_reference_round(round_value))
        if value["discard"] is not None
    ]
    events = list(predictions.get("events", []))
    if len(events) != len(reference):
        raise ValueError(
            "tile prediction rows must preserve the complete discard sequence "
            f"({len(events)} != {len(reference)})"
        )
    classifiers = list(predictions.get("classifiers", []))
    metrics: dict[str, Any] = {}
    rows = []
    for index, (event, expected) in enumerate(zip(events, reference, strict=True)):
        if event.get("actor") != expected["actor"]:
            raise ValueError(f"discard actor mismatch at index {index}")
        expected_tile = int(expected["discard"])
        comparison: dict[str, Any] = {}
        for name in classifiers:
            candidates = [
                normalize_tile(int(value["tile"]))
                for value in event.get("predictions", {}).get(name, [])
            ]
            if candidates:
                comparison[name] = {
                    "candidates": candidates[:10],
                    "top1": expected_tile == candidates[0],
                    "top3": expected_tile in candidates[:3],
                    "top10": expected_tile in candidates[:10],
                }
        rows.append(
            {
                "discardIndex": index,
                "actor": int(expected["actor"]),
                "referenceTile": expected_tile,
                "recognitionStatus": event.get("recognitionStatus"),
                "comparison": comparison,
            }
        )
    for name in classifiers:
        eligible_rows = [
            row for row in rows if name in row["comparison"]
        ]
        total = len(rows)
        eligible = len(eligible_rows)
        top1 = sum(row["comparison"][name]["top1"] for row in eligible_rows)
        top3 = sum(row["comparison"][name]["top3"] for row in eligible_rows)
        top10 = sum(row["comparison"][name]["top10"] for row in eligible_rows)
        metrics[name] = {
            "totalDiscardCount": total,
            "classifiedCount": eligible,
            "coverage": round(eligible / total, 6) if total else 0.0,
            "top1ExactCount": top1,
            "top1AccuracyOnClassified": round(top1 / eligible, 6) if eligible else 0.0,
            "top1EndToEndRate": round(top1 / total, 6) if total else 0.0,
            "top3ExactCount": top3,
            "top3AccuracyOnClassified": round(top3 / eligible, 6) if eligible else 0.0,
            "top10ExactCount": top10,
            "top10AccuracyOnClassified": round(top10 / eligible, 6) if eligible else 0.0,
        }
    return {
        "schemaVersion": 1,
        "artifactType": "automatic_discard_tile_raw_evaluation",
        "roundId": predictions.get("roundId"),
        "referenceRoundId": raw_round_id,
        "referenceGameId": raw_game.get("gameId"),
        "comparisonPolicy": {
            "rawUsedForGeneration": False,
            "rawUsedPostFreezeForEvaluation": True,
            "manualLabelsUsedForGeneration": False,
            "manualTrainingLabelsUsed": bool(
                policy.get("manualTrainingLabelsUsed", False)
            ),
            "diagnosticOnly": diagnostic_labelled_model,
            "redFivesComparedAsNormalFives": True,
        },
        "metrics": metrics,
        "rows": rows,
    }


def write_automatic_discard_tile_predictions(
    automatic: Mapping[str, Any],
    *,
    automatic_path: str | Path,
    template_dir: str | Path,
    output_path: str | Path,
    limit: int = 10,
) -> Path:
    return write_json_atomic(
        output_path,
        classify_automatic_discard_tiles(
            automatic,
            automatic_path=automatic_path,
            template_dir=template_dir,
            limit=limit,
        ),
    )


def write_automatic_discard_tile_raw_evaluation(
    predictions: Mapping[str, Any],
    raw_game: Mapping[str, Any],
    output_path: str | Path,
    *,
    reference_round_id: str | None = None,
) -> Path:
    return write_json_atomic(
        output_path,
        compare_discard_tile_predictions_with_raw(
            predictions,
            raw_game,
            reference_round_id=reference_round_id,
        ),
    )
