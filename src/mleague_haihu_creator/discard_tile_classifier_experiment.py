from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image

from .artifacts import write_json_atomic
from .automatic_discard_tile_evaluation import (
    _classification_frame,
    _layout,
    _resolve_action_scan,
    compare_discard_tile_predictions_with_raw,
)
from .learned_tile_classifier import TileHogColourSvmClassifier
from .river_tracking import NewRiverTileCandidate, classify_river_tile_candidate
from .tile_classifier import (
    TileGlyphTemplateClassifier,
    TileNormalizedGlyphClassifier,
    TilePrediction,
    TileTemplateClassifier,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _ProbabilityAsDistanceClassifier:
    """Adapt a high-is-good probability classifier to low-is-good distance."""

    def __init__(self, classifier: TileHogColourSvmClassifier) -> None:
        self._classifier = classifier

    def predict(self, rgb: np.ndarray, *, limit: int = 3) -> list[TilePrediction]:
        return [
            TilePrediction(code=value.code, score=1.0 - value.score)
            for value in self._classifier.predict(rgb, limit=limit)
        ]


def classify_discard_tiles_with_template_and_svm(
    automatic: Mapping[str, Any],
    *,
    automatic_path: str | Path,
    template_dir: str | Path,
    model_path: str | Path,
    limit: int = 10,
) -> dict[str, Any]:
    """Run a frozen diagnostic classifier comparison on identical patches."""

    if limit < 1:
        raise ValueError("limit must be positive")
    manual_labels_used = automatic.get("automaticSelection", {}).get(
        "manualLabelsUsed",
        automatic.get("generationPolicy", {}).get("manualLabelsUsed"),
    )
    if manual_labels_used is not False:
        raise ValueError("automatic artifact must explicitly forbid manual labels")

    automatic_path = Path(automatic_path)
    model_path = Path(model_path)
    action_scan = _resolve_action_scan(
        automatic_path, str(automatic["sourceActionScan"])
    )
    frame_root = action_scan.parent
    layout_values = automatic["detectorConfiguration"]["layouts"]
    classifiers = {
        "glyph_template": TileGlyphTemplateClassifier(template_dir),
        "normalized_glyph": TileNormalizedGlyphClassifier(template_dir),
        "face_template": TileTemplateClassifier(template_dir),
        "hog_colour_svm": _ProbabilityAsDistanceClassifier(
            # Diagnostic comparison may intentionally load the pre-migration
            # production artifact.  Normal inference defaults to fail closed.
            TileHogColourSvmClassifier(model_path, require_provenance=False)
        ),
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
        layout = _layout(layout_values[str(event["cameraClass"])])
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
        "artifactType": "diagnostic_discard_tile_classifier_predictions",
        "roundId": automatic.get("roundId"),
        "sourceAutomaticArtifact": str(automatic_path),
        "templateDirectory": str(template_dir),
        "model": {
            "path": str(model_path),
            "sha256": _sha256(model_path),
            "classifier": "TileHogColourSvmClassifier",
            "scoreAdapter": "probability_to_distance",
        },
        "generationPolicy": {
            "rawUsedForGeneration": False,
            "labelledExemplarsUsedForGeneration": True,
            "manualLabelsUsed": False,
            "manualTrainingLabelsUsed": True,
            "classifierSelectedUsingRaw": False,
            "diagnosticClassifierComparison": True,
            "productionPathModified": False,
        },
        "classifiers": list(classifiers),
        "summary": {
            "discardCount": len(rows),
            "classifiedCount": recognized,
            "unavailableCount": len(rows) - recognized,
            "coverage": round(recognized / len(rows), 6) if rows else 0.0,
        },
        "events": rows,
        "manualLabelsUsed": False,
        "automaticEvaluationEligible": False,
        "goalDecisionEligible": False,
    }


def compare_diagnostic_discard_tile_classifiers_with_raw(
    predictions: Mapping[str, Any],
    raw_game: Mapping[str, Any],
    *,
    reference_round_id: str | None = None,
) -> dict[str, Any]:
    result = compare_discard_tile_predictions_with_raw(
        predictions,
        raw_game,
        reference_round_id=reference_round_id,
        allow_labelled_exemplars_for_diagnostic=True,
    )
    result["artifactType"] = "diagnostic_discard_tile_classifier_raw_evaluation"
    result["sourcePredictionArtifact"] = predictions.get("artifactType")
    result["model"] = dict(predictions.get("model", {}))
    result["manualLabelsUsed"] = False
    result["automaticEvaluationEligible"] = True
    result["goalDecisionEligible"] = False
    return result


def write_diagnostic_discard_tile_classifier_predictions(
    automatic: Mapping[str, Any],
    *,
    automatic_path: str | Path,
    template_dir: str | Path,
    model_path: str | Path,
    output_path: str | Path,
    limit: int = 10,
) -> Path:
    return write_json_atomic(
        output_path,
        classify_discard_tiles_with_template_and_svm(
            automatic,
            automatic_path=automatic_path,
            template_dir=template_dir,
            model_path=model_path,
            limit=limit,
        ),
    )


def write_diagnostic_discard_tile_classifier_evaluation(
    predictions: Mapping[str, Any],
    raw_game: Mapping[str, Any],
    output_path: str | Path,
    *,
    reference_round_id: str | None = None,
) -> Path:
    return write_json_atomic(
        output_path,
        compare_diagnostic_discard_tile_classifiers_with_raw(
            predictions,
            raw_game,
            reference_round_id=reference_round_id,
        ),
    )
