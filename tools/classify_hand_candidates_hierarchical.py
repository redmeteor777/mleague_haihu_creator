from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from decimal import Decimal, ROUND_FLOOR
from functools import partial
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from mleague_haihu_creator.hand_band import (  # noqa: E402
    ALL_OUTPUT_CLASSES,
    build_hand_band_model_input_for_angle,
    build_hand_band_model_input_from_path,
    load_hierarchical_artifact,
    predict_hierarchy,
)
from mleague_haihu_creator.hand_angle_router import (  # noqa: E402
    route_physical_nameplate_angle,
)
from mleague_haihu_creator.hand_angle_participant_gate import (  # noqa: E402
    load_catalog_by_recording_minute,
    load_confirmed_left_handed_players,
    resolve_participant_angle_gate,
)
from mleague_haihu_creator.hand_angle_upper_router import (  # noqa: E402
    route_participant_nameplate_angle,
)
from mleague_haihu_creator.season_profile import get_season_profile  # noqa: E402


HIGH_CONFIDENCE_MINIMUM = 0.95
ANGLE_A_EARLY_ACCEPT_MINIMUM = 0.50
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})
ANGLE_SUFFIXED_CLASSES = tuple(
    f"{band}_{suffix}"
    for band in (*ALL_OUTPUT_CLASSES[:5], "exclude")
    for suffix in ("a", "b")
)
DESTINATION_BANDS = (*ALL_OUTPUT_CLASSES, "unresolved")
ANGLE_DESTINATION_BANDS = (*ANGLE_SUFFIXED_CLASSES, "not_a_hand", "unresolved")
NORMAL_COUNT_BANDS = frozenset(ALL_OUTPUT_CLASSES[:5])
ANGLE_STRATEGIES = (
    "nameplate",
    "roi_cascade",
    "participant_roi_cascade",
    "participant_nameplate",
)
DEFAULT_CHECKPOINT_INTERVAL = 500
CHECKPOINT_FILENAME = "hierarchical_predictions.checkpoint.json"
FINAL_FILENAME = "hierarchical_predictions.json"


def _confidence_group(confidence: object, *, bin_width_percent: int) -> str:
    if bin_width_percent < 1 or 100 % bin_width_percent != 0:
        raise ValueError("confidence bin width must be positive and divide 100")
    if confidence is None:
        return "confidence_unavailable"
    value = Decimal(str(confidence))
    if value < 0 or value > 1:
        raise ValueError(f"confidence outside 0..1: {confidence}")
    if value == 1:
        lower = 100 - bin_width_percent
    else:
        percent = value * Decimal(100)
        lower = int(
            (percent / Decimal(bin_width_percent)).to_integral_value(
                rounding=ROUND_FLOOR
            )
        ) * bin_width_percent
    return f"confidence_{lower:02d}_{lower + bin_width_percent:02d}"


def _confidence_group_names(bin_width_percent: int) -> tuple[str, ...]:
    if bin_width_percent < 1 or 100 % bin_width_percent != 0:
        raise ValueError("confidence bin width must be positive and divide 100")
    return tuple(
        f"confidence_{lower:02d}_{lower + bin_width_percent:02d}"
        for lower in range(0, 100, bin_width_percent)
    ) + ("confidence_unavailable",)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _prepare_destination_directories(
    output_root: Path,
    *,
    destination_groups: tuple[str, ...],
    destination_bands: tuple[str, ...],
    clear_existing: bool,
) -> None:
    for group in destination_groups:
        group_root = output_root / group
        if clear_existing and group_root.exists():
            shutil.rmtree(group_root)
        for band in destination_bands:
            (group_root / band).mkdir(parents=True, exist_ok=True)


def _load_artifact(path: Path) -> dict[str, object]:
    return load_hierarchical_artifact(path)


def _predict_for_angle(
    rgb: object, *, artifact: dict[str, object], angle_class: str
) -> dict[str, object]:
    try:
        model_input = build_hand_band_model_input_for_angle(
            rgb, angle_class=angle_class
        )
        return predict_hierarchy(artifact, model_input)
    except ValueError as error:
        return {
            "status": "needs_review",
            "predictedBand": None,
            "pathConfidence": None,
            "selectedStageProbabilities": [],
            "stages": {},
            "reason": f"model_input_failed:{error}",
        }


def _is_acceptable_normal_for_angle_routing(prediction: dict[str, object]) -> bool:
    confidence = prediction.get("pathConfidence")
    return (
        prediction.get("predictedBand") in NORMAL_COUNT_BANDS
        and confidence is not None
        and float(confidence) >= ANGLE_A_EARLY_ACCEPT_MINIMUM
    )


def _fallback_hypothesis(
    angle_a: dict[str, object], angle_b: dict[str, object]
) -> tuple[str, dict[str, object]]:
    def rank(item: tuple[str, dict[str, object]]) -> tuple[float, bool]:
        angle, prediction = item
        confidence = prediction.get("pathConfidence")
        return (-1.0 if confidence is None else float(confidence), angle == "angle_a")

    return max((("angle_a", angle_a), ("angle_b", angle_b)), key=rank)


def _run_roi_cascade(
    rgb: object, *, artifact: dict[str, object]
) -> tuple[str, dict[str, object], dict[str, object]]:
    angle_a_prediction = _predict_for_angle(
        rgb, artifact=artifact, angle_class="angle_a"
    )
    angle_b_evaluated = not _is_acceptable_normal_for_angle_routing(
        angle_a_prediction
    )
    if not angle_b_evaluated:
        selected_angle, prediction = "angle_a", angle_a_prediction
        selection_reason = "angle_a_normal_at_early_accept_threshold"
        angle_b_prediction = None
    else:
        angle_b_prediction = _predict_for_angle(
            rgb, artifact=artifact, angle_class="angle_b"
        )
        if _is_acceptable_normal_for_angle_routing(angle_b_prediction):
            selected_angle, prediction = "angle_b", angle_b_prediction
            selection_reason = "angle_b_normal_at_early_accept_threshold"
        else:
            selected_angle, prediction = _fallback_hypothesis(
                angle_a_prediction, angle_b_prediction
            )
            selection_reason = "neither_angle_high_confidence_normal"
    fields = {
        "angleClass": selected_angle,
        "angleConfidence": prediction.get("pathConfidence"),
        "angleReasonCode": selection_reason,
        "angleEvidence": None,
        "angleAEvaluated": True,
        "angleBEvaluated": angle_b_evaluated,
        "angleHypotheses": {
            "angle_a": angle_a_prediction,
            "angle_b": angle_b_prediction,
        },
    }
    return selected_angle, prediction, fields


def _predict_candidate(
    path: Path,
    *,
    artifact: dict[str, object],
    angle_profile: object,
    output_root: Path,
    angle_aware: bool,
    angle_strategy: str,
    destination_bands: tuple[str, ...],
    participant_catalog: dict[str, tuple[str, tuple[str, ...]]] | None = None,
    confirmed_left_handed_players: frozenset[str] | None = None,
    confidence_bin_width_percent: int | None = None,
) -> dict[str, object]:
    from PIL import Image
    import numpy as np

    angle_fields: dict[str, object] = {}
    if not angle_aware:
        prediction = predict_hierarchy(
            artifact, build_hand_band_model_input_from_path(path)
        )
        if prediction["predictedBand"] is None:
            destination_group = "needs_review"
            destination_band = "unresolved"
        else:
            destination_band = str(prediction["predictedBand"])
            destination_group = (
                "high_confidence"
                if float(prediction["pathConfidence"]) >= HIGH_CONFIDENCE_MINIMUM
                else "needs_review"
            )
    else:
        with Image.open(path) as source:
            rgb = np.asarray(source.convert("RGB"))
        if angle_strategy == "participant_nameplate":
            assert participant_catalog is not None
            assert confirmed_left_handed_players is not None
            routed = route_participant_nameplate_angle(
                rgb,
                candidate_name=path.name,
                catalog=participant_catalog,
                confirmed_left_handed_players=confirmed_left_handed_players,
                profile=angle_profile,
            )
            gate = routed.participant_gate
            participant_fields = {
                "status": gate.status,
                "sourceVideo": gate.source_video,
                "players": list(gate.players),
                "leftHandedPlayers": list(gate.left_handed_players),
                "angleBPossible": gate.angle_b_possible,
                "reason": gate.reason,
            }
            selected_angle = routed.angle_class
            nameplate = routed.nameplate_result
            angle_fields = {
                "angleClass": selected_angle,
                "angleConfidence": routed.confidence,
                "angleReasonCode": routed.reason_code,
                "angleEvidence": (
                    asdict(nameplate.evidence) if nameplate is not None else None
                ),
                "angleAEvaluated": (
                    nameplate.evidence.angle_a_evaluated
                    if nameplate is not None
                    else False
                ),
                "angleBEvaluated": (
                    nameplate.evidence.angle_b_evaluated
                    if nameplate is not None
                    else False
                ),
                "participantGate": participant_fields,
            }
            if selected_angle == "not_a_hand":
                prediction = {
                    "status": "needs_review",
                    "predictedBand": "not_a_hand",
                    "pathConfidence": None,
                    "selectedStageProbabilities": [],
                    "stages": {},
                    "reason": f"camera_angle_not_resolved:{routed.reason_code}",
                }
            else:
                prediction = _predict_for_angle(
                    rgb, artifact=artifact, angle_class=selected_angle
                )
        elif angle_strategy == "participant_roi_cascade":
            assert participant_catalog is not None
            assert confirmed_left_handed_players is not None
            gate = resolve_participant_angle_gate(
                path.name,
                catalog=participant_catalog,
                confirmed_left_handed_players=confirmed_left_handed_players,
            )
            participant_fields = {
                "status": gate.status,
                "sourceVideo": gate.source_video,
                "players": list(gate.players),
                "leftHandedPlayers": list(gate.left_handed_players),
                "angleBPossible": gate.angle_b_possible,
                "reason": gate.reason,
            }
            if gate.status != "resolved":
                selected_angle = "not_a_hand"
                prediction = {
                    "status": "needs_review",
                    "predictedBand": "not_a_hand",
                    "pathConfidence": None,
                    "selectedStageProbabilities": [],
                    "stages": {},
                    "reason": "participant_catalog_not_resolved",
                }
                angle_fields = {
                    "angleClass": selected_angle,
                    "angleConfidence": None,
                    "angleReasonCode": "participant_catalog_not_resolved",
                    "angleEvidence": None,
                    "angleAEvaluated": False,
                    "angleBEvaluated": False,
                    "angleHypotheses": None,
                    "participantGate": participant_fields,
                }
            elif gate.angle_b_possible is False:
                prediction = _predict_for_angle(
                    rgb, artifact=artifact, angle_class="angle_a"
                )
                selected_angle = "angle_a"
                angle_fields = {
                    "angleClass": selected_angle,
                    "angleConfidence": prediction.get("pathConfidence"),
                    "angleReasonCode": "participant_catalog_excludes_angle_b",
                    "angleEvidence": None,
                    "angleAEvaluated": True,
                    "angleBEvaluated": False,
                    "angleHypotheses": {"angle_a": prediction, "angle_b": None},
                    "participantGate": participant_fields,
                }
            else:
                selected_angle, prediction, angle_fields = _run_roi_cascade(
                    rgb, artifact=artifact
                )
                angle_fields["participantGate"] = participant_fields
        elif angle_strategy == "roi_cascade":
            selected_angle, prediction, angle_fields = _run_roi_cascade(
                rgb, artifact=artifact
            )
        else:
            angle_result = route_physical_nameplate_angle(rgb, profile=angle_profile)
            angle_fields = {
                "angleClass": angle_result.angle_class,
                "angleConfidence": angle_result.confidence,
                "angleReasonCode": angle_result.reason_code,
                "angleEvidence": asdict(angle_result.evidence),
                "angleAEvaluated": angle_result.evidence.angle_a_evaluated,
                "angleBEvaluated": angle_result.evidence.angle_b_evaluated,
            }
            selected_angle = angle_result.angle_class
            if selected_angle == "not_a_hand":
                prediction = {
                    "status": "needs_review",
                    "predictedBand": "not_a_hand",
                    "pathConfidence": None,
                    "selectedStageProbabilities": [],
                    "stages": {},
                    "reason": "camera_angle_not_resolved",
                }
            else:
                prediction = _predict_for_angle(
                    rgb, artifact=artifact, angle_class=selected_angle
                )
        if prediction["predictedBand"] is None:
            destination_group = "needs_review"
            destination_band = "unresolved"
        else:
            predicted_band = str(prediction["predictedBand"])
            if predicted_band == "not_a_hand":
                destination_band = "not_a_hand"
            else:
                suffix = "a" if selected_angle == "angle_a" else "b"
                destination_band = f"{predicted_band}_{suffix}"
            confidence = prediction.get("pathConfidence")
            destination_group = (
                "high_confidence"
                if confidence is not None
                and float(confidence) >= HIGH_CONFIDENCE_MINIMUM
                else "needs_review"
            )
    if confidence_bin_width_percent is not None:
        destination_group = _confidence_group(
            prediction.get("pathConfidence"),
            bin_width_percent=confidence_bin_width_percent,
        )
    if destination_band not in destination_bands:
        raise ValueError(f"unsupported destination band: {destination_band}")
    destination = output_root / destination_group / destination_band / path.name
    return {
        "sourceImage": path.resolve().as_posix(),
        "sourceSha256": _sha256(path),
        **angle_fields,
        **prediction,
        "destinationBand": destination_band,
        "destinationGroup": destination_group,
        "outputImage": destination.resolve().as_posix(),
    }


def classify_candidates(
    *,
    input_dir: Path,
    output_root: Path,
    model_path: Path,
    angle_aware: bool = True,
    copy_sources: bool = True,
    workers: int = 1,
    limit: int | None = None,
    angle_strategy: str = "nameplate",
    video_catalog_path: Path | None = None,
    player_attributes_path: Path | None = None,
    confidence_bin_width_percent: int | None = None,
    checkpoint_interval: int | None = DEFAULT_CHECKPOINT_INTERVAL,
) -> dict[str, object]:
    if workers < 1:
        raise ValueError("workers must be positive")
    if angle_strategy not in ANGLE_STRATEGIES:
        raise ValueError(f"unsupported angle strategy: {angle_strategy}")
    if confidence_bin_width_percent is not None:
        _confidence_group_names(confidence_bin_width_percent)
    if checkpoint_interval is not None and checkpoint_interval < 1:
        raise ValueError("checkpoint interval must be positive")
    if not copy_sources and checkpoint_interval is not None:
        raise ValueError("checkpointing is supported only for copy_sources=True")
    participant_catalog = None
    confirmed_left_handed_players = None
    if angle_strategy in {"participant_roi_cascade", "participant_nameplate"}:
        if video_catalog_path is None or player_attributes_path is None:
            raise ValueError(
                "participant_roi_cascade requires video catalog and player attributes"
            )
        participant_catalog = load_catalog_by_recording_minute(video_catalog_path)
        confirmed_left_handed_players = load_confirmed_left_handed_players(
            player_attributes_path
        )
    all_paths = tuple(
        path
        for path in sorted(input_dir.iterdir(), key=lambda item: item.name)
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    paths = all_paths if limit is None else all_paths[:limit]
    if not paths:
        raise ValueError(f"input directory has no images: {input_dir}")
    artifact = _load_artifact(model_path)
    angle_profile = get_season_profile("2025-26").broadcast_vision.angle_geometry
    destination_bands = ANGLE_DESTINATION_BANDS if angle_aware else DESTINATION_BANDS
    destination_groups = (
        _confidence_group_names(confidence_bin_width_percent)
        if confidence_bin_width_percent is not None
        else ("high_confidence", "needs_review")
    )
    checkpoint_path = output_root / CHECKPOINT_FILENAME
    final_path = output_root / FINAL_FILENAME
    model_sha256 = _sha256(model_path)
    input_paths = [path.resolve().as_posix() for path in paths]
    checkpoint_identity = {
        "inputDir": input_dir.resolve().as_posix(),
        "inputPaths": input_paths,
        "modelPath": model_path.resolve().as_posix(),
        "modelSha256": model_sha256,
        "angleAware": angle_aware,
        "angleStrategy": angle_strategy if angle_aware else None,
        "confidenceBinWidthPercent": confidence_bin_width_percent,
        "checkpointInterval": checkpoint_interval,
        "sourceMutationPolicy": "copy_only" if copy_sources else "move",
    }
    records: list[dict[str, object]] = []
    prediction_seconds = 0.0
    materialization_seconds = 0.0
    resumed_from_count = 0
    if copy_sources and checkpoint_path.is_file():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint.get("artifactType") != (
            "hierarchical_hand_band_candidate_classification_checkpoint"
        ):
            raise ValueError("checkpoint has an unexpected artifactType")
        for key, expected in checkpoint_identity.items():
            if checkpoint.get(key) != expected:
                raise ValueError(f"checkpoint identity mismatch: {key}")
        loaded_records = checkpoint.get("records")
        if not isinstance(loaded_records, list):
            raise ValueError("checkpoint records must be a list")
        if checkpoint.get("completedCount") != len(loaded_records):
            raise ValueError("checkpoint completedCount does not match records")
        if len(loaded_records) > len(paths):
            raise ValueError("checkpoint contains more records than inputs")
        seen_destinations: set[Path] = set()
        for index, record in enumerate(loaded_records):
            if record.get("sourceImage") != input_paths[index]:
                raise ValueError(f"checkpoint source order mismatch at index {index}")
            source = paths[index]
            expected_sha256 = str(record.get("sourceSha256", ""))
            if _sha256(source) != expected_sha256:
                raise ValueError(f"checkpoint source hash mismatch: {source}")
            destination = Path(str(record.get("outputImage", "")))
            if destination in seen_destinations:
                raise ValueError(f"duplicate checkpoint destination: {destination}")
            seen_destinations.add(destination)
            if not destination.is_file() or _sha256(destination) != expected_sha256:
                raise ValueError(f"checkpoint output missing or changed: {destination}")
        records = [dict(record) for record in loaded_records]
        timing = checkpoint.get("timingSeconds", {})
        prediction_seconds = float(timing.get("prediction", 0.0))
        materialization_seconds = float(timing.get("materialization", 0.0))
        resumed_from_count = len(records)
        _prepare_destination_directories(
            output_root,
            destination_groups=destination_groups,
            destination_bands=destination_bands,
            clear_existing=False,
        )
    elif copy_sources:
        if final_path.exists():
            raise FileExistsError(f"final artifact already exists: {final_path}")
        _prepare_destination_directories(
            output_root,
            destination_groups=destination_groups,
            destination_bands=destination_bands,
            clear_existing=True,
        )
    predictor = partial(
        _predict_candidate,
        artifact=artifact,
        angle_profile=angle_profile,
        output_root=output_root,
        angle_aware=angle_aware,
        angle_strategy=angle_strategy,
        destination_bands=destination_bands,
        participant_catalog=participant_catalog,
        confirmed_left_handed_players=confirmed_left_handed_players,
        confidence_bin_width_percent=confidence_bin_width_percent,
    )
    executor = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        if copy_sources:
            assert checkpoint_interval is not None
            completed = len(records)
            seen_destinations = {
                Path(str(record["outputImage"])) for record in records
            }
            while completed < len(paths):
                batch_paths = paths[
                    completed : min(completed + checkpoint_interval, len(paths))
                ]
                prediction_started = time.perf_counter()
                predictions = (
                    executor.map(predictor, batch_paths)
                    if executor
                    else map(predictor, batch_paths)
                )
                batch_records = list(predictions)
                prediction_seconds += time.perf_counter() - prediction_started
                batch_destinations = [
                    Path(str(record["outputImage"])) for record in batch_records
                ]
                if len(batch_destinations) != len(set(batch_destinations)):
                    raise ValueError("duplicate destination paths within checkpoint batch")
                overlap = seen_destinations.intersection(batch_destinations)
                if overlap:
                    raise ValueError(f"duplicate destination paths: {len(overlap)}")
                materialization_started = time.perf_counter()
                for record in batch_records:
                    source = Path(str(record["sourceImage"]))
                    destination = Path(str(record["outputImage"]))
                    shutil.copy2(source, destination)
                materialization_seconds += (
                    time.perf_counter() - materialization_started
                )
                records.extend(batch_records)
                seen_destinations.update(batch_destinations)
                completed = len(records)
                checkpoint_payload = {
                    "schemaVersion": 1,
                    "artifactType": (
                        "hierarchical_hand_band_candidate_classification_checkpoint"
                    ),
                    "status": "in_progress",
                    "manualLabelsUsed": True,
                    "automaticEvaluationEligible": False,
                    "goalDecisionEligible": False,
                    **checkpoint_identity,
                    "completedCount": completed,
                    "totalCount": len(paths),
                    "timingSeconds": {
                        "prediction": round(prediction_seconds, 6),
                        "materialization": round(materialization_seconds, 6),
                    },
                    "records": records,
                }
                _write_json_atomic(checkpoint_path, checkpoint_payload)
                print(f"checkpointed {completed}/{len(paths)}", flush=True)
        else:
            prediction_started = time.perf_counter()
            predictions = executor.map(predictor, paths) if executor else map(predictor, paths)
            records = list(predictions)
            prediction_seconds = time.perf_counter() - prediction_started
            destinations = [Path(str(record["outputImage"])) for record in records]
            duplicate_destinations = len(destinations) - len(set(destinations))
            if duplicate_destinations:
                raise ValueError(f"duplicate destination paths: {duplicate_destinations}")
            materialization_started = time.perf_counter()
            _prepare_destination_directories(
                output_root,
                destination_groups=destination_groups,
                destination_bands=destination_bands,
                clear_existing=True,
            )
            for record in records:
                source = Path(str(record["sourceImage"]))
                destination = Path(str(record["outputImage"]))
                shutil.move(str(source), destination)
            materialization_seconds = time.perf_counter() - materialization_started
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    group_counts = {
        group: {
            band: sum(
                record["destinationGroup"] == group
                and record["destinationBand"] == band
                for record in records
            )
            for band in destination_bands
        }
        for group in destination_groups
    }
    payload: dict[str, object] = {
        "schemaVersion": 1,
        "artifactType": "hierarchical_hand_band_candidate_classification",
        "manualLabelsUsed": True,
        "automaticEvaluationEligible": False,
        "goalDecisionEligible": False,
        "modelPath": model_path.resolve().as_posix(),
        "modelSha256": model_sha256,
        "inputCount": len(paths),
        "availableInputCount": len(all_paths),
        "inputLimit": limit,
        "sourceRemainingCount": sum(
            path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            for path in input_dir.iterdir()
        ),
        "outputCount": len(records),
        "sourceMutationPolicy": "copy_only" if copy_sources else "move",
        "angleAware": angle_aware,
        "angleRouter": (
            "route_physical_nameplate_angle"
            if angle_aware and angle_strategy == "nameplate"
            else None
        ),
        "angleStrategy": angle_strategy if angle_aware else None,
        "videoCatalogPath": (
            video_catalog_path.resolve().as_posix()
            if video_catalog_path is not None
            else None
        ),
        "playerAttributesPath": (
            player_attributes_path.resolve().as_posix()
            if player_attributes_path is not None
            else None
        ),
        "angleProfileVersion": angle_profile.profile_version if angle_aware else None,
        "workers": workers,
        "checkpointInterval": checkpoint_interval,
        "resumedFromCount": resumed_from_count,
        "timingSeconds": {
            "prediction": round(prediction_seconds, 6),
            "materialization": round(materialization_seconds, 6),
            "total": round(prediction_seconds + materialization_seconds, 6),
        },
        "angleEvaluationCounts": {
            "angleAEvaluated": sum(
                bool(record.get("angleAEvaluated"))
                for record in records
            ),
            "angleBEvaluated": sum(
                bool(record.get("angleBEvaluated"))
                for record in records
            ),
        },
        "participantGateCounts": {
            "resolved": sum(
                record.get("participantGate", {}).get("status") == "resolved"
                for record in records
            ),
            "unresolved": sum(
                record.get("participantGate", {}).get("status") == "unresolved"
                for record in records
            ),
            "angleBPossible": sum(
                record.get("participantGate", {}).get("angleBPossible") is True
                for record in records
            ),
            "angleBExcluded": sum(
                record.get("participantGate", {}).get("angleBPossible") is False
                for record in records
            ),
        },
        "confidencePolicy": "minimum_selected_probability_along_path",
        "minimumPathConfidenceInclusive": HIGH_CONFIDENCE_MINIMUM,
        "confidenceBinWidthPercent": confidence_bin_width_percent,
        "angleRoutingNormalMinimum": (
            ANGLE_A_EARLY_ACCEPT_MINIMUM
            if angle_aware and angle_strategy == "roi_cascade"
            else None
        ),
        "countsByDestinationAndBand": group_counts,
        "records": records,
        "limitations": [
            "the models were trained from manually labelled images",
            "count_1_2 has no training samples and cannot be predicted",
            "prediction accuracy has not been evaluated",
            (
                "the image-only nameplate angle router is used without the production participant/handedness gate"
                if angle_strategy == "nameplate"
                else "the ROI cascade threshold is diagnostic and has not been validated on independent ground truth"
                if angle_strategy in {"roi_cascade", "participant_roi_cascade"}
                else "the participant/nameplate router has not been evaluated on independent ground truth"
            ),
        ],
    }
    _write_json_atomic(final_path, payload)
    if checkpoint_path.exists():
        checkpoint_path.unlink()
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--angle-strategy", choices=ANGLE_STRATEGIES, default="nameplate"
    )
    parser.add_argument("--video-catalog", type=Path)
    parser.add_argument("--player-attributes", type=Path)
    parser.add_argument("--confidence-bin-width-percent", type=int)
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=DEFAULT_CHECKPOINT_INTERVAL,
    )
    args = parser.parse_args()
    payload = classify_candidates(
        input_dir=args.input_dir.resolve(),
        output_root=args.output_root.resolve(),
        model_path=args.model.resolve(),
        workers=args.workers,
        limit=args.limit,
        angle_strategy=args.angle_strategy,
        video_catalog_path=(
            args.video_catalog.resolve() if args.video_catalog is not None else None
        ),
        player_attributes_path=(
            args.player_attributes.resolve()
            if args.player_attributes is not None
            else None
        ),
        confidence_bin_width_percent=args.confidence_bin_width_percent,
        checkpoint_interval=args.checkpoint_interval,
    )
    print(
        json.dumps(
            {
                "inputCount": payload["inputCount"],
                "sourceRemainingCount": payload["sourceRemainingCount"],
                "outputCount": payload["outputCount"],
                "timingSeconds": payload["timingSeconds"],
                "angleEvaluationCounts": payload["angleEvaluationCounts"],
                "participantGateCounts": payload["participantGateCounts"],
                "countsByDestinationAndBand": payload[
                    "countsByDestinationAndBand"
                ],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
