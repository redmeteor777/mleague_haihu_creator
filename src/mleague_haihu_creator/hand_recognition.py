from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol

import numpy as np
import cv2
from PIL import Image

from .hand_band import (
    build_hand_band_model_input_from_path,
    expected_counts_from_prediction,
    predict_hierarchy,
)
from .review import ReviewImage, ReviewItem
from .subject_tracking import resolve_subject
from .tile_classifier import TilePrediction
from .tile_faces import (
    MINIMUM_ROW_GEOMETRY_SCORE,
    VALID_CONCEALED_TILE_COUNTS,
    detect_row_geometry_multi_angle,
    rectify_hand_row,
    split_hand_tiles,
)


class TileClassifier(Protocol):
    def predict(self, rgb: np.ndarray, *, limit: int = 3) -> list[TilePrediction]: ...


def _normalize_tile(tile: int) -> int:
    return {51: 15, 52: 25, 53: 35}.get(tile, tile)


def _serialize_position_candidates(
    values: tuple[tuple[int, tuple[tuple[TilePrediction, ...], ...]], ...],
) -> dict[str, list[list[dict[str, object]]]]:
    return {
        str(count): [
            [
                {"tile": prediction.code, "score": round(prediction.score, 6)}
                for prediction in position
            ]
            for position in positions
        ]
        for count, positions in values
    }


@dataclass(frozen=True)
class RecognizedHandCandidate:
    tiles: tuple[int, ...]
    log_score: float
    visible_tile_count: int

    def to_dict(self) -> dict[str, object]:
        return {
            "tiles": list(self.tiles),
            "logScore": round(self.log_score, 6),
            "visibleTileCount": self.visible_tile_count,
        }


@dataclass(frozen=True)
class HandRecognition:
    observation_ref: str
    source_frames: tuple[Path, ...]
    candidates: tuple[RecognizedHandCandidate, ...]
    subject_log_scores: tuple[tuple[int, float], ...]
    status: str
    reasons: tuple[str, ...]
    count_support: tuple[tuple[int, int], ...]
    count_best_log_scores: tuple[tuple[int, float], ...]
    position_candidates: tuple[
        tuple[int, tuple[tuple[TilePrediction, ...], ...]], ...
    ]
    review_item: ReviewItem | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "observationRef": self.observation_ref,
            "sourceFrames": [str(path) for path in self.source_frames],
            "handCandidates": [value.to_dict() for value in self.candidates],
            # Keep the classifier's position-level evidence as well as the
            # globally combined hands.  This distinguishes a tile that was
            # never recognized from one that merely fell outside the bounded
            # hand-candidate beam, and gives a reviewer a precise target.
            "tilePositionCandidates": _serialize_position_candidates(
                self.position_candidates
            ),
            "subjectCandidates": [
                {"player": player, "logScore": round(score, 6)}
                for player, score in self.subject_log_scores
            ],
            "verification": {
                "status": self.status,
                "reasons": list(self.reasons),
                "countSupportingFrames": {
                    str(count): support for count, support in self.count_support
                },
                "countBestLogScores": {
                    str(count): round(score, 6)
                    for count, score in self.count_best_log_scores
                },
            },
        }


def aggregate_position_predictions(
    frames: Iterable[Iterable[Iterable[TilePrediction]]],
    *,
    limit: int = 3,
    missing_penalty: float = 1.5,
) -> tuple[tuple[TilePrediction, ...], ...]:
    """Aggregate top-k tile distances across observations of one hand row."""
    values = tuple(tuple(tuple(position) for position in frame) for frame in frames)
    if not values:
        raise ValueError("at least one prediction frame is required")
    count = len(values[0])
    if count == 0 or any(len(frame) != count for frame in values):
        raise ValueError("prediction frames must have the same non-zero tile count")
    aggregated: list[tuple[TilePrediction, ...]] = []
    for position in range(count):
        codes = {
            prediction.code
            for frame in values
            for prediction in frame[position]
        }
        scored = []
        for code in codes:
            distances = []
            for frame in values:
                by_code = {value.code: value.score for value in frame[position]}
                distances.append(by_code.get(code, missing_penalty))
            scored.append(TilePrediction(code, float(np.median(distances))))
        aggregated.append(tuple(sorted(scored, key=lambda item: item.score)[:limit]))
    return tuple(aggregated)


def build_hand_candidates(
    positions: tuple[tuple[TilePrediction, ...], ...],
    *,
    base_log_score: float = 0.0,
    limit: int = 32,
) -> tuple[RecognizedHandCandidate, ...]:
    if limit < 1:
        raise ValueError("hand candidate limit must be positive")
    if not positions or any(not values for values in positions):
        raise ValueError("every tile position requires a candidate")
    partial: list[tuple[tuple[int, ...], float]] = [((), base_log_score)]
    for predictions in positions:
        expanded: list[tuple[tuple[int, ...], float]] = []
        for tiles, score in partial:
            for prediction in predictions:
                next_tiles = (*tiles, prediction.code)
                normalized = [_normalize_tile(tile) for tile in next_tiles]
                if any(normalized.count(tile) > 4 for tile in set(normalized)):
                    continue
                expanded.append((next_tiles, score - prediction.score))
        deduplicated: dict[tuple[int, ...], tuple[tuple[int, ...], float]] = {}
        for tiles, score in expanded:
            key = tuple(sorted(tiles))
            current = deduplicated.get(key)
            if current is None or score > current[1]:
                deduplicated[key] = (tiles, score)
        partial = sorted(
            deduplicated.values(), key=lambda item: item[1], reverse=True
        )[:limit]
        if not partial:
            break
    return tuple(
        RecognizedHandCandidate(tuple(sorted(tiles)), score, len(positions))
        for tiles, score in partial
    )


def retain_candidates_per_visible_count(
    candidates_by_count: Mapping[int, Iterable[RecognizedHandCandidate]],
    *,
    limit: int,
) -> tuple[RecognizedHandCandidate, ...]:
    """Apply a global limit without letting short rows erase other counts."""
    if limit < 1:
        raise ValueError("hand candidate limit must be positive")
    ranked = {
        count: sorted(values, key=lambda value: value.log_score, reverse=True)
        for count, values in candidates_by_count.items()
        if values
    }
    if not ranked:
        return ()
    counts = sorted(ranked)
    quota = max(1, limit // len(counts))
    selected: list[RecognizedHandCandidate] = []
    selected_ids: set[int] = set()
    for count in counts:
        for value in ranked[count][:quota]:
            if len(selected) == limit:
                return tuple(selected)
            selected.append(value)
            selected_ids.add(id(value))
    remainder = sorted(
        (
            value
            for values in ranked.values()
            for value in values
            if id(value) not in selected_ids
        ),
        key=lambda value: value.log_score,
        reverse=True,
    )
    selected.extend(remainder[: max(0, limit - len(selected))])
    return tuple(sorted(selected, key=lambda value: value.log_score, reverse=True))


def _extract_predictions_by_count(
    paths: Iterable[Path],
    *,
    counts: tuple[int, ...],
    classifier: TileClassifier,
    tile_candidate_limit: int,
    observation_ref: str | None = None,
    minimum_alignment_score: float = 0.90,
    temporal_alignment: str = "row-ecc",
) -> dict[int, tuple[list[tuple[tuple[TilePrediction, ...], ...]], list[float]]]:
    rectified_rows: list[np.ndarray] = []
    row_geometry_scores: list[float] = []
    rectified_source_indices: list[int] = []
    for path_index, path in enumerate(paths):
        with Image.open(path) as source:
            rgb = np.asarray(source.convert("RGB"))
        # BUG-062: detect_row_geometry's Hough line-slope filter only
        # accepted angle-A's slope sign, so frames from the mirrored
        # angle-B camera position rarely produced any geometry at all.
        # detect_row_geometry_multi_angle also tries the sign-flipped range
        # and keeps whichever scores higher; measured on angle-B calibration
        # data this raised seed-detection from 6/40 to 40/40 with no
        # regression observed on angle-A (tmp/claim_manifest_template_matching_multi_angle.json).
        geometry = detect_row_geometry_multi_angle(rgb, expected_tile_counts=counts)
        if geometry is None or geometry.score < MINIMUM_ROW_GEOMETRY_SCORE:
            continue
        # BUG-061: extend_row_geometry widened the tight detection toward
        # detect_hand_row's broad box unconditionally, with no check for
        # whether the hand actually has a gap to rescue. This investigation
        # found no case where the extension helped and several where it
        # introduced excess margin and rectification distortion, so the tight
        # geometry is used as-is.
        rectified = rectify_hand_row(rgb, geometry)
        rectified_rows.append(rectified)
        row_geometry_scores.append(geometry.score)
        rectified_source_indices.append(path_index)

    if temporal_alignment == "independent":
        # Each frame has already been rectified from its own detected rack
        # edges.  Splitting that row independently tolerates local tile motion
        # during sorting; whole-row ECC cannot represent those local changes.
        aligned = tuple(
            (row, 1.0, index) for index, row in enumerate(rectified_rows)
        )
    elif temporal_alignment == "row-ecc":
        aligned = _align_rectified_rows(
            rectified_rows, minimum_score=minimum_alignment_score
        )
    else:
        raise ValueError("temporal_alignment must be 'independent' or 'row-ecc'")
    frames: dict[int, list[tuple[tuple[TilePrediction, ...], ...]]] = {
        count: [] for count in counts
    }
    geometry_scores: dict[int, list[float]] = {count: [] for count in counts}
    set_context = getattr(classifier, "set_prediction_context", None)
    for rectified, alignment_score, source_index in aligned:
        original_source_index = rectified_source_indices[source_index]
        for count in counts:
            try:
                tiles = split_hand_tiles(rectified, count)
            except ValueError:
                continue
            # A speculative low-count geometry can occasionally place a
            # block boundary at the rectified image edge.  Such a hypothesis
            # is invalid, but must not abort recognition of the other counts.
            if len(tiles) != count or any(
                tile.size == 0 or tile.shape[0] == 0 or tile.shape[1] == 0
                for tile in tiles
            ):
                continue
            prediction_rows = []
            for position, tile in enumerate(tiles):
                if set_context is not None:
                    set_context(
                        {
                            "observationRef": observation_ref,
                            "sourceFrameIndex": original_source_index,
                            "sourceFrame": str(paths[original_source_index]),
                            "visibleTileCountHypothesis": count,
                            "tilePosition": position,
                            "alignmentScore": round(
                                float(alignment_score), 8
                            ),
                        }
                    )
                prediction_rows.append(
                    tuple(
                        classifier.predict(
                            tile, limit=tile_candidate_limit
                        )
                    )
                )
            predictions = tuple(prediction_rows)
            if any(not values for values in predictions):
                continue
            frames[count].append(predictions)
            geometry_scores[count].append(row_geometry_scores[source_index])
    return {
        count: (frames[count], geometry_scores[count])
        for count in counts
        if frames[count]
    }


def _align_rectified_rows(
    rows: Iterable[np.ndarray],
    *,
    minimum_score: float = 0.90,
) -> tuple[tuple[np.ndarray, float, int], ...]:
    """Align one stable hand shot before position-wise tile aggregation."""
    values = tuple(rows)
    if not values:
        return ()
    if not 0.0 <= minimum_score <= 1.0:
        raise ValueError("minimum alignment score must be from 0 to 1")
    # The observation artifact orders recognition frames by quality, so the
    # first row is the sharpest/most reliable reference for registration.
    reference_index = 0
    reference = values[reference_index]
    reference_gray = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    aligned: list[tuple[np.ndarray, float, int]] = []
    for index, row in enumerate(values):
        resized = cv2.resize(
            row,
            (reference.shape[1], reference.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
        if index == reference_index:
            aligned.append((resized, 1.0, index))
            continue
        moving_gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        warp = np.eye(2, 3, dtype=np.float32)
        try:
            score, warp = cv2.findTransformECC(
                reference_gray,
                moving_gray,
                warp,
                cv2.MOTION_AFFINE,
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5),
            )
            registered = cv2.warpAffine(
                resized,
                warp,
                (reference.shape[1], reference.shape[0]),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
        except cv2.error:
            score = 0.0
            registered = resized
        if float(score) >= minimum_score:
            aligned.append((registered, float(score), index))
    return tuple(aligned)


def write_hand_extraction_trace(
    *,
    observation_ref: str,
    frame_paths: Iterable[str | Path],
    expected_tile_counts: Iterable[int],
    output_dir: str | Path,
) -> dict[str, Any]:
    """Persist diagnostic crops without feeding them back into recognition."""
    counts = tuple(dict.fromkeys(int(value) for value in expected_tile_counts))
    root = Path(output_dir)
    safe_ref = re.sub(r"[^0-9A-Za-z_.-]+", "_", observation_ref)
    observation_dir = root / safe_ref
    rows = []
    for frame_index, source_path in enumerate(
        (Path(value) for value in frame_paths)
    ):
        with Image.open(source_path) as source:
            rgb = np.asarray(source.convert("RGB"))
        # BUG-062: see the matching comment in _extract_predictions_by_count.
        geometry = detect_row_geometry_multi_angle(rgb, expected_tile_counts=counts)
        row_geometry_detected = (
            geometry is not None
            and geometry.score >= MINIMUM_ROW_GEOMETRY_SCORE
        )
        frame_row: dict[str, Any] = {
            "sourceFrameIndex": frame_index,
            "sourceFrame": str(source_path),
            "rowGeometryDetected": row_geometry_detected,
            "splits": [],
        }
        if not row_geometry_detected:
            rows.append(frame_row)
            continue
        # BUG-061: see the matching comment above for why the unconditional
        # extend_row_geometry widening was removed.
        rectified = rectify_hand_row(rgb, geometry)
        frame_row["rowGeometryScore"] = round(float(geometry.score), 6)
        for count in counts:
            split: dict[str, Any] = {
                "visibleTileCount": count,
                "status": "unavailable",
                "tileCrops": [],
            }
            try:
                tiles = split_hand_tiles(rectified, count)
            except ValueError as exc:
                split["reason"] = str(exc)
                frame_row["splits"].append(split)
                continue
            if len(tiles) != count or any(tile.size == 0 for tile in tiles):
                split["reason"] = "invalid tile count or empty crop"
                frame_row["splits"].append(split)
                continue
            crop_paths = []
            count_dir = observation_dir / f"count_{count:02d}"
            count_dir.mkdir(parents=True, exist_ok=True)
            for position, tile in enumerate(tiles):
                path = (
                    count_dir
                    / f"frame_{frame_index:03d}_position_{position:02d}.png"
                )
                Image.fromarray(tile).save(path)
                crop_paths.append(str(path))
            split["status"] = "available"
            split["tileCrops"] = crop_paths
            frame_row["splits"].append(split)
        rows.append(frame_row)
    return {
        "artifactType": "hand_tile_extraction_trace",
        "observationRef": observation_ref,
        "diagnosticOnly": True,
        "usedAsRecognitionInput": False,
        "frames": rows,
    }


def recognize_hand_frames(
    *,
    observation_ref: str,
    frame_paths: Iterable[str | Path],
    classifier: TileClassifier,
    expected_tile_counts: Iterable[int] = VALID_CONCEALED_TILE_COUNTS,
    subject_candidates: Iterable[int] = range(4),
    subject_confidence: float = 0.0,
    tile_candidate_limit: int = 3,
    hand_candidate_limit: int = 32,
    inferred_margin: float = 0.15,
    minimum_alignment_score: float = 0.90,
    temporal_alignment: str = "row-ecc",
) -> HandRecognition:
    paths = tuple(Path(path) for path in frame_paths)
    if not observation_ref or not paths:
        raise ValueError("observation_ref and frame paths are required")
    counts = tuple(dict.fromkeys(int(value) for value in expected_tile_counts))
    if not counts or any(value not in VALID_CONCEALED_TILE_COUNTS for value in counts):
        raise ValueError("expected_tile_counts contains an invalid count")
    by_count: dict[int, tuple[tuple[TilePrediction, ...], ...]] = {}
    geometry_quality: dict[int, float] = {}
    support: dict[int, int] = {}
    extracted = _extract_predictions_by_count(
        paths,
        counts=counts,
        classifier=classifier,
        tile_candidate_limit=tile_candidate_limit,
        observation_ref=observation_ref,
        minimum_alignment_score=minimum_alignment_score,
        temporal_alignment=temporal_alignment,
    )
    for count, (predictions, geometry_scores) in extracted.items():
        by_count[count] = aggregate_position_predictions(
            predictions, limit=tile_candidate_limit
        )
        geometry_quality[count] = float(np.median(geometry_scores))
        support[count] = len(predictions)

    reasons = [
        f"tested visible tile counts: {list(counts)}",
        f"counts with fitted rows: {sorted(by_count)}",
    ]
    subject_values = tuple(sorted(set(int(value) for value in subject_candidates)))
    if any(value not in range(4) for value in subject_values):
        raise ValueError("subject candidates must be player slots from 0 to 3")
    subject_log_scores = tuple(
        (
            player,
            math.log(max(1e-6, subject_confidence / len(subject_values)))
            if subject_confidence > 0 and subject_values
            else 0.0,
        )
        for player in subject_values
    )

    candidates_by_count: dict[int, tuple[RecognizedHandCandidate, ...]] = {}
    if by_count:
        maximum_geometry = max(geometry_quality.values())
        for count, positions in by_count.items():
            geometry_ratio = geometry_quality[count] / maximum_geometry
            support_ratio = support[count] / len(paths)
            base = math.log(max(1e-6, geometry_ratio)) + math.log(
                max(1e-6, support_ratio)
            )
            candidates_by_count[count] = build_hand_candidates(
                positions,
                base_log_score=base,
                limit=hand_candidate_limit,
            )
    count_best_log_scores: dict[int, float] = {}
    for values in candidates_by_count.values():
        for value in values:
            count_best_log_scores[value.visible_tile_count] = max(
                count_best_log_scores.get(value.visible_tile_count, float("-inf")),
                value.log_score,
            )
    candidates = list(
        retain_candidates_per_visible_count(
            candidates_by_count, limit=hand_candidate_limit
        )
    )
    for value in candidates:
        count_best_log_scores[value.visible_tile_count] = max(
            count_best_log_scores.get(value.visible_tile_count, float("-inf")),
            value.log_score,
        )
    status = "needs_review"
    if candidates:
        margin = (
            candidates[0].log_score - candidates[1].log_score
            if len(candidates) > 1
            else float("inf")
        )
        reasons.append(f"top candidate margin: {margin:.6f}")
        if margin >= inferred_margin:
            status = "inferred"
    else:
        reasons.append("no row geometry and tile hypothesis survived")

    review = None
    if status == "needs_review":
        review = ReviewItem(
            review_id=f"review-{observation_ref}-hand-recognition",
            target_ref=observation_ref,
            reason_code=(
                "hand_row_not_found" if not candidates else "ambiguous_hand_recognition"
            ),
            question="この手牌の枚数と各牌を確認してください",
            checklist=(
                "手牌の左端と右端を確認する",
                "上部白領域と牌背色の境界が各牌に揃っているか確認する",
                "赤5と通常5、遮蔽された牌を確認する",
            ),
            candidates=(
                *(value.to_dict() for value in candidates[:5]),
                {
                    "evidenceType": "tile_position_candidates",
                    "counts": _serialize_position_candidates(
                        tuple(sorted(by_count.items()))
                    ),
                },
            ),
            images=tuple(
                ReviewImage(
                    image_id=f"{observation_ref}-{index}",
                    path=str(path),
                    role="context" if index == 1 else "before",
                )
                for index, path in enumerate(paths, start=1)
            ),
        )
    return HandRecognition(
        observation_ref=observation_ref,
        source_frames=paths,
        candidates=tuple(candidates),
        subject_log_scores=subject_log_scores,
        status=status,
        reasons=tuple(reasons),
        count_support=tuple(sorted(support.items())),
        count_best_log_scores=tuple(sorted(count_best_log_scores.items())),
        position_candidates=tuple(sorted(by_count.items())),
        review_item=review,
    )


def recognize_shot_index(
    shot_index: Mapping[str, Any],
    *,
    root: str | Path,
    classifier: TileClassifier,
    expected_tile_counts: Iterable[int] = VALID_CONCEALED_TILE_COUNTS,
    color_to_players: Mapping[str, Iterable[int]] | None = None,
    shot_limit: int | None = None,
    shot_ids: Iterable[str] | None = None,
    round_id: str | None = None,
    tile_candidate_limit: int = 3,
    hand_candidate_limit: int = 32,
    minimum_alignment_score: float = 0.90,
    temporal_alignment: str = "row-ecc",
    diagnostic_dir: str | Path | None = None,
    hand_band_artifact: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if shot_limit is not None and shot_limit < 1:
        raise ValueError("shot_limit must be positive")
    if shot_limit is not None and shot_ids:
        raise ValueError("shot_limit and shot_ids cannot be used together")
    base = Path(root)
    default_counts = tuple(
        dict.fromkeys(int(value) for value in expected_tile_counts)
    )
    if not default_counts or any(
        value not in VALID_CONCEALED_TILE_COUNTS for value in default_counts
    ):
        raise ValueError("expected_tile_counts contains an invalid count")

    def resolve_image(value: str) -> Path:
        path = Path(value)
        if path.is_absolute():
            return path
        artifact_relative = base / path
        if artifact_relative.exists():
            return artifact_relative
        if path.exists():
            return path
        return artifact_relative

    observations: list[HandRecognition] = []
    hand_band_predictions: list[dict[str, Any] | None] = []
    extraction_traces: list[dict[str, Any] | None] = []
    requested_ids = tuple(dict.fromkeys(str(value) for value in (shot_ids or ())))
    if requested_ids:
        by_id = {str(value["shotId"]): value for value in shot_index["shots"]}
        missing = [value for value in requested_ids if value not in by_id]
        if missing:
            raise ValueError(f"unknown shot ids: {missing}")
        shots = [by_id[value] for value in requested_ids]
    else:
        shots = shot_index["shots"][:shot_limit] if shot_limit else shot_index["shots"]
    for shot in shots:
        recognition_frames = shot.get("recognitionFrames")
        if not recognition_frames:
            recognition_frames = [shot["representative"], *shot.get("evidence", [])]
        unique_frames: list[Mapping[str, Any]] = []
        seen_images: set[str] = set()
        for frame in recognition_frames:
            image = str(frame["image"])
            if image in seen_images:
                continue
            seen_images.add(image)
            unique_frames.append(frame)
        paths = tuple(resolve_image(str(item["image"])) for item in unique_frames)
        subject = shot.get("subjectObservation", {})
        resolution = resolve_subject(
            nameplate_color=subject.get("nameplateColor"),
            color_status=subject.get("status", "needs_review"),
            color_confidence=float(subject.get("confidence", 0.0)),
            color_to_players=color_to_players or {},
        )
        hand_band_prediction = None
        shot_counts = default_counts
        if hand_band_artifact is not None:
            try:
                model_input = build_hand_band_model_input_from_path(paths[0])
                hand_band_prediction = predict_hierarchy(
                    hand_band_artifact, model_input
                )
                predicted_counts = expected_counts_from_prediction(
                    hand_band_prediction
                )
                if predicted_counts is not None:
                    shot_counts = predicted_counts
            except ValueError as error:
                hand_band_prediction = {
                    "status": "needs_review",
                    "predictedBand": None,
                    "pathConfidence": None,
                    "reason": str(error),
                    "stages": {},
                }
        hand_band_predictions.append(hand_band_prediction)
        observations.append(
            recognize_hand_frames(
                observation_ref=shot["shotId"],
                frame_paths=paths,
                classifier=classifier,
                expected_tile_counts=shot_counts,
                subject_candidates=resolution.candidates,
                subject_confidence=resolution.confidence,
                tile_candidate_limit=tile_candidate_limit,
                hand_candidate_limit=hand_candidate_limit,
                minimum_alignment_score=minimum_alignment_score,
                temporal_alignment=temporal_alignment,
            )
        )
        extraction_traces.append(
            write_hand_extraction_trace(
                observation_ref=str(shot["shotId"]),
                frame_paths=paths,
                expected_tile_counts=shot_counts,
                output_dir=diagnostic_dir,
            )
            if diagnostic_dir is not None
            else None
        )
    reviews = [value.review_item for value in observations if value.review_item]
    observation_values = []
    for shot, value, extraction_trace, hand_band_prediction in zip(
        shots,
        observations,
        extraction_traces,
        hand_band_predictions,
        strict=True,
    ):
        serialized = value.to_dict()
        serialized["startSeconds"] = shot.get("startSeconds")
        serialized["endSeconds"] = shot.get("endSeconds")
        serialized["sourceShotId"] = shot["shotId"]
        if hand_band_prediction is not None:
            serialized["handBandPrediction"] = hand_band_prediction
        if extraction_trace is not None:
            serialized["extractionTrace"] = extraction_trace
        observation_values.append(serialized)
    artifact = {
        "schemaVersion": 1,
        "artifactType": "normalized_hand_observations",
        "producerVersion": "0.1.0",
        "roundId": round_id,
        "observations": observation_values,
        "summary": {
            "observationCount": len(observations),
            "reviewCount": len(reviews),
            "status": "needs_review" if reviews else "inferred",
            "recognitionConfig": {
                "tileCandidateLimit": tile_candidate_limit,
                "handCandidateLimit": hand_candidate_limit,
                "temporalAlignment": temporal_alignment,
                "minimumAlignmentScore": minimum_alignment_score,
                "handBandClassifierEnabled": hand_band_artifact is not None,
            },
        },
    }
    review_artifact = {
        "schemaVersion": 1,
        "artifactType": "review_queue",
        "items": [value.to_dict() for value in reviews],
    }
    return artifact, review_artifact
