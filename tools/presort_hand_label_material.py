from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from PIL import Image


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from mleague_haihu_creator.hand_recognition import (  # noqa: E402
    MINIMUM_ROW_GEOMETRY_SCORE,
)
from mleague_haihu_creator.hand_vision import detect_hand_row  # noqa: E402
from mleague_haihu_creator.learned_tile_classifier import (  # noqa: E402
    TileHogColourSvmClassifier,
    hog_colour_feature,
)
from mleague_haihu_creator.tile_classifier import TilePrediction  # noqa: E402
from mleague_haihu_creator.tile_faces import (  # noqa: E402
    VALID_CONCEALED_TILE_COUNTS,
    detect_row_geometry,
    extend_row_geometry,
    rectify_hand_row,
    split_hand_tiles,
)


IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})
BAND_ORDER = (
    "count_13_14",
    "count_10_11",
    "count_7_8",
    "count_4_5",
    "count_1_2",
)
BAND_BY_COUNT = {
    13: "count_13_14",
    14: "count_13_14",
    10: "count_10_11",
    11: "count_10_11",
    7: "count_7_8",
    8: "count_7_8",
    4: "count_4_5",
    5: "count_4_5",
    1: "count_1_2",
    2: "count_1_2",
}


@dataclass(frozen=True)
class PresortDecision:
    source: Path
    destination_name: str
    predicted_count: int | None
    normalized_log_confidence: float | None


def normalized_count_log_confidence(
    positions: Sequence[Sequence[TilePrediction]],
) -> float:
    """Return mean log Top-1 probability, independent of position count.

    TileHogColourSvmClassifier emits probabilities where larger is better.
    Averaging their logarithms prevents a hypothesis from winning merely
    because it contains fewer tile positions.
    """
    if not positions or any(not values for values in positions):
        raise ValueError("every count hypothesis requires non-empty positions")
    top_probabilities: list[float] = []
    for predictions in positions:
        probability = max(float(value.score) for value in predictions)
        if not 0.0 < probability <= 1.0 or not math.isfinite(probability):
            raise ValueError(
                "SVM tile probabilities must be finite values in (0, 1]"
            )
        top_probabilities.append(probability)
    return math.fsum(math.log(value) for value in top_probabilities) / len(
        top_probabilities
    )


def choose_count_band(
    position_candidates: Mapping[
        int, Sequence[Sequence[TilePrediction]]
    ],
) -> tuple[str, int | None, float | None]:
    if not position_candidates:
        return "not_a_hand", None, None
    scored = [
        (normalized_count_log_confidence(positions), int(count))
        for count, positions in position_candidates.items()
    ]
    best_score, best_count = max(scored, key=lambda value: (value[0], value[1]))
    try:
        destination = BAND_BY_COUNT[best_count]
    except KeyError as exc:
        raise ValueError(f"unsupported visible tile count: {best_count}") from exc
    return destination, best_count, best_score


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _input_images(unsorted_dir: Path) -> tuple[Path, ...]:
    if not unsorted_dir.is_dir():
        raise FileNotFoundError(f"_unsorted directory does not exist: {unsorted_dir}")
    return tuple(
        path
        for path in sorted(unsorted_dir.iterdir(), key=lambda value: value.name)
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def _load_checkpoint(path: Path, inputs: Sequence[Path]) -> dict[str, PresortDecision]:
    if not path.exists():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schemaVersion") != 1:
        raise ValueError(f"invalid presort checkpoint: {path}")
    rows = value.get("decisions")
    if not isinstance(rows, list):
        raise ValueError(f"checkpoint decisions must be a list: {path}")
    inputs_by_name = {item.name: item for item in inputs}
    if len(inputs_by_name) != len(inputs):
        raise ValueError("_unsorted contains duplicate input names")
    decisions: dict[str, PresortDecision] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"invalid checkpoint decision: {row!r}")
        name = row.get("fileName")
        if not isinstance(name, str) or name not in inputs_by_name:
            raise ValueError(f"checkpoint references a missing input: {name!r}")
        source = inputs_by_name[name]
        stat = source.stat()
        if row.get("size") != stat.st_size or row.get("mtimeNs") != stat.st_mtime_ns:
            raise ValueError(f"checkpoint input changed since classification: {source}")
        destination_name = row.get("destination")
        if destination_name not in (*BAND_ORDER, "not_a_hand"):
            raise ValueError(f"invalid checkpoint destination: {destination_name!r}")
        predicted_count = row.get("predictedCount")
        score = row.get("normalizedLogConfidence")
        if predicted_count is not None and predicted_count not in BAND_BY_COUNT:
            raise ValueError(f"invalid checkpoint predicted count: {predicted_count!r}")
        if score is not None and not isinstance(score, (int, float)):
            raise ValueError(f"invalid checkpoint score: {score!r}")
        if name in decisions:
            raise ValueError(f"duplicate checkpoint input: {name}")
        decisions[name] = PresortDecision(
            source=source,
            destination_name=destination_name,
            predicted_count=predicted_count,
            normalized_log_confidence=float(score) if score is not None else None,
        )
    return decisions


def _write_checkpoint(path: Path, decisions: Sequence[PresortDecision]) -> None:
    _write_json(
        path,
        {
            "schemaVersion": 1,
            "decisions": [
                {
                    "fileName": value.source.name,
                    "size": value.source.stat().st_size,
                    "mtimeNs": value.source.stat().st_mtime_ns,
                    "destination": value.destination_name,
                    "predictedCount": value.predicted_count,
                    "normalizedLogConfidence": value.normalized_log_confidence,
                }
                for value in decisions
            ],
        },
    )


def _classify(
    path: Path,
    *,
    classifier: TileHogColourSvmClassifier,
) -> PresortDecision:
    with Image.open(path) as source:
        rgb = np.asarray(source.convert("RGB"))
    geometry = detect_row_geometry(
        rgb,
        expected_tile_counts=VALID_CONCEALED_TILE_COUNTS,
    )
    if geometry is None or geometry.score < MINIMUM_ROW_GEOMETRY_SCORE:
        return PresortDecision(path, "not_a_hand", None, None)
    broad = detect_hand_row(rgb)
    if broad is not None:
        geometry = extend_row_geometry(
            geometry,
            horizontal_bounds=(broad.box[0], broad.box[2]),
        )
    rectified = rectify_hand_row(rgb, geometry)

    counts: list[int] = []
    ranges: dict[int, tuple[int, int]] = {}
    tiles_for_batch: list[np.ndarray] = []
    for count in VALID_CONCEALED_TILE_COUNTS:
        try:
            tiles = split_hand_tiles(rectified, count)
        except ValueError:
            continue
        if len(tiles) != count or any(
            tile.size == 0 or tile.shape[0] == 0 or tile.shape[1] == 0
            for tile in tiles
        ):
            continue
        start = len(tiles_for_batch)
        tiles_for_batch.extend(tiles)
        ranges[count] = (start, len(tiles_for_batch))
        counts.append(count)
    if not tiles_for_batch:
        return PresortDecision(path, "not_a_hand", None, None)

    features = np.asarray([hog_colour_feature(tile) for tile in tiles_for_batch])
    # The production wrapper deliberately exposes one prediction at a time.
    # This diagnostic-only presort uses the already validated, unchanged model
    # pipeline in one batch to avoid 75 sklearn calls per source image.
    probabilities = classifier._model.predict_proba(features)
    position_candidates = {
        count: tuple(
            (TilePrediction(code=0, score=float(np.max(row))),)
            for row in probabilities[start:end]
        )
        for count, (start, end) in ranges.items()
    }
    destination, count, score = choose_count_band(position_candidates)
    return PresortDecision(path, destination, count, score)


def presort_hand_label_material(
    *,
    sort_root: Path,
    model_path: Path,
) -> dict[str, object]:
    unsorted_dir = sort_root / "_unsorted"
    inputs = _input_images(unsorted_dir)
    if not inputs:
        if (sort_root / "presort_summary.json").exists():
            raise RuntimeError(
                "_unsorted is empty; refusing to overwrite an existing presort summary"
            )
        raise ValueError("_unsorted contains no input images")
    classifier = TileHogColourSvmClassifier(
        model_path,
        require_provenance=True,
    )

    # Complete classification and collision checks before moving the first
    # source so a recognition or preflight failure leaves _unsorted intact.
    checkpoint_path = sort_root / "_presort_decisions.json"
    checkpoint = _load_checkpoint(checkpoint_path, inputs)
    decisions: list[PresortDecision] = []
    for index, path in enumerate(inputs, start=1):
        decision = checkpoint.get(path.name)
        if decision is None:
            decision = _classify(path, classifier=classifier)
        decisions.append(decision)
        if index % 25 == 0 or index == len(inputs):
            _write_checkpoint(checkpoint_path, decisions)
            print(f"classified {index}/{len(inputs)}")

    for destination_name in (*BAND_ORDER, "not_a_hand"):
        destination_dir = sort_root / destination_name
        if not destination_dir.is_dir():
            raise FileNotFoundError(
                f"destination directory does not exist: {destination_dir}"
            )
    for decision in decisions:
        destination = sort_root / decision.destination_name / decision.source.name
        if destination.exists():
            raise FileExistsError(f"destination already exists: {destination}")

    band_counts = {name: 0 for name in BAND_ORDER}
    not_a_hand_count = 0
    for decision in decisions:
        destination = sort_root / decision.destination_name / decision.source.name
        decision.source.replace(destination)
        if decision.destination_name == "not_a_hand":
            not_a_hand_count += 1
        else:
            band_counts[decision.destination_name] += 1

    summary: dict[str, object] = {
        "schemaVersion": 1,
        "bandCounts": band_counts,
        "notAHandCount": not_a_hand_count,
        "totalProcessed": len(decisions),
    }
    if sum(band_counts.values()) + not_a_hand_count != len(decisions):
        raise RuntimeError("presort destination counts do not match processed count")
    _write_json(sort_root / "presort_summary.json", summary)
    checkpoint_path.unlink()
    return summary


def write_existing_presort_evidence(*, sort_root: Path) -> dict[str, object]:
    summary_path = sort_root / "presort_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(summary, dict) or summary.get("schemaVersion") != 1:
        raise ValueError(f"invalid presort summary: {summary_path}")
    band_counts = summary.get("bandCounts")
    if not isinstance(band_counts, dict) or tuple(band_counts) != BAND_ORDER:
        raise ValueError("presort summary bandCounts do not use the fixed band order")
    if any(
        not isinstance(band_counts.get(name), int) or band_counts[name] < 0
        for name in BAND_ORDER
    ):
        raise ValueError("presort summary band counts must be non-negative integers")
    not_a_hand_count = summary.get("notAHandCount")
    total_processed = summary.get("totalProcessed")
    if not isinstance(not_a_hand_count, int) or not_a_hand_count < 0:
        raise ValueError("presort summary notAHandCount must be non-negative")
    if not isinstance(total_processed, int) or total_processed < 0:
        raise ValueError("presort summary totalProcessed must be non-negative")
    if sum(band_counts.values()) + not_a_hand_count != total_processed:
        raise ValueError("presort summary counts do not add up to totalProcessed")

    unsorted_count = len(_input_images(sort_root / "_unsorted"))
    checkpoint_exists = (sort_root / "_presort_decisions.json").exists()
    destination_counts = {
        name: sum(
            1
            for path in (sort_root / name).iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        for name in (*BAND_ORDER, "not_a_hand")
    }
    if unsorted_count != 0:
        raise RuntimeError(f"_unsorted is not empty: {unsorted_count}")
    if checkpoint_exists:
        raise RuntimeError("completed presort still has a checkpoint")
    for name in BAND_ORDER:
        if destination_counts[name] < band_counts[name]:
            raise RuntimeError(f"destination count is below run count: {name}")
    if destination_counts["not_a_hand"] < not_a_hand_count:
        raise RuntimeError("not_a_hand count is below run count")

    evidence: dict[str, object] = {
        "schemaVersion": 1,
        "manualLabelsUsed": False,
        "automaticEvaluationEligible": True,
        "goalDecisionEligible": True,
        "presortSummary": {
            "path": str(summary_path),
            "sha256": _sha256(summary_path),
            **summary,
        },
        "filesystem": {
            "unsortedImageCount": unsorted_count,
            "checkpointExists": checkpoint_exists,
            "destinationImageCounts": destination_counts,
        },
    }
    _write_json(sort_root / "presort_evidence.json", evidence)
    return evidence


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sort-root",
        type=Path,
        default=REPOSITORY_ROOT / "tmp/hand_label_material/sort_by_count",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=REPOSITORY_ROOT / "models/hand_tile_hog_colour_svm.joblib",
    )
    parser.add_argument("--verify-existing", action="store_true")
    args = parser.parse_args()
    if args.verify_existing:
        evidence = write_existing_presort_evidence(
            sort_root=args.sort_root.resolve()
        )
        print(json.dumps(evidence, ensure_ascii=False))
        return 0
    summary = presort_hand_label_material(
        sort_root=args.sort_root.resolve(),
        model_path=args.model_path.resolve(),
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
