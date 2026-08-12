from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from mleague_haihu_creator.hand_recognition import recognize_hand_frames  # noqa: E402
from mleague_haihu_creator.learned_tile_classifier import (  # noqa: E402
    TileHogColourSvmClassifier,
)
from mleague_haihu_creator.tile_faces import (  # noqa: E402
    VALID_CONCEALED_TILE_COUNTS,
)


BAND_ORDER = (
    "count_13_14",
    "count_10_11",
    "count_7_8",
    "count_4_5",
    "count_1_2",
)
CLASSIFICATION_ORDER = (
    "complete_detection_failure",
    "wrong_count_selected",
    "contradiction",
)


def _read_json_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    temporary.replace(path)


def classify_available_counts(
    *,
    possible_visible_tile_counts: Iterable[int],
    available_visible_tile_counts: Iterable[int],
) -> str:
    possible = set(int(value) for value in possible_visible_tile_counts)
    available = set(int(value) for value in available_visible_tile_counts)
    if not available:
        return "complete_detection_failure"
    if available.isdisjoint(possible):
        return "wrong_count_selected"
    return "contradiction"


def _failed_records(score: dict[str, Any]) -> list[dict[str, Any]]:
    records = score.get("records")
    if not isinstance(records, list):
        raise ValueError("score artifact records must be a list")
    failed: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in records:
        if not isinstance(row, dict):
            raise ValueError("score record must be an object")
        if row.get("splitAvailable") is not False:
            continue
        ref = row.get("observationRef")
        band = row.get("band")
        possible = row.get("possibleVisibleTileCounts")
        if not isinstance(ref, str) or not ref or Path(ref).name != ref:
            raise ValueError(f"invalid failed observationRef: {ref!r}")
        if ref in seen:
            raise ValueError(f"duplicate failed observationRef: {ref}")
        seen.add(ref)
        if band not in BAND_ORDER:
            raise ValueError(f"invalid failed band: {band!r}")
        if not isinstance(possible, list) or len(possible) != 2:
            raise ValueError(f"failed record requires two possible counts: {ref}")
        failed.append(
            {
                "observationRef": ref,
                "band": band,
                "possibleVisibleTileCounts": [int(value) for value in possible],
            }
        )
    return sorted(failed, key=lambda row: row["observationRef"])


def _aggregate(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    values = list(records)
    overall = Counter(str(row["classification"]) for row in values)
    by_band = {
        band: {classification: 0 for classification in CLASSIFICATION_ORDER}
        for band in BAND_ORDER
    }
    for row in values:
        classification = str(row["classification"])
        if classification not in CLASSIFICATION_ORDER:
            raise ValueError(f"unknown failure classification: {classification}")
        by_band[str(row["band"])][classification] += 1
    overall_counts = {
        classification: overall[classification]
        for classification in CLASSIFICATION_ORDER
    }
    if sum(overall_counts.values()) != len(values):
        raise RuntimeError("overall classification counts do not add up")
    if sum(sum(counts.values()) for counts in by_band.values()) != len(values):
        raise RuntimeError("band classification counts do not add up")
    return {
        "totalInvestigated": len(values),
        "classificationCounts": overall_counts,
        "classificationCountsByBand": by_band,
    }


def investigate_extraction_failures(
    *,
    score_path: Path,
    sort_root: Path,
    model_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    score = _read_json_object(score_path)
    failed = _failed_records(score)
    classifier = TileHogColourSvmClassifier(
        model_path=model_path,
        require_provenance=False,
    )

    records: list[dict[str, Any]] = []
    for index, row in enumerate(failed, start=1):
        image_path = (
            sort_root / row["band"] / f"{row['observationRef']}.jpg"
        ).resolve()
        if not image_path.is_file():
            raise FileNotFoundError(f"failed label image does not exist: {image_path}")
        recognition = recognize_hand_frames(
            observation_ref=row["observationRef"],
            frame_paths=[image_path],
            classifier=classifier,
            expected_tile_counts=VALID_CONCEALED_TILE_COUNTS,
            temporal_alignment="independent",
        )
        # recognize_hand_frames returns int count keys directly.
        candidates_by_count = dict(recognition.position_candidates)
        available_counts = [
            count
            for count in VALID_CONCEALED_TILE_COUNTS
            if count in candidates_by_count and bool(candidates_by_count[count])
        ]
        classification = classify_available_counts(
            possible_visible_tile_counts=row["possibleVisibleTileCounts"],
            available_visible_tile_counts=available_counts,
        )
        records.append(
            {
                "observationRef": row["observationRef"],
                "band": row["band"],
                "possibleVisibleTileCounts": row["possibleVisibleTileCounts"],
                "availableVisibleTileCounts": available_counts,
                "classification": classification,
            }
        )
        print(f"investigated {index}/{len(failed)}")

    aggregate = _aggregate(records)
    artifact: dict[str, Any] = {
        "schemaVersion": 1,
        "manualLabelsUsed": True,
        "productionInputEligible": False,
        "goalDecisionEligible": False,
        "sourceScore": str(score_path),
        **aggregate,
        "records": records,
    }
    _write_json(output_path, artifact)
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--score",
        type=Path,
        default=REPOSITORY_ROOT / "tmp/hand_label_material/hand_extraction_band_score.json",
    )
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
    parser.add_argument(
        "--output",
        type=Path,
        default=REPOSITORY_ROOT / "tmp/hand_label_material/extraction_failure_investigation.json",
    )
    args = parser.parse_args()
    artifact = investigate_extraction_failures(
        score_path=args.score.resolve(),
        sort_root=args.sort_root.resolve(),
        model_path=args.model_path.resolve(),
        output_path=args.output.resolve(),
    )
    print(
        json.dumps(
            {
                "totalInvestigated": artifact["totalInvestigated"],
                "classificationCounts": artifact["classificationCounts"],
                "classificationCountsByBand": artifact[
                    "classificationCountsByBand"
                ],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
