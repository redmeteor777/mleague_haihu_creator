from __future__ import annotations

import argparse
import hashlib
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


BAND_ORDER = (
    "count_13_14",
    "count_10_11",
    "count_7_8",
    "count_4_5",
    "count_1_2",
)
BAND_COUNTS = {
    "count_13_14": (13, 14),
    "count_10_11": (10, 11),
    "count_7_8": (7, 8),
    "count_4_5": (4, 5),
    "count_1_2": (1, 2),
}


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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


def _scorable_truth_records(truth: dict[str, Any]) -> list[dict[str, Any]]:
    if truth.get("schemaVersion") != 1:
        raise ValueError("unsupported band truth schemaVersion")
    if truth.get("manualLabelsUsed") is not True:
        raise ValueError("band truth must declare manualLabelsUsed=true")
    if truth.get("productionInputEligible") is not False:
        raise ValueError("band truth must declare productionInputEligible=false")
    records = truth.get("records")
    if not isinstance(records, list):
        raise ValueError("band truth records must be a list")

    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in records:
        if not isinstance(row, dict):
            raise ValueError("band truth record must be an object")
        possible = row.get("possibleVisibleTileCounts")
        if not isinstance(possible, list):
            raise ValueError("possibleVisibleTileCounts must be a list")
        if not possible:
            continue
        ref = row.get("observationRef")
        band = row.get("band")
        if not isinstance(ref, str) or not ref or Path(ref).name != ref:
            raise ValueError(f"invalid observationRef: {ref!r}")
        if ref in seen:
            raise ValueError(f"duplicate scorable observationRef: {ref}")
        seen.add(ref)
        if band not in BAND_COUNTS:
            raise ValueError(f"unsupported scorable band: {band!r}")
        counts = tuple(int(value) for value in possible)
        if counts != BAND_COUNTS[band]:
            raise ValueError(
                f"possible counts do not match band {band}: {counts}"
            )
        selected.append(
            {
                "observationRef": ref,
                "band": band,
                "possibleVisibleTileCounts": list(counts),
            }
        )
    return sorted(selected, key=lambda row: row["observationRef"])


def _score_one(
    *,
    row: dict[str, Any],
    image_path: Path,
    classifier: TileHogColourSvmClassifier,
) -> dict[str, Any]:
    recognition = recognize_hand_frames(
        observation_ref=row["observationRef"],
        frame_paths=[image_path],
        classifier=classifier,
        expected_tile_counts=row["possibleVisibleTileCounts"],
        temporal_alignment="independent",
    )
    # Direct recognize_hand_frames output uses int keys. Do not copy the
    # pipeline_stage_evaluation JSON-path str(count) lookup here.
    candidates_by_count = dict(recognition.position_candidates)
    available_counts = [
        count
        for count in row["possibleVisibleTileCounts"]
        if count in candidates_by_count and bool(candidates_by_count[count])
    ]
    return {
        "observationRef": row["observationRef"],
        "band": row["band"],
        "possibleVisibleTileCounts": row["possibleVisibleTileCounts"],
        "availableVisibleTileCounts": available_counts,
        "splitAvailable": bool(available_counts),
    }


def _aggregate(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    values = list(records)
    totals = Counter(str(row["band"]) for row in values)
    successes = Counter(
        str(row["band"]) for row in values if row["splitAvailable"] is True
    )
    by_band = {
        band: {
            "evaluatedCount": totals[band],
            "splitAvailableCount": successes[band],
            "splitAvailableRate": _rate(successes[band], totals[band]),
        }
        for band in BAND_ORDER
    }
    total_successes = sum(successes.values())
    return {
        "evaluatedCount": len(values),
        "splitAvailableCount": total_successes,
        "splitAvailableRate": _rate(total_successes, len(values)),
        "byBand": by_band,
    }


def _checkpoint_metadata(
    *, truth_path: Path, model_path: Path
) -> dict[str, object]:
    model_stat = model_path.stat()
    return {
        "truthSha256": _sha256(truth_path),
        "modelPath": str(model_path),
        "modelSize": model_stat.st_size,
        "modelMtimeNs": model_stat.st_mtime_ns,
    }


def _load_checkpoint(
    path: Path,
    *,
    expected_metadata: dict[str, object],
) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    value = _read_json_object(path)
    if value.get("schemaVersion") != 1 or value.get("metadata") != expected_metadata:
        raise ValueError("score checkpoint does not match current truth/model")
    rows = value.get("records")
    if not isinstance(rows, list):
        raise ValueError("score checkpoint records must be a list")
    by_ref: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("observationRef"), str):
            raise ValueError("invalid score checkpoint record")
        ref = row["observationRef"]
        if ref in by_ref:
            raise ValueError(f"duplicate score checkpoint record: {ref}")
        by_ref[ref] = row
    return by_ref


def score_hand_extraction_against_band_truth(
    *,
    truth_path: Path,
    sort_root: Path,
    model_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    truth = _read_json_object(truth_path)
    rows = _scorable_truth_records(truth)
    metadata = _checkpoint_metadata(truth_path=truth_path, model_path=model_path)
    checkpoint_path = output_path.with_suffix(".checkpoint.json")
    checkpoint = _load_checkpoint(
        checkpoint_path,
        expected_metadata=metadata,
    )

    # The 127 MB artifact is loaded exactly once, outside the record loop.
    classifier = TileHogColourSvmClassifier(
        model_path=model_path,
        require_provenance=False,
    )
    scored: list[dict[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        existing = checkpoint.get(row["observationRef"])
        if existing is not None:
            if (
                existing.get("band") != row["band"]
                or existing.get("possibleVisibleTileCounts")
                != row["possibleVisibleTileCounts"]
            ):
                raise ValueError(
                    f"checkpoint truth changed: {row['observationRef']}"
                )
            result = existing
        else:
            image_path = sort_root / row["band"] / f"{row['observationRef']}.jpg"
            if not image_path.is_file():
                raise FileNotFoundError(f"label image does not exist: {image_path}")
            result = _score_one(
                row=row,
                image_path=image_path,
                classifier=classifier,
            )
        scored.append(result)
        if index % 25 == 0 or index == len(rows):
            _write_json(
                checkpoint_path,
                {
                    "schemaVersion": 1,
                    "metadata": metadata,
                    "records": scored,
                },
            )
            print(f"scored {index}/{len(rows)}")

    aggregate = _aggregate(scored)
    artifact: dict[str, Any] = {
        "schemaVersion": 1,
        "manualLabelsUsed": True,
        "productionInputEligible": False,
        "goalDecisionEligible": False,
        "truthSource": {
            "path": str(truth_path),
            "sha256": metadata["truthSha256"],
        },
        **aggregate,
        "records": scored,
    }
    _write_json(output_path, artifact)
    checkpoint_path.unlink()
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--truth",
        type=Path,
        default=REPOSITORY_ROOT / "tmp/hand_label_material/hand_label_band_truth.json",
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
        default=REPOSITORY_ROOT / "tmp/hand_label_material/hand_extraction_band_score.json",
    )
    args = parser.parse_args()
    artifact = score_hand_extraction_against_band_truth(
        truth_path=args.truth.resolve(),
        sort_root=args.sort_root.resolve(),
        model_path=args.model_path.resolve(),
        output_path=args.output.resolve(),
    )
    print(json.dumps({key: artifact[key] for key in ("evaluatedCount", "splitAvailableCount", "splitAvailableRate", "byBand")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
