from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any

from mleague_haihu_creator.training_candidate_extraction import (
    TILE_CLASS_FOLDERS,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(
                json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                + "\n"
            )
    temporary.replace(path)


def exclude_near_duplicates(
    root: Path,
    queue: Path,
    *,
    duplicate_window_seconds: float = 60.0,
    maximum_hash_distance: int = 4,
) -> dict[str, Any]:
    records = {
        Path(record["path"]).name: record
        for record in _read_jsonl(root / "manifest.jsonl")
    }
    predictions_path = queue / "predictions.jsonl"
    predictions = _read_jsonl(predictions_path)

    labelled_by_video: dict[
        str,
        list[tuple[float, int, str, str]],
    ] = defaultdict(list)
    for label in TILE_CLASS_FOLDERS:
        for path in (root / "classified" / "full" / label).glob("*.png"):
            record = records.get(path.name)
            if record is None or not record.get("perceptualHash"):
                continue
            labelled_by_video[str(record["sourceVideo"])].append(
                (
                    float(record["timestampSeconds"]),
                    int(str(record["perceptualHash"]), 16),
                    label,
                    path.name,
                )
            )

    retained: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    moves: list[tuple[Path, Path]] = []
    for prediction in predictions:
        record = records[Path(prediction["originalPath"]).name]
        timestamp = float(record["timestampSeconds"])
        image_hash = int(str(record["perceptualHash"]), 16)
        matches = []
        for prior_timestamp, prior_hash, prior_label, prior_file in (
            labelled_by_video.get(str(record["sourceVideo"]), [])
        ):
            seconds_apart = abs(timestamp - prior_timestamp)
            if seconds_apart > duplicate_window_seconds:
                continue
            distance = (image_hash ^ prior_hash).bit_count()
            if distance <= maximum_hash_distance:
                matches.append(
                    {
                        "priorFile": prior_file,
                        "priorLabel": prior_label,
                        "secondsApart": seconds_apart,
                        "perceptualHashDistance": distance,
                    }
                )
        if not matches:
            retained.append(prediction)
            continue

        matches.sort(
            key=lambda value: (
                value["perceptualHashDistance"],
                value["secondsApart"],
                value["priorFile"],
            )
        )
        source = queue / prediction["reviewPath"]
        target = root / "reject" / "near_duplicate" / source.name
        if not source.is_file():
            raise FileNotFoundError(source)
        if target.exists():
            raise FileExistsError(target)
        moves.append((source, target))
        excluded.append(
            {
                **prediction,
                "excludedFromTrainingCandidate": True,
                "manualReviewRequired": False,
                "exclusionReason": "near_existing_labelled_sample",
                "nearDuplicateEvidence": matches,
                "excludedPath": str(target.relative_to(root)).replace(
                    "\\", "/"
                ),
            }
        )

    for source, target in moves:
        target.parent.mkdir(parents=True, exist_ok=True)
        source.replace(target)

    _write_jsonl(predictions_path, retained)
    _write_jsonl(queue / "excluded_near_duplicates.jsonl", excluded)

    summary_path = queue / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    excluded_by_band = Counter(
        value["confidenceBand"] for value in excluded
    )
    counts = summary["counts"]
    for band, count in excluded_by_band.items():
        counts[band] -= count
    counts["reviewCandidates"] = len(retained)
    counts["excludedNearExistingLabelledSample"] = len(excluded)
    summary["selectionPolicy"]["nearDuplicateExclusion"] = {
        "sameSourceVideo": True,
        "maximumSecondsApart": duplicate_window_seconds,
        "maximumPerceptualHashDistance": maximum_hash_distance,
        "destination": "reject/near_duplicate",
    }
    summary["excludedManifest"] = "excluded_near_duplicates.jsonl"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "reviewCandidatesBefore": len(predictions),
        "excluded": len(excluded),
        "excludedByBand": dict(excluded_by_band),
        "reviewCandidatesRemaining": len(retained),
        "destination": str(root / "reject" / "near_duplicate"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("queue", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            exclude_near_duplicates(args.root, args.queue),
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
