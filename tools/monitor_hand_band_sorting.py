from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Iterable, Mapping


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})
TRAINING_LABELS = (
    "count_13_14_a",
    "count_10_11_a",
    "count_7_8_a",
    "count_4_5_a",
    "count_1_2_a",
    "count_13_14_b",
    "count_10_11_b",
    "count_7_8_b",
    "count_4_5_b",
    "count_1_2_b",
    "exclude_a",
    "exclude_b",
    "not_a_hand",
)
PREDICTION_GROUPS = ("high_confidence", "needs_review")
PREDICTION_BANDS = (
    "count_13_14",
    "count_10_11",
    "count_7_8",
    "count_4_5",
    "count_1_2",
    "not_a_hand",
    "exclude",
    "unresolved",
)


def _image_files(root: Path) -> tuple[Path, ...]:
    if not root.is_dir():
        return ()
    return tuple(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


class HashCache:
    def __init__(self) -> None:
        self._values: dict[Path, tuple[int, int, str]] = {}

    def sha256(self, path: Path) -> str:
        stat = path.stat()
        cached = self._values.get(path)
        signature = (stat.st_size, stat.st_mtime_ns)
        if cached is not None and cached[:2] == signature:
            return cached[2]
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        value = digest.hexdigest()
        self._values[path] = (*signature, value)
        return value

    def retain(self, paths: Iterable[Path]) -> None:
        active = set(paths)
        self._values = {
            path: value for path, value in self._values.items() if path in active
        }


class PredictionCache:
    def __init__(self) -> None:
        self._values: dict[Path, tuple[int, int, list[dict]]] = {}

    def records(self, path: Path, run_id: str) -> list[dict]:
        stat = path.stat()
        signature = (stat.st_size, stat.st_mtime_ns)
        cached = self._values.get(path)
        if cached is not None and cached[:2] == signature:
            return cached[2]
        payload = json.loads(path.read_text(encoding="utf-8"))
        run_records = payload.get("records")
        if not isinstance(run_records, list):
            raise ValueError(f"records is not a list: {path}")
        declared = payload.get("recordCount", len(run_records))
        if declared != len(run_records):
            raise ValueError(
                f"recordCount mismatch: {path}: {declared} != {len(run_records)}"
            )
        records = []
        for record in run_records:
            if not isinstance(record, dict):
                raise ValueError(f"non-object prediction record: {path}")
            records.append({**record, "runId": run_id})
        self._values[path] = (*signature, records)
        return records

    def retain(self, paths: Iterable[Path]) -> None:
        active = set(paths)
        self._values = {
            path: value for path, value in self._values.items() if path in active
        }


def collapse_training_label(label: str) -> str | None:
    if label == "not_a_hand":
        return label
    if label in ("exclude_a", "exclude_b"):
        return "exclude"
    for suffix in ("_a", "_b"):
        if label.endswith(suffix):
            base = label[: -len(suffix)]
            if base.startswith("count_"):
                return base
    return None


def _resolve_record_path(value: object, repository_root: Path) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else repository_root / path


def _load_prediction_runs(
    auto_sort_root: Path, cache: PredictionCache
) -> tuple[list[dict], list[str]]:
    records: list[dict] = []
    ignored: list[str] = []
    active_predictions: list[Path] = []
    if not auto_sort_root.is_dir():
        return records, ignored
    for run_root in sorted(path for path in auto_sort_root.iterdir() if path.is_dir()):
        predictions = run_root / "predictions.json"
        if not predictions.is_file():
            ignored.append(run_root.name)
            continue
        active_predictions.append(predictions)
        records.extend(cache.records(predictions, run_root.name))
    cache.retain(active_predictions)
    return records, ignored


def _training_snapshot(
    training_root: Path, hash_cache: HashCache
) -> tuple[dict[str, int], dict[str, set[str]], list[str]]:
    counts: dict[str, int] = {}
    sha_labels: dict[str, set[str]] = defaultdict(set)
    all_paths: list[Path] = []
    for label in TRAINING_LABELS:
        paths = _image_files(training_root / label)
        counts[label] = len(paths)
        all_paths.extend(paths)
        for path in paths:
            sha_labels[hash_cache.sha256(path)].add(label)
    unknown_directories = sorted(
        path.name
        for path in training_root.iterdir()
        if path.is_dir() and path.name not in TRAINING_LABELS
    ) if training_root.is_dir() else []
    hash_cache.retain(all_paths)
    return counts, dict(sha_labels), unknown_directories


def _empty_movement() -> dict[str, int]:
    return {
        "predictionRecords": 0,
        "remaining": 0,
        "movedEvaluable": 0,
        "correct": 0,
        "incorrect": 0,
        "trainingLabelConflict": 0,
        "removedButNotInTraining": 0,
        "copiedToTrainingButStillPresent": 0,
    }


def _analyse_records(
    records: list[dict],
    *,
    sha_labels: Mapping[str, set[str]],
    repository_root: Path,
) -> tuple[dict[str, dict[str, dict[str, object]]], dict[str, object]]:
    buckets = {
        group: {band: _empty_movement() for band in PREDICTION_BANDS}
        for group in PREDICTION_GROUPS
    }
    unique_sources: set[str] = set()
    for record in records:
        group = str(record.get("destinationGroup"))
        band = str(record.get("destinationBand"))
        if group not in buckets or band not in buckets[group]:
            raise ValueError(f"unknown prediction destination: {group}/{band}")
        sha = str(record.get("sourceSha256", ""))
        if not sha:
            raise ValueError("prediction record has no sourceSha256")
        unique_sources.add(sha)
        output_path = _resolve_record_path(record.get("outputImage"), repository_root)
        labels = sha_labels.get(sha, set())
        collapsed = {
            value for label in labels if (value := collapse_training_label(label))
        }
        bucket = buckets[group][band]
        bucket["predictionRecords"] += 1
        if output_path.is_file():
            bucket["remaining"] += 1
            if labels:
                bucket["copiedToTrainingButStillPresent"] += 1
            continue
        if not labels:
            bucket["removedButNotInTraining"] += 1
        elif len(collapsed) != 1:
            bucket["trainingLabelConflict"] += 1
        else:
            bucket["movedEvaluable"] += 1
            if next(iter(collapsed)) == band:
                bucket["correct"] += 1
            else:
                bucket["incorrect"] += 1

    total = _empty_movement()
    for group in PREDICTION_GROUPS:
        for band in PREDICTION_BANDS:
            row = buckets[group][band]
            denominator = int(row["movedEvaluable"])
            row["movedAccuracy"] = (
                round(int(row["correct"]) / denominator, 6)
                if denominator
                else None
            )
            for key in total:
                total[key] += int(row[key])
    denominator = total["movedEvaluable"]
    total["movedAccuracy"] = (
        round(total["correct"] / denominator, 6) if denominator else None
    )
    summary: dict[str, object] = {
        **total,
        "uniqueSourceCount": len(unique_sources),
        "duplicatePredictionRecordCount": len(records) - len(unique_sources),
    }
    return buckets, summary


def collect_snapshot(
    *,
    training_root: Path,
    auto_sort_root: Path,
    repository_root: Path = REPOSITORY_ROOT,
    hash_cache: HashCache | None = None,
    prediction_cache: PredictionCache | None = None,
) -> dict[str, object]:
    cache = hash_cache or HashCache()
    predictions_cache = prediction_cache or PredictionCache()
    training_counts, sha_labels, unknown_training = _training_snapshot(
        training_root, cache
    )
    records, ignored_runs = _load_prediction_runs(auto_sort_root, predictions_cache)
    movement, movement_total = _analyse_records(
        records, sha_labels=sha_labels, repository_root=repository_root
    )

    physical_counts = {
        group: {
            band: sum(
                len(_image_files(run_root / group / band))
                for run_root in auto_sort_root.iterdir()
                if run_root.is_dir()
            ) if auto_sort_root.is_dir() else 0
            for band in PREDICTION_BANDS
        }
        for group in PREDICTION_GROUPS
    }
    return {
        "schemaVersion": 1,
        "artifactType": "hand_band_sorting_live_snapshot",
        "generatedAt": datetime.now().astimezone().isoformat(),
        "trainingRoot": training_root.resolve().as_posix(),
        "autoSortRoot": auto_sort_root.resolve().as_posix(),
        "trainingCounts": training_counts,
        "trainingTotal": sum(training_counts.values()),
        "unknownTrainingDirectories": unknown_training,
        "predictionRunCount": len(
            {str(record["runId"]) for record in records}
        ),
        "ignoredRunDirectoriesWithoutPredictions": ignored_runs,
        "autoSortRemainingCounts": physical_counts,
        "autoSortRemainingTotal": sum(
            physical_counts[group][band]
            for group in PREDICTION_GROUPS
            for band in PREDICTION_BANDS
        ),
        "movementByOriginalPredictionFolder": movement,
        "movementTotal": movement_total,
        "manualLabelsUsed": True,
        "automaticOutputManuallyModified": False,
        "groundTruthCreatedByHuman": True,
        "predictionFrozenBeforeGroundTruthReview": None,
        "sampleSelectionModifiedAfterReview": True,
        "evaluationSamplesUsedForTraining": True,
        "automaticEvaluationEligible": False,
        "goalDecisionEligible": False,
        "limitations": [
            "moved accuracy is a retrospective comparison against manually sorted training folders",
            "angle A/B is collapsed when compared with the current seven-class predictions",
            "records missing from both auto-sort output and training data are excluded from the accuracy denominator",
            "multiple runs are merged record-wise; duplicate source SHA count is reported separately",
            "review provenance timing is not established for every legacy asset",
        ],
    }


def _accuracy(value: object) -> str:
    return "-" if value is None else f"{float(value) * 100:6.2f}%"


def render_snapshot(snapshot: Mapping[str, object]) -> str:
    lines = [
        f"Hand-band sorting monitor  {snapshot['generatedAt']}",
        f"training={snapshot['trainingTotal']}  "
        f"auto-sort remaining={snapshot['autoSortRemainingTotal']}  "
        f"runs={snapshot['predictionRunCount']}",
        "",
        "[Training data]",
        f"{'label':<20} {'files':>8}",
    ]
    for label in TRAINING_LABELS:
        lines.append(f"{label:<20} {snapshot['trainingCounts'][label]:>8}")

    lines.extend(
        [
            "",
            "[Auto-sort remaining files merged across all run folders]",
            f"{'band':<16} {'high':>8} {'review':>8} {'total':>8}",
        ]
    )
    physical = snapshot["autoSortRemainingCounts"]
    for band in PREDICTION_BANDS:
        high = physical["high_confidence"][band]
        review = physical["needs_review"][band]
        lines.append(f"{band:<16} {high:>8} {review:>8} {high + review:>8}")

    lines.extend(
        [
            "",
            "[Moved from each original auto-sort folder -> training data]",
            f"{'folder':<34} {'moved':>7} {'ok':>7} {'ng':>7} {'acc':>8} "
            f"{'remain':>8} {'lost':>7} {'copy':>7} {'conf':>7}",
        ]
    )
    movement = snapshot["movementByOriginalPredictionFolder"]
    for group in PREDICTION_GROUPS:
        for band in PREDICTION_BANDS:
            row = movement[group][band]
            if not row["predictionRecords"]:
                continue
            name = f"{group}/{band}"
            lines.append(
                f"{name:<34} {row['movedEvaluable']:>7} {row['correct']:>7} "
                f"{row['incorrect']:>7} {_accuracy(row['movedAccuracy']):>8} "
                f"{row['remaining']:>8} {row['removedButNotInTraining']:>7} "
                f"{row['copiedToTrainingButStillPresent']:>7} "
                f"{row['trainingLabelConflict']:>7}"
            )
    total = snapshot["movementTotal"]
    lines.extend(
        [
            "",
            f"Moved evaluable total: {total['movedEvaluable']}  "
            f"correct={total['correct']}  incorrect={total['incorrect']}  "
            f"diagnostic agreement={_accuracy(total['movedAccuracy']).strip()}",
            f"Prediction records: {total['predictionRecords']}  "
            f"unique SHA: {total['uniqueSourceCount']}  "
            f"duplicate records across runs: {total['duplicatePredictionRecordCount']}",
            f"Removed but not in training: {total['removedButNotInTraining']}  "
            f"copied while output remains: {total['copiedToTrainingButStillPresent']}  "
            f"training conflicts: {total['trainingLabelConflict']}",
        ]
    )
    ignored = snapshot["ignoredRunDirectoriesWithoutPredictions"]
    if ignored:
        lines.append(f"Ignored run directories without predictions.json: {', '.join(ignored)}")
    unknown = snapshot["unknownTrainingDirectories"]
    if unknown:
        lines.append(f"Unknown training directories: {', '.join(unknown)}")
    lines.extend(
        [
            "",
            "NOTE: agreement is diagnostic only; it is not held-out model accuracy.",
            "Columns: lost=removed but absent from training, copy=present in both, conf=conflicting labels.",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Monitor hand-band training and auto-sort folders."
    )
    parser.add_argument(
        "--training-root",
        type=Path,
        default=REPOSITORY_ROOT / "training_data/hand_band",
    )
    parser.add_argument(
        "--auto-sort-root",
        type=Path,
        default=REPOSITORY_ROOT / "tmp/hand_band_auto_sort",
    )
    parser.add_argument("--interval", type=float, default=5.0)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--no-clear", action="store_true")
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("--interval must be positive")

    cache = HashCache()
    prediction_cache = PredictionCache()
    try:
        while True:
            snapshot = collect_snapshot(
                training_root=args.training_root.resolve(),
                auto_sort_root=args.auto_sort_root.resolve(),
                hash_cache=cache,
                prediction_cache=prediction_cache,
            )
            if not args.no_clear and not args.once:
                sys.stdout.write("\x1b[2J\x1b[H")
            print(render_snapshot(snapshot), flush=True)
            if args.json_output:
                args.json_output.parent.mkdir(parents=True, exist_ok=True)
                args.json_output.write_text(
                    json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
            if args.once:
                return 0
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nmonitor stopped", flush=True)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
