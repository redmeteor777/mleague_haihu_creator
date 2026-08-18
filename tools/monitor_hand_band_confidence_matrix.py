from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Mapping

try:
    from tools.monitor_hand_band_sorting import (
        HashCache,
        REPOSITORY_ROOT,
        _training_snapshot,
        collapse_training_label,
    )
except ModuleNotFoundError:  # Direct execution: python tools/<script>.py
    from monitor_hand_band_sorting import (  # type: ignore[no-redef]
        HashCache,
        REPOSITORY_ROOT,
        _training_snapshot,
        collapse_training_label,
    )


COUNT_BANDS = (
    "count_13_14",
    "count_10_11",
    "count_7_8",
    "count_4_5",
    "count_1_2",
)
AUXILIARY_BANDS = ("exclude", "not_a_hand", "unresolved")
ALL_BANDS = COUNT_BANDS + AUXILIARY_BANDS
CONFIDENCE_GROUP_PATTERN = re.compile(r"^confidence_(\d{2})_(\d{2}|100)$")


def _resolve_path(value: object, repository_root: Path) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else repository_root / path


def _collapsed_prediction_band(record: Mapping[str, object]) -> str:
    destination_band = str(record.get("destinationBand", ""))
    collapsed = collapse_training_label(destination_band)
    if collapsed is not None:
        return collapsed
    predicted_band = str(record.get("predictedBand", ""))
    if predicted_band in ALL_BANDS:
        return predicted_band
    if str(record.get("status")) != "predicted":
        return "unresolved"
    raise ValueError(f"unknown prediction band: {destination_band!r}")


def _confidence_sort_key(group: str) -> tuple[int, int]:
    match = CONFIDENCE_GROUP_PATTERN.fullmatch(group)
    if match:
        return (int(match.group(1)), int(match.group(2)))
    if group == "confidence_unavailable":
        return (101, 101)
    raise ValueError(f"unknown confidence group: {group!r}")


def _empty_cell() -> dict[str, int]:
    return {
        "predictionRecords": 0,
        "remaining": 0,
        "movedEvaluable": 0,
        "correct": 0,
        "incorrect": 0,
        "removedButNotInTraining": 0,
        "copiedToTrainingButStillPresent": 0,
        "trainingLabelConflict": 0,
    }


def collect_confidence_matrix(
    *,
    run_root: Path,
    training_root: Path,
    repository_root: Path = REPOSITORY_ROOT,
    hash_cache: HashCache | None = None,
) -> dict[str, object]:
    predictions_path = run_root / "hierarchical_predictions.json"
    payload = json.loads(predictions_path.read_text(encoding="utf-8"))
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError(f"records is not a list: {predictions_path}")
    declared = payload.get("outputCount", len(records))
    if declared != len(records):
        raise ValueError(
            f"outputCount mismatch: {predictions_path}: {declared} != {len(records)}"
        )

    cache = hash_cache or HashCache()
    training_counts, sha_labels, unknown_training = _training_snapshot(
        training_root, cache
    )
    cells: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: {band: _empty_cell() for band in ALL_BANDS}
    )

    for record in records:
        if not isinstance(record, dict):
            raise ValueError("prediction record is not an object")
        group = str(record.get("destinationGroup", ""))
        _confidence_sort_key(group)
        band = _collapsed_prediction_band(record)
        sha = str(record.get("sourceSha256", ""))
        if not sha:
            raise ValueError("prediction record has no sourceSha256")
        output_path = _resolve_path(record.get("outputImage"), repository_root)
        labels = sha_labels.get(sha, set())
        collapsed_labels = {
            value for label in labels if (value := collapse_training_label(label))
        }
        cell = cells[group][band]
        cell["predictionRecords"] += 1
        if output_path.is_file():
            cell["remaining"] += 1
            if labels:
                cell["copiedToTrainingButStillPresent"] += 1
        elif not labels:
            cell["removedButNotInTraining"] += 1
        elif len(collapsed_labels) != 1:
            cell["trainingLabelConflict"] += 1
        else:
            cell["movedEvaluable"] += 1
            if next(iter(collapsed_labels)) == band:
                cell["correct"] += 1
            else:
                cell["incorrect"] += 1

    physical_groups = {
        path.name
        for path in run_root.iterdir()
        if path.is_dir()
        and (
            CONFIDENCE_GROUP_PATTERN.fullmatch(path.name)
            or path.name == "confidence_unavailable"
        )
    }
    groups = sorted(set(cells) | physical_groups, key=_confidence_sort_key)
    serial_cells: dict[str, dict[str, dict[str, object]]] = {}
    totals = _empty_cell()
    for group in groups:
        serial_cells[group] = {}
        for band in ALL_BANDS:
            cell: dict[str, object] = dict(cells[group][band])
            denominator = int(cell["movedEvaluable"])
            cell["diagnosticAgreement"] = (
                round(int(cell["correct"]) / denominator, 6)
                if denominator
                else None
            )
            serial_cells[group][band] = cell
            for key in totals:
                totals[key] += int(cell[key])
    total_denominator = totals["movedEvaluable"]
    total_payload: dict[str, object] = dict(totals)
    total_payload["diagnosticAgreement"] = (
        round(totals["correct"] / total_denominator, 6)
        if total_denominator
        else None
    )

    return {
        "schemaVersion": 1,
        "artifactType": "hand_band_confidence_matrix_live_snapshot",
        "generatedAt": datetime.now().astimezone().isoformat(),
        "runRoot": run_root.resolve().as_posix(),
        "predictionsPath": predictions_path.resolve().as_posix(),
        "trainingRoot": training_root.resolve().as_posix(),
        "confidenceGroups": groups,
        "countBands": list(COUNT_BANDS),
        "auxiliaryBands": list(AUXILIARY_BANDS),
        "trainingCounts": training_counts,
        "unknownTrainingDirectories": unknown_training,
        "cells": serial_cells,
        "totals": total_payload,
        "manualLabelsUsed": True,
        "automaticOutputManuallyModified": False,
        "groundTruthCreatedByHuman": True,
        "predictionFrozenBeforeGroundTruthReview": True,
        "sampleSelectionModifiedAfterReview": True,
        "evaluationSamplesUsedForTraining": True,
        "automaticEvaluationEligible": False,
        "goalDecisionEligible": False,
        "limitations": [
            "diagnostic agreement is computed only for images moved to a training folder",
            "angle A/B labels are collapsed before comparison",
            "the result is not held-out model accuracy",
        ],
    }


def _short_band(band: str) -> str:
    return {
        "count_13_14": "13-14",
        "count_10_11": "10-11",
        "count_7_8": "7-8",
        "count_4_5": "4-5",
        "count_1_2": "1-2",
        "exclude": "exclude",
        "not_a_hand": "not-hand",
        "unresolved": "unresolved",
    }[band]


def _short_group(group: str) -> str:
    if group == "confidence_unavailable":
        return "unavailable"
    match = CONFIDENCE_GROUP_PATTERN.fullmatch(group)
    if not match:
        return group
    return f"{int(match.group(1)):02d}-{int(match.group(2)):02d}%"


def _compact_cell(cell: Mapping[str, object]) -> str:
    agreement = cell["diagnosticAgreement"]
    accuracy = "-" if agreement is None else f"{float(agreement) * 100:.1f}"
    return f"{int(cell['remaining'])}|{accuracy}"


def _render_compact_matrix(snapshot: Mapping[str, object]) -> list[str]:
    width = 12
    bands = ALL_BANDS
    lines = [
        f"{'confidence':<12}"
        + " ".join(f"{_short_band(band):>{width}}" for band in bands)
    ]
    cells = snapshot["cells"]
    for group in snapshot["confidenceGroups"]:
        if not any(cells[group][band]["predictionRecords"] for band in bands):
            continue
        values = [f"{_compact_cell(cells[group][band]):>{width}}" for band in bands]
        lines.append(f"{_short_group(group):<12}" + " ".join(values))
    return lines


def render_snapshot(snapshot: Mapping[str, object]) -> str:
    totals = snapshot["totals"]
    lines = [
        f"Hand-band confidence matrix  {snapshot['generatedAt']}",
        f"run={snapshot['runRoot']}",
        "A/B are combined. Agreement is diagnostic only, not held-out accuracy.",
        "cell = remaining | moved diagnostic agreement (%)",
        "",
        "[Confidence (rows) x predicted class (columns)]",
        *_render_compact_matrix(snapshot),
        "",
        f"records={totals['predictionRecords']} remaining={totals['remaining']} "
        f"moved={totals['movedEvaluable']} ok={totals['correct']} "
        f"ng={totals['incorrect']}",
        f"moved agreement denominator={totals['movedEvaluable']}  "
        f"lost={totals['removedButNotInTraining']} "
        f"copy={totals['copiedToTrainingButStillPresent']} "
        f"conflict={totals['trainingLabelConflict']}",
    ]
    unknown = snapshot["unknownTrainingDirectories"]
    if unknown:
        lines.append(f"unknown training directories: {', '.join(unknown)}")
    return "\n".join(lines)


def find_latest_run(auto_sort_root: Path) -> Path:
    candidates = [
        path
        for path in auto_sort_root.iterdir()
        if path.is_dir() and (path / "hierarchical_predictions.json").is_file()
    ] if auto_sort_root.is_dir() else []
    if not candidates:
        raise FileNotFoundError(
            f"no run with hierarchical_predictions.json under {auto_sort_root}"
        )
    return max(candidates, key=lambda path: path.name)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Monitor confidence-bin x hand-count-band sorting progress."
    )
    parser.add_argument("--run-root", type=Path)
    parser.add_argument(
        "--auto-sort-root",
        type=Path,
        default=REPOSITORY_ROOT / "tmp/hand_band_auto_sort",
    )
    parser.add_argument(
        "--training-root",
        type=Path,
        default=REPOSITORY_ROOT / "training_data/hand_band",
    )
    parser.add_argument("--interval", type=float, default=5.0)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--no-clear", action="store_true")
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("--interval must be positive")

    run_root = (
        args.run_root.resolve()
        if args.run_root is not None
        else find_latest_run(args.auto_sort_root.resolve())
    )
    cache = HashCache()
    try:
        while True:
            snapshot = collect_confidence_matrix(
                run_root=run_root,
                training_root=args.training_root.resolve(),
                hash_cache=cache,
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
