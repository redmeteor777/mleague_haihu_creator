from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import joblib


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "tools"))

from train_hand_band_classifier import (  # noqa: E402
    BAND_CLASSES,
    detected_row_rgb,
    predict_probabilities,
    row_feature,
)


IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})
HIGH_CONFIDENCE_THRESHOLD = 0.95
ROUTES = ("high_confidence", "needs_review")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _input_images(input_dir: Path) -> tuple[Path, ...]:
    if not input_dir.is_dir():
        raise FileNotFoundError(f"input directory does not exist: {input_dir}")
    return tuple(
        path
        for path in sorted(input_dir.iterdir(), key=lambda value: value.name)
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def confidence_route(predicted_band: str, probability: float) -> str:
    del predicted_band
    if probability >= HIGH_CONFIDENCE_THRESHOLD:
        return "high_confidence"
    return "needs_review"


def _validate_artifact(artifact: object) -> dict[str, object]:
    if not isinstance(artifact, dict):
        raise ValueError("model artifact must be a dictionary")
    if artifact.get("artifactType") != "hand_band_classifier_prototype":
        raise ValueError("unexpected hand-band model artifact type")
    if tuple(artifact.get("classes", ())) != BAND_CLASSES:
        raise ValueError("hand-band model classes do not match the fixed order")
    if artifact.get("manualLabelsUsed") is not True:
        raise ValueError("prototype model must record manualLabelsUsed=true")
    return artifact


def _classify_inputs(
    inputs: tuple[Path, ...], artifact: dict[str, object], output_root: Path
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for index, source in enumerate(inputs, start=1):
        error: str | None = None
        try:
            feature = row_feature(detected_row_rgb(source))
            probabilities = predict_probabilities(artifact, feature)
            predicted_band = max(
                BAND_CLASSES, key=lambda band: (probabilities[band], -BAND_CLASSES.index(band))
            )
        except (OSError, ValueError) as exc:
            probabilities = {band: 0.0 for band in BAND_CLASSES}
            predicted_band = "not_a_hand"
            error = f"{type(exc).__name__}: {exc}"
        probability = float(probabilities[predicted_band])
        route = confidence_route(predicted_band, probability)
        destination = output_root / route / predicted_band / source.name
        records.append(
            {
                "sourceImage": source.resolve().as_posix(),
                "sourceSize": source.stat().st_size,
                "sourceMtimeNs": source.stat().st_mtime_ns,
                "predictedBand": predicted_band,
                "predictedProbability": round(probability, 8),
                "probabilities": {
                    band: round(float(probabilities[band]), 8) for band in BAND_CLASSES
                },
                "route": route,
                "outputImage": destination.resolve().as_posix(),
                "classificationError": error,
            }
        )
        if index % 100 == 0 or index == len(inputs):
            print(f"classified {index}/{len(inputs)}", flush=True)
    return records


def _load_or_create_plan(
    *, input_dir: Path, output_root: Path, model_path: Path
) -> dict[str, object]:
    plan_path = output_root / "classification_plan.json"
    model_sha256 = _sha256(model_path)
    if plan_path.is_file():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        if plan.get("modelSha256") != model_sha256:
            raise ValueError("existing plan was created with a different model")
        return plan

    inputs = _input_images(input_dir)
    if not inputs:
        raise ValueError("skip_ambiguous contains no input images")
    artifact = _validate_artifact(joblib.load(model_path))
    records = _classify_inputs(inputs, artifact, output_root)
    destinations = [str(record["outputImage"]) for record in records]
    if len(destinations) != len(set(destinations)):
        raise ValueError("two inputs resolve to the same output path")
    collisions = [path for path in map(Path, destinations) if path.exists()]
    if collisions:
        raise FileExistsError(f"output collision before move: {collisions[0]}")
    plan: dict[str, object] = {
        "schemaVersion": 1,
        "artifactType": "skip_ambiguous_band_classification_plan",
        "manualLabelsUsed": True,
        "automaticEvaluationEligible": False,
        "goalDecisionEligible": False,
        "inputDirectory": input_dir.resolve().as_posix(),
        "outputRoot": output_root.resolve().as_posix(),
        "modelPath": model_path.resolve().as_posix(),
        "modelSha256": model_sha256,
        "inputCount": len(records),
        "rule": {
            "highConfidenceCondition": "maximum_predicted_probability",
            "minimumTopProbabilityInclusive": HIGH_CONFIDENCE_THRESHOLD,
            "otherwise": "needs_review",
        },
        "records": records,
    }
    _write_json(plan_path, plan)
    return plan


def _move_from_plan(plan: dict[str, object]) -> None:
    records = plan.get("records")
    if not isinstance(records, list):
        raise ValueError("classification plan records must be a list")
    total = len(records)
    for index, record in enumerate(records, start=1):
        source = Path(str(record["sourceImage"]))
        destination = Path(str(record["outputImage"]))
        if source.is_file() and not destination.exists():
            stat = source.stat()
            if (
                stat.st_size != record["sourceSize"]
                or stat.st_mtime_ns != record["sourceMtimeNs"]
            ):
                raise ValueError(f"input changed after classification: {source}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(destination))
        elif destination.is_file() and not source.exists():
            pass
        elif source.exists() and destination.exists():
            raise FileExistsError(f"source and destination both exist: {source}")
        else:
            raise FileNotFoundError(f"source and destination are both missing: {source}")
        if index % 250 == 0 or index == total:
            print(f"moved {index}/{total}", flush=True)


def restore_remaining_outputs(*, input_dir: Path, output_root: Path) -> dict[str, object]:
    plan_path = output_root / "classification_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    planned_count = int(plan["inputCount"])
    remaining_outputs = sorted(
        path
        for route in ROUTES
        for band in BAND_CLASSES
        for path in (output_root / route / band).glob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    destinations = [input_dir / path.name for path in remaining_outputs]
    if len(destinations) != len({path.name for path in destinations}):
        raise ValueError("remaining outputs contain duplicate filenames")
    collisions = [path for path in destinations if path.exists()]
    if collisions:
        raise FileExistsError(f"restore destination already exists: {collisions[0]}")
    input_dir.mkdir(parents=True, exist_ok=True)
    for index, (source, destination) in enumerate(
        zip(remaining_outputs, destinations), start=1
    ):
        shutil.move(str(source), str(destination))
        if index % 250 == 0 or index == len(remaining_outputs):
            print(f"restored {index}/{len(remaining_outputs)}", flush=True)
    restored_count = len(_input_images(input_dir))
    if restored_count != len(remaining_outputs):
        raise RuntimeError(
            f"restore count mismatch: input={restored_count}, expected={len(remaining_outputs)}"
        )
    summary: dict[str, object] = {
        "schemaVersion": 1,
        "artifactType": "skip_ambiguous_remaining_output_restoration",
        "manualLabelsUsed": True,
        "automaticEvaluationEligible": False,
        "goalDecisionEligible": False,
        "originalPlanCount": planned_count,
        "restoredCount": restored_count,
        "notRestoredBecauseNoLongerInOutput": planned_count - restored_count,
        "inputDirectory": input_dir.resolve().as_posix(),
        "sourceOutputRoot": output_root.resolve().as_posix(),
    }
    _write_json(output_root / "restoration_summary.json", summary)
    return summary


def classify_skip_ambiguous(
    *, input_dir: Path, output_root: Path, model_path: Path
) -> dict[str, object]:
    if not model_path.is_file():
        raise FileNotFoundError(f"model does not exist: {model_path}")
    plan = _load_or_create_plan(
        input_dir=input_dir, output_root=output_root, model_path=model_path
    )
    _move_from_plan(plan)
    records = plan["records"]
    route_counts = {route: 0 for route in ROUTES}
    band_counts = {band: 0 for band in BAND_CLASSES}
    error_count = 0
    for record in records:
        route_counts[record["route"]] += 1
        band_counts[record["predictedBand"]] += 1
        error_count += record["classificationError"] is not None
    remaining = len(_input_images(input_dir))
    output_count = sum(
        1
        for route in ROUTES
        for band in BAND_CLASSES
        for path in (output_root / route / band).glob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if remaining != 0 or output_count != len(records):
        raise RuntimeError(
            f"move count mismatch: remaining={remaining}, output={output_count}, expected={len(records)}"
        )
    summary: dict[str, object] = {
        "schemaVersion": 1,
        "artifactType": "skip_ambiguous_band_classification",
        "manualLabelsUsed": True,
        "automaticEvaluationEligible": False,
        "goalDecisionEligible": False,
        "modelPath": plan["modelPath"],
        "modelSha256": plan["modelSha256"],
        "inputCount": len(records),
        "sourceRemainingCount": remaining,
        "outputCount": output_count,
        "routeCounts": route_counts,
        "bandCounts": band_counts,
        "classificationErrorCount": error_count,
        "rule": plan["rule"],
        "limitations": [
            "The model was trained from manually labelled data.",
            "Predicted folders are review candidates and are not training labels.",
            "No accuracy or goal-completion claim is made.",
        ],
    }
    _write_json(output_root / "predictions.json", {**summary, "records": records})
    _write_json(output_root / "summary.json", summary)
    return summary


def _junit_counts(test_report: Path) -> dict[str, int]:
    root = ET.parse(test_report).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    if not suites:
        raise ValueError("JUnit report contains no testsuite")
    return {
        key: sum(int(suite.attrib.get(key, 0)) for suite in suites)
        for key in ("tests", "failures", "errors", "skipped")
    }


def verify_existing_output(
    *, input_dir: Path, output_root: Path, model_path: Path, test_report: Path
) -> dict[str, object]:
    summary_path = output_root / "summary.json"
    predictions_path = output_root / "predictions.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    if predictions.get("modelSha256") != _sha256(model_path):
        raise ValueError("prediction artifact model hash does not match model file")
    records = predictions.get("records")
    if not isinstance(records, list) or len(records) != summary.get("inputCount"):
        raise ValueError("prediction record count does not match summary")
    source_remaining = len(_input_images(input_dir))
    missing_outputs = [
        record["outputImage"]
        for record in records
        if not Path(str(record["outputImage"])).is_file()
    ]
    if source_remaining != 0 or missing_outputs:
        raise RuntimeError(
            f"filesystem verification failed: sourceRemaining={source_remaining}, "
            f"missingOutputs={len(missing_outputs)}"
        )
    junit = _junit_counts(test_report)
    tests = junit["tests"]
    failures = junit["failures"]
    errors = junit["errors"]
    skipped = junit["skipped"]
    if failures or errors:
        raise RuntimeError(f"test report contains failures={failures}, errors={errors}")
    evidence: dict[str, object] = {
        "schemaVersion": 1,
        "artifactType": "skip_ambiguous_reclassification_evidence",
        "manualLabelsUsed": True,
        "automaticEvaluationEligible": False,
        "goalDecisionEligible": False,
        "summary": {
            "path": summary_path.resolve().as_posix(),
            "sha256": _sha256(summary_path),
            **summary,
        },
        "predictions": {
            "path": predictions_path.resolve().as_posix(),
            "sha256": _sha256(predictions_path),
            "recordCount": len(records),
            "missingOutputCount": len(missing_outputs),
        },
        "model": {
            "path": model_path.resolve().as_posix(),
            "sha256": _sha256(model_path),
        },
        "filesystem": {
            "sourceRemainingCount": source_remaining,
            "outputCount": len(records) - len(missing_outputs),
        },
        "tests": {
            "path": test_report.resolve().as_posix(),
            "sha256": _sha256(test_report),
            "tests": tests,
            "failures": failures,
            "errors": errors,
            "skipped": skipped,
        },
        "limitations": summary["limitations"],
    }
    _write_json(output_root / "evidence.json", evidence)
    return evidence


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=REPOSITORY_ROOT
        / "tmp/hand_label_material/sort_by_count/skip_ambiguous",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--model",
        type=Path,
        default=REPOSITORY_ROOT
        / "tmp/hand_band_classifier/hand_band_classifier.joblib",
    )
    parser.add_argument("--verify-existing", action="store_true")
    parser.add_argument("--restore-remaining", action="store_true")
    parser.add_argument("--test-report", type=Path)
    args = parser.parse_args()
    if args.restore_remaining:
        summary = restore_remaining_outputs(
            input_dir=args.input_dir.resolve(), output_root=args.output_root.resolve()
        )
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return 0
    if args.verify_existing:
        if args.test_report is None:
            parser.error("--verify-existing requires --test-report")
        evidence = verify_existing_output(
            input_dir=args.input_dir.resolve(),
            output_root=args.output_root.resolve(),
            model_path=args.model.resolve(),
            test_report=args.test_report.resolve(),
        )
        print(json.dumps(evidence, ensure_ascii=False), flush=True)
        return 0
    summary = classify_skip_ambiguous(
        input_dir=args.input_dir.resolve(),
        output_root=args.output_root.resolve(),
        model_path=args.model.resolve(),
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
