from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Callable

import joblib


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import tools.classify_hand_candidates_hierarchical as classifier_module
from tools.compare_hierarchical_hand_band_models import (
    _validate_legacy_artifact,
    predict_legacy_hierarchy,
)


DESTINATION_BANDS = classifier_module.DESTINATION_BANDS
OLD_LABELS = (
    "count_13_14",
    "count_10_11",
    "count_7_8",
    "count_4_5",
    "count_1_2",
    "not_a_hand",
    "exclude",
    "b_side",
    "skip_ambiguous",
)
COMPARABLE_LABELS = frozenset(
    {
        "count_13_14",
        "count_10_11",
        "count_7_8",
        "count_4_5",
        "count_1_2",
        "not_a_hand",
        "exclude",
    }
)
GROUPS = ("high_confidence", "needs_review")
AGREEMENT_NOTE = (
    "本集計は人手が付けた旧ラベルと現行モデル予測の事後比較であり、"
    "旧ラベルは新基準（アングルA/B区別・新exclude基準）導入前に"
    "付与されたものである。モデル予測の正式な精度・適合率・再現率としては扱わない。"
)


def _timestamp() -> str:
    return datetime.now().astimezone().strftime("%Y%m%d%H%M%S")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _classify_candidates_with_legacy_model(
    *, input_dir: Path, output_root: Path, model_path: Path
) -> dict[str, object]:
    """Call the required classifier with its 2026-08-11 artifact contract."""

    original_loader = classifier_module._load_artifact
    original_predictor = classifier_module.predict_hierarchy

    def load_legacy(path: Path) -> dict[str, object]:
        return _validate_legacy_artifact(joblib.load(path))

    def predict_legacy(artifact, model_input):
        return predict_legacy_hierarchy(artifact, model_input.quality_feature)

    classifier_module._load_artifact = load_legacy
    classifier_module.predict_hierarchy = predict_legacy
    try:
        return classifier_module.classify_candidates(
            input_dir=input_dir,
            output_root=output_root,
            model_path=model_path,
            angle_aware=False,
            copy_sources=False,
            checkpoint_interval=None,
        )
    finally:
        classifier_module._load_artifact = original_loader
        classifier_module.predict_hierarchy = original_predictor


def _safe_relative_path(value: object) -> PurePosixPath:
    path = PurePosixPath(str(value))
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError(f"unsafe relativePath in manifest: {value!r}")
    return path


def _load_manifest(manifest_path: Path) -> dict[str, object]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("artifactType") != "hand_band_training_asset_inventory":
        raise ValueError("manifest has an unexpected artifactType")
    records = payload.get("records")
    if not isinstance(records, list) or payload.get("totalFiles") != len(records):
        raise ValueError("manifest totalFiles does not match records")
    unknown = sorted(
        {str(record.get("currentLabel")) for record in records} - set(OLD_LABELS)
    )
    if unknown:
        raise ValueError(f"manifest contains unknown currentLabel values: {unknown}")
    return payload


def _resolve_source_root(
    manifest: dict[str, object], repository_root: Path, source_root: Path | None
) -> Path:
    if source_root is not None:
        return source_root.resolve()
    value = PurePosixPath(str(manifest.get("sourceRoot", "")))
    if value.is_absolute() or not value.parts or ".." in value.parts:
        raise ValueError("manifest sourceRoot must be repository-relative")
    return repository_root.joinpath(*value.parts).resolve()


def _source_snapshot(
    *, records: list[dict[str, object]], source_root: Path
) -> tuple[dict[str, str], list[dict[str, object]]]:
    actual: dict[str, str] = {}
    changed: list[dict[str, object]] = []
    for record in records:
        relative = _safe_relative_path(record.get("relativePath"))
        key = relative.as_posix()
        source = source_root.joinpath(*relative.parts)
        actual_sha = _sha256(source) if source.is_file() else None
        expected_sha = str(record.get("sha256"))
        if actual_sha is not None:
            actual[key] = actual_sha
        if actual_sha != expected_sha:
            changed.append(
                {
                    "relativePath": key,
                    "expectedSha256": expected_sha,
                    "actualSha256": actual_sha,
                }
            )
    expected_paths = {
        _safe_relative_path(record.get("relativePath")).as_posix()
        for record in records
    }
    actual_paths = {
        path.relative_to(source_root).as_posix()
        for label in OLD_LABELS
        for path in (source_root / label).rglob("*")
        if path.is_file()
    }
    for unexpected in sorted(actual_paths - expected_paths):
        unexpected_sha = _sha256(source_root / unexpected)
        actual[unexpected] = unexpected_sha
        changed.append(
            {
                "relativePath": unexpected,
                "expectedSha256": None,
                "actualSha256": unexpected_sha,
            }
        )
    return actual, changed


def _integrity_payload(
    *, records: list[dict[str, object]], source_root: Path
) -> dict[str, object]:
    actual, changed = _source_snapshot(records=records, source_root=source_root)
    expected_paths = {
        _safe_relative_path(record.get("relativePath")).as_posix()
        for record in records
    }
    actual_paths = set(actual)
    return {
        "schemaVersion": 1,
        "artifactType": "hand_band_auto_sort_source_integrity",
        "checkedCount": len(records),
        "actualFileCount": len(actual_paths),
        "pathSetMatches": actual_paths == expected_paths,
        "missingCount": len(expected_paths - actual_paths),
        "unexpectedCount": len(actual_paths - expected_paths),
        "changedCount": len(changed),
        "unchanged": not changed and actual_paths == expected_paths,
        "changedRecords": changed,
    }


def _destination_path(
    *,
    final_root: Path,
    group: str,
    band: str,
    old_label: str,
    filename: str,
    reserved: set[Path],
) -> Path:
    directory = final_root / group / band
    candidate = directory / filename
    if not candidate.exists() and candidate not in reserved:
        return candidate
    source = Path(filename)
    candidate = directory / f"{old_label}__{source.name}"
    serial = 2
    while candidate.exists() or candidate in reserved:
        candidate = directory / f"{old_label}__{source.stem}_{serial}{source.suffix}"
        serial += 1
    return candidate


def _agreement_summary(records: list[dict[str, object]]) -> dict[str, object]:
    comparable = [record for record in records if record["oldLabel"] in COMPARABLE_LABELS]
    agreements = sum(
        record["oldLabel"] == record["destinationBand"] for record in comparable
    )
    disagreements = len(comparable) - agreements
    per_label: dict[str, object] = {}
    cross: dict[str, dict[str, int]] = {}
    for label in OLD_LABELS:
        if label not in COMPARABLE_LABELS:
            continue
        rows = [record for record in comparable if record["oldLabel"] == label]
        predicted = Counter(str(record["destinationBand"]) for record in rows)
        matched = predicted[label]
        per_label[label] = {
            "total": len(rows),
            "agreementCount": matched,
            "disagreementCount": len(rows) - matched,
            "agreementRate": round(matched / len(rows), 6) if rows else None,
        }
        cross[label] = {band: predicted[band] for band in DESTINATION_BANDS}
    not_applicable = {
        label: sum(record["oldLabel"] == label for record in records)
        for label in ("b_side", "skip_ambiguous")
    }
    return {
        "schemaVersion": 1,
        "artifactType": "hand_band_legacy_label_agreement_summary",
        "manualLabelsUsed": True,
        "automaticEvaluationEligible": False,
        "goalDecisionEligible": False,
        "note": AGREEMENT_NOTE,
        "comparisonCount": len(comparable),
        "agreementCount": agreements,
        "disagreementCount": disagreements,
        "agreementRate": round(agreements / len(comparable), 6) if comparable else None,
        "byOldLabel": per_label,
        "crossCountsByOldLabelAndPredictedBand": cross,
        "comparisonNotApplicableCount": not_applicable,
    }


def auto_sort_legacy_assets(
    *,
    manifest_path: Path,
    model_path: Path,
    final_root: Path,
    scratch_root: Path,
    repository_root: Path = REPOSITORY_ROOT,
    source_root: Path | None = None,
    classifier: Callable[..., dict[str, object]] | None = None,
) -> dict[str, object]:
    if final_root.exists():
        raise FileExistsError(f"final output already exists: {final_root}")
    if scratch_root.exists():
        raise FileExistsError(f"scratch output already exists: {scratch_root}")
    final_root.mkdir(parents=True)
    run_status_path = final_root / "run_status.json"
    _write_json(run_status_path, {"status": "incomplete"})
    manifest = _load_manifest(manifest_path)
    records = list(manifest["records"])
    resolved_source_root = _resolve_source_root(manifest, repository_root, source_root)
    classifier_impl = classifier or _classify_candidates_with_legacy_model
    try:
        before_integrity = _integrity_payload(
            records=records, source_root=resolved_source_root
        )
        if not before_integrity["unchanged"]:
            raise ValueError("source assets do not match the Phase 1 manifest before processing")
        for group in GROUPS:
            for band in DESTINATION_BANDS:
                (final_root / group / band).mkdir(parents=True)

        records_by_label = {
            label: sorted(
                [record for record in records if record["currentLabel"] == label],
                key=lambda record: str(record["relativePath"]),
            )
            for label in OLD_LABELS
        }
        classified_records: list[dict[str, object]] = []
        for old_label in OLD_LABELS:
            label_records = records_by_label[old_label]
            if not label_records:
                continue
            label_root = scratch_root / old_label
            input_root = label_root / "input"
            output_root = label_root / "output"
            input_root.mkdir(parents=True)
            original_by_name: dict[str, tuple[dict[str, object], Path]] = {}
            for record in label_records:
                relative = _safe_relative_path(record["relativePath"])
                source = resolved_source_root.joinpath(*relative.parts)
                destination = input_root / relative.name
                if destination.exists():
                    raise ValueError(
                        f"duplicate filename within oldLabel {old_label}: {relative.name}"
                    )
                shutil.copy2(source, destination)
                original_by_name[relative.name] = (record, source)
            payload = classifier_impl(
                input_dir=input_root,
                output_root=output_root,
                model_path=model_path.resolve(),
            )
            payload_records = list(payload.get("records", []))
            if len(payload_records) != len(label_records):
                raise ValueError(
                    f"classifier count mismatch for {old_label}: "
                    f"{len(payload_records)} != {len(label_records)}"
                )
            for prediction in payload_records:
                scratch_output = Path(str(prediction["outputImage"]))
                try:
                    original_record, original_source = original_by_name[scratch_output.name]
                except KeyError as error:
                    raise ValueError(
                        f"classifier returned an unknown filename: {scratch_output.name}"
                    ) from error
                if prediction["sourceSha256"] != original_record["sha256"]:
                    raise ValueError(
                        f"classifier source SHA mismatch: {original_record['relativePath']}"
                    )
                classified_records.append(
                    {
                        **prediction,
                        "oldLabel": old_label,
                        "sourceImage": original_source.resolve().as_posix(),
                        "sourceRelativePath": original_record["relativePath"],
                        "scratchOutputImage": scratch_output.resolve().as_posix(),
                    }
                )

        reserved: set[Path] = set()
        final_records: list[dict[str, object]] = []
        for prediction in classified_records:
            scratch_output = Path(str(prediction["scratchOutputImage"]))
            destination = _destination_path(
                final_root=final_root,
                group=str(prediction["destinationGroup"]),
                band=str(prediction["destinationBand"]),
                old_label=str(prediction["oldLabel"]),
                filename=scratch_output.name,
                reserved=reserved,
            )
            reserved.add(destination)
            shutil.copy2(scratch_output, destination)
            final_records.append(
                {
                    key: value
                    for key, value in prediction.items()
                    if key != "scratchOutputImage"
                }
                | {"outputImage": destination.resolve().as_posix()}
            )

        old_label_counts = Counter(str(record["oldLabel"]) for record in final_records)
        counts = {
            group: {
                band: sum(
                    record["destinationGroup"] == group
                    and record["destinationBand"] == band
                    for record in final_records
                )
                for band in DESTINATION_BANDS
            }
            for group in GROUPS
        }
        predictions: dict[str, object] = {
            "schemaVersion": 1,
            "artifactType": "hand_band_legacy_asset_auto_sort",
            "manualLabelsUsed": True,
            "automaticEvaluationEligible": False,
            "goalDecisionEligible": False,
            "status": "complete",
            "manifestPath": manifest_path.resolve().as_posix(),
            "manifestSha256": _sha256(manifest_path),
            "modelPath": model_path.resolve().as_posix(),
            "modelSha256": _sha256(model_path),
            "recordCount": len(final_records),
            "oldLabelCounts": {label: old_label_counts[label] for label in OLD_LABELS},
            "countsByDestinationAndBand": counts,
            "records": final_records,
        }
        _write_json(final_root / "predictions.json", predictions)
        agreement = _agreement_summary(final_records)
        _write_json(final_root / "label_agreement_summary.json", agreement)
        after_integrity = _integrity_payload(
            records=records, source_root=resolved_source_root
        )
        _write_json(final_root / "source_integrity.json", after_integrity)

        actual_output_count = sum(
            1
            for group in GROUPS
            for band in DESTINATION_BANDS
            for path in (final_root / group / band).iterdir()
            if path.is_file()
        )
        expected_count = len(records)
        checks = {
            "predictionCountMatchesManifest": len(final_records) == expected_count,
            "outputFileCountMatchesManifest": actual_output_count == expected_count,
            "sourceIntegrityUnchanged": bool(after_integrity["unchanged"]),
        }
        if not all(checks.values()):
            raise ValueError(f"final validation failed: {checks}")
        _write_json(
            run_status_path,
            {
                "status": "complete",
                "checks": checks,
                "recordCount": len(final_records),
                "outputFileCount": actual_output_count,
            },
        )
        shutil.rmtree(scratch_root)
        return predictions
    except Exception as error:
        _write_json(
            run_status_path,
            {"status": "incomplete", "error": str(error)},
        )
        raise


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPOSITORY_ROOT
        / "tmp/hand_band_inventory_20260813101105/manifest.json",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=REPOSITORY_ROOT
        / "tmp/hand_band_classifier/hierarchical_hand_band_classifier_20260811.joblib",
    )
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    run_id = args.run_id or _timestamp()
    predictions = auto_sort_legacy_assets(
        manifest_path=args.manifest.resolve(),
        model_path=args.model.resolve(),
        final_root=REPOSITORY_ROOT / "tmp/hand_band_auto_sort" / run_id,
        scratch_root=REPOSITORY_ROOT / f"tmp/hand_band_auto_sort_scratch_{run_id}",
    )
    print(
        json.dumps(
            {
                "recordCount": predictions["recordCount"],
                "oldLabelCounts": predictions["oldLabelCounts"],
                "countsByDestinationAndBand": predictions[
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
