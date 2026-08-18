from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import defaultdict
from datetime import datetime
from pathlib import Path, PurePosixPath


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
BUCKETS = (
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
    "b_side_pending_count_review",
    "pending_review",
)
LABEL_TO_BUCKET = {
    "count_13_14": "count_13_14_a",
    "count_10_11": "count_10_11_a",
    "count_7_8": "count_7_8_a",
    "count_4_5": "count_4_5_a",
    "count_1_2": "count_1_2_a",
    "not_a_hand": "not_a_hand",
    "exclude": "exclude_a",
    "b_side": "b_side_pending_count_review",
    "skip_ambiguous": "pending_review",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _timestamp() -> str:
    return datetime.now().astimezone().strftime("%Y%m%d%H%M%S")


def _safe_relative_path(value: object) -> PurePosixPath:
    path = PurePosixPath(str(value))
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError(f"unsafe relativePath in manifest: {value!r}")
    return path


def _destination_for(
    *,
    bucket_root: Path,
    bucket: str,
    relative_path: PurePosixPath,
    reserved_destinations: set[Path],
) -> Path:
    destination = bucket_root / bucket / relative_path.name
    if not destination.exists() and destination not in reserved_destinations:
        return destination
    parent_prefix = "__".join(relative_path.parts[:-1])
    candidate_name = (
        f"{parent_prefix}__{relative_path.name}" if parent_prefix else relative_path.name
    )
    destination = bucket_root / bucket / candidate_name
    serial = 2
    while destination.exists() or destination in reserved_destinations:
        destination = (
            bucket_root
            / bucket
            / f"{Path(candidate_name).stem}__{serial}{Path(candidate_name).suffix}"
        )
        serial += 1
    return destination


def _manifest_relative_path(manifest_path: Path, repository_root: Path) -> str:
    try:
        return manifest_path.resolve().relative_to(repository_root.resolve()).as_posix()
    except ValueError:
        return manifest_path.resolve().as_posix()


def seed_staging(
    *, manifest_path: Path, output_root: Path, repository_root: Path
) -> dict[str, object]:
    if output_root.exists():
        raise FileExistsError(f"output directory already exists: {output_root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("artifactType") != "hand_band_training_asset_inventory":
        raise ValueError("manifest has an unexpected artifactType")
    records = manifest.get("records")
    if not isinstance(records, list) or manifest.get("totalFiles") != len(records):
        raise ValueError("manifest totalFiles does not match records")
    source_root_value = PurePosixPath(str(manifest.get("sourceRoot", "")))
    if source_root_value.is_absolute() or ".." in source_root_value.parts:
        raise ValueError("manifest sourceRoot must be repository-relative")
    source_root = repository_root.joinpath(*source_root_value.parts).resolve()

    groups: dict[int, list[dict[str, object]]] = defaultdict(list)
    for record in records:
        group_id = record.get("duplicateGroupId")
        if group_id is not None:
            groups[int(group_id)].append(record)
    representatives = {
        group_id: min(group, key=lambda record: str(record["relativePath"]))
        for group_id, group in groups.items()
    }

    contamination_excluded: list[dict[str, object]] = []
    duplicates_suppressed: list[dict[str, object]] = []
    copies: list[tuple[Path, Path, str]] = []
    reserved_destinations: set[Path] = set()
    bucket_counts = {bucket: 0 for bucket in BUCKETS}
    for record in sorted(records, key=lambda item: str(item["relativePath"])):
        relative_path = _safe_relative_path(record.get("relativePath"))
        if record.get("contaminationFlag") is True:
            contamination_excluded.append(
                {
                    "relativePath": relative_path.as_posix(),
                    "sha256": record["sha256"],
                    "contaminationReason": record.get("contaminationReason"),
                }
            )
            continue
        group_id = record.get("duplicateGroupId")
        if group_id is not None:
            representative = representatives[int(group_id)]
            if record is not representative:
                duplicates_suppressed.append(
                    {
                        "relativePath": relative_path.as_posix(),
                        "sha256": record["sha256"],
                        "duplicateGroupId": int(group_id),
                        "representativeRelativePath": representative["relativePath"],
                    }
                )
                continue
            if representative.get("contaminationFlag") is True:
                raise AssertionError("contaminated representative passed contamination gate")
        label = str(record.get("currentLabel"))
        try:
            bucket = LABEL_TO_BUCKET[label]
        except KeyError as error:
            raise ValueError(f"unknown currentLabel in manifest: {label!r}") from error
        source = source_root.joinpath(*relative_path.parts)
        if not source.is_file():
            raise FileNotFoundError(f"manifest source file is missing: {source}")
        if _sha256(source) != record.get("sha256"):
            raise ValueError(f"manifest source SHA-256 changed: {source}")
        destination = _destination_for(
            bucket_root=output_root / "staging",
            bucket=bucket,
            relative_path=relative_path,
            reserved_destinations=reserved_destinations,
        )
        reserved_destinations.add(destination)
        copies.append((source, destination, bucket))
        bucket_counts[bucket] += 1

    output_root.mkdir(parents=True)
    for bucket in BUCKETS:
        (output_root / "staging" / bucket).mkdir(parents=True)
    for source, destination, _ in copies:
        shutil.copy2(source, destination)

    integrity_records: list[dict[str, object]] = []
    for record in sorted(records, key=lambda item: str(item["relativePath"])):
        relative_path = _safe_relative_path(record.get("relativePath"))
        source = source_root.joinpath(*relative_path.parts)
        actual_sha = _sha256(source) if source.is_file() else None
        expected_sha = str(record["sha256"])
        if actual_sha != expected_sha:
            integrity_records.append(
                {
                    "relativePath": relative_path.as_posix(),
                    "expectedSha256": expected_sha,
                    "actualSha256": actual_sha,
                }
            )
    source_integrity: dict[str, object] = {
        "schemaVersion": 1,
        "artifactType": "hand_band_migration_source_integrity",
        "checkedCount": len(records),
        "changedCount": len(integrity_records),
        "unchanged": not integrity_records,
        "changedRecords": integrity_records,
    }
    (output_root / "source_integrity.json").write_text(
        json.dumps(source_integrity, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    (output_root / "contamination_excluded.json").write_text(
        json.dumps(contamination_excluded, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_root / "duplicates_suppressed.json").write_text(
        json.dumps(duplicates_suppressed, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    summary: dict[str, object] = {
        "schemaVersion": 1,
        "artifactType": "hand_band_migration_staging_summary",
        "manualLabelsUsed": True,
        "automaticEvaluationEligible": False,
        "goalDecisionEligible": False,
        "manifestPath": _manifest_relative_path(manifest_path, repository_root),
        "manifestTotalFiles": len(records),
        "contaminationExcludedCount": len(contamination_excluded),
        "duplicatesSuppressedCount": len(duplicates_suppressed),
        "copiedCount": len(copies),
        "bucketCounts": bucket_counts,
    }
    accounted = (
        summary["contaminationExcludedCount"]
        + summary["duplicatesSuppressedCount"]
        + summary["copiedCount"]
    )
    if accounted != summary["manifestTotalFiles"]:
        raise AssertionError(
            f"staging accounting mismatch: {accounted} != {summary['manifestTotalFiles']}"
        )
    (output_root / "staging_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=None)
    args = parser.parse_args()
    output_root = (
        args.output_root.resolve()
        if args.output_root is not None
        else REPOSITORY_ROOT / f"tmp/hand_band_migration_{_timestamp()}"
    )
    summary = seed_staging(
        manifest_path=args.manifest.resolve(),
        output_root=output_root,
        repository_root=REPOSITORY_ROOT,
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
