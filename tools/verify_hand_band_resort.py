from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "tools"))

from classify_hand_candidates_hierarchical import _confidence_group  # noqa: E402


IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_resort(
    *, predictions_path: Path, expected_count: int, bin_width_percent: int
) -> dict[str, object]:
    payload = json.loads(predictions_path.read_text(encoding="utf-8"))
    records = list(payload.get("records", []))
    output_root = predictions_path.parent.resolve()
    output_paths = [Path(str(record["outputImage"])).resolve() for record in records]
    unique_output_paths = set(output_paths)
    missing_outputs: list[str] = []
    hash_mismatches: list[str] = []
    group_mismatches: list[str] = []
    path_mismatches: list[str] = []

    for record, output_path in zip(records, output_paths, strict=True):
        name = output_path.name
        if not output_path.is_file():
            missing_outputs.append(name)
            continue
        if _sha256(output_path).lower() != str(record["sourceSha256"]).lower():
            hash_mismatches.append(name)
        expected_group = _confidence_group(
            record.get("pathConfidence"), bin_width_percent=bin_width_percent
        )
        if record.get("destinationGroup") != expected_group:
            group_mismatches.append(name)
        expected_parent = output_root / expected_group / str(record["destinationBand"])
        if output_path.parent != expected_parent:
            path_mismatches.append(name)

    disk_images = {
        path.resolve()
        for path in output_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }
    unexpected_outputs = sorted(path.as_posix() for path in disk_images - unique_output_paths)
    checks = {
        "payloadInputCountMatches": payload.get("inputCount") == expected_count,
        "payloadOutputCountMatches": payload.get("outputCount") == expected_count,
        "recordCountMatches": len(records) == expected_count,
        "uniqueOutputCountMatches": len(unique_output_paths) == expected_count,
        "diskImageCountMatches": len(disk_images) == expected_count,
        "noMissingOutputs": not missing_outputs,
        "allOutputHashesMatchSources": not hash_mismatches,
        "allConfidenceGroupsMatch": not group_mismatches,
        "allOutputPathsMatchRecordDestinations": not path_mismatches,
        "noUnexpectedOutputs": not unexpected_outputs,
        "binWidthMatches": payload.get("confidenceBinWidthPercent")
        == bin_width_percent,
    }
    passed = all(checks.values())
    return {
        "schemaVersion": 1,
        "artifactType": "hand_band_resort_integrity",
        "manualLabelsUsed": False,
        "automaticEvaluationEligible": True,
        "goalDecisionEligible": True,
        "passed": passed,
        "predictionsPath": predictions_path.resolve().as_posix(),
        "predictionsSha256": _sha256(predictions_path),
        "expectedCount": expected_count,
        "recordCount": len(records),
        "uniqueOutputCount": len(unique_output_paths),
        "diskImageCount": len(disk_images),
        "binWidthPercent": bin_width_percent,
        "checks": checks,
        "failureCounts": {
            "missingOutputs": len(missing_outputs),
            "hashMismatches": len(hash_mismatches),
            "groupMismatches": len(group_mismatches),
            "pathMismatches": len(path_mismatches),
            "unexpectedOutputs": len(unexpected_outputs),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--expected-count", type=int, required=True)
    parser.add_argument("--bin-width-percent", type=int, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = verify_resort(
        predictions_path=args.predictions.resolve(),
        expected_count=args.expected_count,
        bin_width_percent=args.bin_width_percent,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
