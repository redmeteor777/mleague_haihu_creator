from __future__ import annotations

import argparse
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import joblib


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from mleague_haihu_creator.learned_tile_classifier import (  # noqa: E402
    validate_hog_colour_model_payload,
)


OLD_SHA256 = "A3482735C9641EB44E19234A6C7114A52FE4CDB810B5A26B7DB102FABF352B54"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--installed-model", type=Path, required=True)
    parser.add_argument("--backup-model", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--migration-report", type=Path, required=True)
    parser.add_argument("--regression-report", type=Path, required=True)
    parser.add_argument("--pytest-xml", type=Path, required=True)
    parser.add_argument("--temporary-root", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--claim", type=Path, required=True)
    args = parser.parse_args()

    migration = _read_json(args.migration_report)
    regression = _read_json(args.regression_report)["regression"]
    installed = joblib.load(args.installed_model)
    base = joblib.load(args.base_model)
    validation = validate_hog_colour_model_payload(installed)
    installed_sha = _sha256(args.installed_model)
    backup_sha = _sha256(args.backup_model)
    base_model_hash = joblib.hash(base["model"])
    installed_model_hash = joblib.hash(installed["model"])

    xml_root = ET.parse(args.pytest_xml).getroot()
    test_suite = (
        xml_root
        if xml_root.tag == "testsuite"
        else xml_root.find("testsuite")
    )
    if test_suite is None:
        raise ValueError("pytest XML does not contain a testsuite")
    tests = int(test_suite.attrib["tests"])
    failures = int(test_suite.attrib.get("failures", 0))
    errors = int(test_suite.attrib.get("errors", 0))
    skipped = int(test_suite.attrib.get("skipped", 0))
    stale_directories = sorted(
        path.name
        for path in args.temporary_root.glob("mleague_hog_colour_snapshot_*")
        if path.is_dir()
    )

    checks = {
        "temporaryDirectoriesRemoved": not stale_directories,
        "onlyObservedMissingFieldAdded": migration["missingProvenanceFields"]
        == ["trainingSamples"],
        "trainingSamplesEmbedded": migration["trainingSamplesCount"] == 10277,
        "provenanceValidationPassed": validation["provenancePresent"] is True,
        "modelObjectStateMatchesFrozenBase": installed_model_hash == base_model_hash,
        "backupMatchesPreviousProduction": backup_sha == OLD_SHA256,
        "regressionClassOrderAndTop1": regression["top1Equal"]
        == regression["sampleCount"]
        == 296,
        "regressionTop3": regression["top3Equal"] == regression["sampleCount"],
        "regressionProbability": regression["maxProbabilityDelta"]
        <= regression["probabilityTolerance"]
        <= 1e-6,
        "regressionPassed": regression["passed"] is True,
        "fullAutomaticTestsPassed": tests == 435
        and failures == 0
        and errors == 0,
    }
    if not all(checks.values()):
        raise RuntimeError(f"TILE-004 evidence checks failed: {checks}")

    evidence = {
        "schemaVersion": 1,
        "artifactType": "tile004_provenance_migration_evidence",
        "manualLabelsUsed": False,
        "automaticEvaluationEligible": True,
        "goalDecisionEligible": True,
        "scope": "TILE-004 production model provenance generation/load/migration",
        "installedModel": {
            "path": str(args.installed_model),
            "sha256": installed_sha,
            "sampleCount": installed["sampleCount"],
            "classCount": installed["classCount"],
            "trainingFingerprint": installed["provenance"]["trainingFingerprint"],
            "trainingSamplesCount": len(
                installed["provenance"]["trainingSamples"]
            ),
        },
        "backupModel": {
            "path": str(args.backup_model),
            "sha256": backup_sha,
        },
        "frozenBaseModelStateHash": base_model_hash,
        "installedModelStateHash": installed_model_hash,
        "migration": migration,
        "regression": regression,
        "tests": {
            "path": str(args.pytest_xml),
            "sha256": _sha256(args.pytest_xml),
            "passed": tests - failures - errors,
            "total": tests,
            "failures": failures,
            "errors": errors,
            "skipped": skipped,
        },
        "staleTemporaryDirectories": stale_directories,
        "checks": checks,
        "unresolved": [],
    }
    _write_json(args.evidence, evidence)
    evidence_sha = _sha256(args.evidence)
    claim = {
        "schemaVersion": 1,
        "claim": {
            "kind": "done",
            "text": "TILE-004: production HOG+colour model provenance is mandatory and the installed artifact carries verified training provenance",
            "scope": "TILE-004 only; this does not claim tile-recognition accuracy or TILE-001 completion",
        },
        "artifact": {
            "path": str(args.evidence),
            "sha256": evidence_sha,
        },
        "generation": {
            "command": "python scripts/build_tile004_evidence.py (arguments recorded in repository execution log)",
            "completed": True,
            "unmodifiedProgramOutput": True,
        },
        "artifactEvidencePaths": {
            "manualLabelsUsed": "manualLabelsUsed",
            "automaticEvaluationEligible": "automaticEvaluationEligible",
            "goalDecisionEligible": "goalDecisionEligible",
        },
        "acceptanceCriteria": [
            {
                "id": key,
                "passed": passed,
                "evidence": f"checks.{key}=true in TILE-004 evidence artifact",
            }
            for key, passed in checks.items()
        ],
        "unresolved": [],
    }
    _write_json(args.claim, claim)
    print(json.dumps({"evidenceSha256": evidence_sha, "checks": checks}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
