from __future__ import annotations

import argparse
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from mleague_haihu_creator.physical_timeline import (  # noqa: E402
    validate_river_remaining_tile_count,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _discards(count: int, removed_indexes: set[int] | None = None) -> list[dict]:
    removed_indexes = removed_indexes or set()
    return [
        {
            "eventRef": f"discard-{index:02d}",
            "postDiscardOutcome": {
                "kind": (
                    "removed_by_call"
                    if index in removed_indexes
                    else "river_persisted"
                )
            },
        }
        for index in range(count)
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pytest-xml", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--claim", type=Path, required=True)
    args = parser.parse_args()

    east1 = validate_river_remaining_tile_count(
        _discards(56, {3, 14, 28, 45}),
        completed_kan_count=0,
        terminal_kind="tsumo",
        round_id="1z1-0",
    )
    over_limit = validate_river_remaining_tile_count(
        _discards(71),
        completed_kan_count=0,
        terminal_kind="unknown",
        round_id="synthetic-over-limit",
    )
    exhaustive_mismatch = validate_river_remaining_tile_count(
        _discards(69),
        completed_kan_count=0,
        terminal_kind="exhaustive_draw",
        round_id="synthetic-exhaustive-mismatch",
    )
    exhaustive_equal = validate_river_remaining_tile_count(
        _discards(70, {10}),
        completed_kan_count=1,
        terminal_kind="exhaustive_draw",
        round_id="synthetic-exhaustive-equal",
    )

    xml_root = ET.parse(args.pytest_xml).getroot()
    suite = xml_root if xml_root.tag == "testsuite" else xml_root.find("testsuite")
    if suite is None:
        raise ValueError("pytest XML does not contain a testsuite")
    tests = int(suite.attrib["tests"])
    failures = int(suite.attrib.get("failures", 0))
    errors = int(suite.attrib.get("errors", 0))

    checks = {
        "east1SyntheticCount": east1["status"] == "passed"
        and east1["counts"]["discardActionCount"] == 56
        and east1["counts"]["removedFromRiverDiscardCount"] == 4
        and east1["counts"]["riverRemainingTileCount"] == 52,
        "upperBoundExcessRejected": over_limit["status"] == "rejected"
        and any(
            issue["code"] == "river_remaining_tile_count_exceeds_limit"
            and issue["severity"] == "error"
            for issue in over_limit["issues"]
        ),
        "exhaustiveMismatchRejected": exhaustive_mismatch["status"]
        == "rejected"
        and any(
            issue["code"] == "exhaustive_draw_river_count_mismatch"
            and issue["severity"] == "error"
            for issue in exhaustive_mismatch["issues"]
        ),
        "exhaustiveEqualityAccepted": exhaustive_equal["status"] == "passed"
        and exhaustive_equal["counts"]["riverRemainingTileCount"]
        == exhaustive_equal["counts"]["maximumRiverRemainingTileCount"]
        == 69,
        "fullAutomaticTestsPassed": tests == 439
        and failures == 0
        and errors == 0,
    }
    if not all(checks.values()):
        raise RuntimeError(f"river count gate evidence checks failed: {checks}")

    source = REPOSITORY_ROOT / "src/mleague_haihu_creator/physical_timeline.py"
    test_source = REPOSITORY_ROOT / "tests/test_physical_timeline.py"
    evidence = {
        "schemaVersion": 1,
        "artifactType": "river_remaining_tile_count_gate_evidence",
        "manualLabelsUsed": False,
        "automaticEvaluationEligible": True,
        "goalDecisionEligible": True,
        "scope": "standard river remaining count function and unit tests only",
        "excludedScope": [
            "production workflow/CLI wiring",
            "stopping an actual run",
            "GATE-001 end-to-end behavior",
            "real-video accuracy",
        ],
        "source": {"path": str(source), "sha256": _sha256(source)},
        "testSource": {"path": str(test_source), "sha256": _sha256(test_source)},
        "pytest": {
            "path": str(args.pytest_xml),
            "sha256": _sha256(args.pytest_xml),
            "passed": tests - failures - errors,
            "total": tests,
            "failures": failures,
            "errors": errors,
        },
        "cases": {
            "east1Synthetic": east1,
            "overLimit": over_limit,
            "exhaustiveMismatch": exhaustive_mismatch,
            "exhaustiveEqual": exhaustive_equal,
        },
        "checks": checks,
        "unresolved": [],
    }
    _write_json(args.evidence, evidence)
    evidence_sha = _sha256(args.evidence)
    claim = {
        "schemaVersion": 1,
        "claim": {
            "kind": "done",
            "text": "The standard river remaining tile count validator and its unit tests are implemented",
            "scope": "function and unit tests only; production pipeline wiring is explicitly excluded",
        },
        "artifact": {"path": str(args.evidence), "sha256": evidence_sha},
        "generation": {
            "command": "python scripts/build_river_count_gate_evidence.py --pytest-xml tmp/river_count_gate/pytest_full.xml --evidence tmp/river_count_gate/evidence.json --claim tmp/river_count_gate/claim.json",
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
                "evidence": f"checks.{key}=true in evidence artifact",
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
