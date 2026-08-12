from __future__ import annotations

import argparse
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from mleague_haihu_creator.reconstruction_pipeline import reconstruct_manifest  # noqa: E402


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


def _event(event_ref: str, kind: str, timestamp: float, actor: int) -> dict:
    value = {
        "eventRef": event_ref,
        "kind": kind,
        "timestampSeconds": timestamp,
        "actorCandidates": [actor],
        "evidence": [
            {"role": role, "image": f"{event_ref}-{role}.jpg"}
            for role in ("before", "action", "after")
        ],
    }
    if kind == "draw":
        value["drawSource"] = "normal"
    return value


def _over_limit_manifest() -> dict:
    events = []
    for index in range(71):
        events.extend(
            (
                _event(f"draw-{index:02d}", "draw", float(index * 2), index % 4),
                _event(
                    f"discard-{index:02d}",
                    "discard",
                    float(index * 2 + 1),
                    index % 4,
                ),
            )
        )
    return {
        "schemaVersion": 1,
        "gameId": "synthetic-river-count-wiring",
        "rounds": [
            {
                "roundId": "1z1-0",
                "physicalTimeline": {
                    "events": events,
                    "terminal": {"kind": "ron"},
                },
            }
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pytest-xml", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--claim", type=Path, required=True)
    args = parser.parse_args()

    reconstructed, reviews = reconstruct_manifest(_over_limit_manifest())
    review_items = reviews["items"]
    issue_codes = {
        issue["code"]
        for item in review_items
        for issue in item.get("candidates", [])
    }

    xml_root = ET.parse(args.pytest_xml).getroot()
    suite = xml_root if xml_root.tag == "testsuite" else xml_root.find("testsuite")
    if suite is None:
        raise ValueError("pytest XML does not contain a testsuite")
    tests = int(suite.attrib["tests"])
    failures = int(suite.attrib.get("failures", 0))
    errors = int(suite.attrib.get("errors", 0))

    checks = {
        "overLimitRoundExcludedFromEligibleRounds": (
            reconstructed["summary"]["roundCount"] == 0
        ),
        "overLimitRoundAddedToGatedReview": (
            reconstructed["summary"]["requestedRoundCount"] == 1
            and reconstructed["summary"]["reviewRoundCount"] == 1
            and len(review_items) == 1
            and review_items[0]["reasonCode"] == "physical_timeline_gate_failed"
        ),
        "riverLimitIssuePropagated": (
            "river_remaining_tile_count_exceeds_limit" in issue_codes
        ),
        "fullAutomaticTestsPassed": (
            tests == 441 and failures == 0 and errors == 0
        ),
    }
    if not all(checks.values()):
        raise RuntimeError(f"river count wiring evidence checks failed: {checks}")

    files = [
        REPOSITORY_ROOT / "src/mleague_haihu_creator/physical_timeline.py",
        REPOSITORY_ROOT / "src/mleague_haihu_creator/reconstruction_pipeline.py",
        REPOSITORY_ROOT / "tests/test_physical_timeline.py",
        REPOSITORY_ROOT / "tests/test_reconstruction_pipeline.py",
    ]
    evidence = {
        "schemaVersion": 1,
        "artifactType": "river_remaining_tile_count_wiring_evidence",
        "manualLabelsUsed": False,
        "automaticEvaluationEligible": True,
        "goalDecisionEligible": True,
        "scope": (
            "validate_river_remaining_tile_count integration into "
            "validate_physical_timeline and existing reconstruct_manifest gating"
        ),
        "excludedScope": [
            "per-player turn limits and call-count consistency",
            "real-video accuracy",
            "workflow.py changes",
        ],
        "files": [
            {"path": str(path), "sha256": _sha256(path)} for path in files
        ],
        "pytest": {
            "path": str(args.pytest_xml),
            "sha256": _sha256(args.pytest_xml),
            "passed": tests - failures - errors,
            "total": tests,
            "failures": failures,
            "errors": errors,
        },
        "syntheticRun": {
            "reconstructedSummary": reconstructed["summary"],
            "reviewItems": review_items,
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
            "text": (
                "The river remaining tile count validator is connected to "
                "the existing physical timeline reconstruction gate"
            ),
            "scope": evidence["scope"],
        },
        "artifact": {"path": str(args.evidence), "sha256": evidence_sha},
        "generation": {
            "command": (
                "python scripts/build_river_count_wiring_evidence.py "
                "--pytest-xml tmp/river_count_wiring/pytest_full.xml "
                "--evidence tmp/river_count_wiring/evidence.json "
                "--claim tmp/river_count_wiring/claim.json"
            ),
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
