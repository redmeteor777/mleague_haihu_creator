from __future__ import annotations

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pytest-xml", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--claim", type=Path, required=True)
    args = parser.parse_args()

    xml_root = ET.parse(args.pytest_xml).getroot()
    suites = [xml_root] if xml_root.tag == "testsuite" else list(
        xml_root.findall("testsuite")
    )
    if not suites:
        raise ValueError("pytest XML does not contain a testsuite")
    tests = sum(int(suite.attrib["tests"]) for suite in suites)
    failures = sum(int(suite.attrib.get("failures", 0)) for suite in suites)
    errors = sum(int(suite.attrib.get("errors", 0)) for suite in suites)
    cases = {
        case.attrib.get("name", ""): {
            "failed": case.find("failure") is not None,
            "errored": case.find("error") is not None,
            "skipped": case.find("skipped") is not None,
        }
        for suite in suites
        for case in suite.findall("testcase")
    }

    no_review_case = cases.get(
        "test_run_pipeline_reuses_completed_stages_and_can_promote_final"
    )
    gated_case = cases.get(
        "test_run_pipeline_finishes_with_distinct_status_when_round_is_gated"
    )
    checks = {
        "noReviewKeepsCompleteAndExitZero": bool(no_review_case)
        and not any(no_review_case.values()),
        "gatedRoundUsesDistinctStatusAndExitFive": bool(gated_case)
        and not any(gated_case.values()),
        "gatedRoundStillExportsAndFinalizes": bool(gated_case)
        and not any(gated_case.values()),
        "reviewCountPersistedInRunState": bool(gated_case)
        and not any(gated_case.values()),
        "fullAutomaticTestsPassed": tests == 442
        and failures == 0
        and errors == 0,
    }
    if not all(checks.values()):
        raise RuntimeError(f"workflow review-status evidence checks failed: {checks}")

    files = [
        REPOSITORY_ROOT / "src/mleague_haihu_creator/workflow.py",
        REPOSITORY_ROOT / "tests/test_workflow.py",
    ]
    evidence = {
        "schemaVersion": 1,
        "artifactType": "workflow_reconstruction_review_status_evidence",
        "manualLabelsUsed": False,
        "automaticEvaluationEligible": True,
        "goalDecisionEligible": True,
        "scope": (
            "propagate reconstruction review count to run state and distinguish "
            "review-complete runs without stopping export/finalize"
        ),
        "excludedScope": [
            "reconstruction gate reason changes",
            "per-player action-count gates",
            "fact-check gate behavior changes",
            "real-video accuracy",
        ],
        "statusAndExitCodeContract": {
            "complete": 0,
            "participant_or_validation_stopped": 3,
            "official_result_mismatch": 4,
            "complete_with_reconstruction_reviews": 5,
            "candidate_ready_with_reconstruction_reviews": 5,
        },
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
            "targetCases": {
                "noReview": no_review_case,
                "gatedRound": gated_case,
            },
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
                "Reconstruction reviews are visible in the run outcome without "
                "stopping eligible-round export and finalization"
            ),
            "scope": evidence["scope"],
        },
        "artifact": {"path": str(args.evidence), "sha256": evidence_sha},
        "generation": {
            "command": (
                "python scripts/build_workflow_review_status_evidence.py "
                "--pytest-xml tmp/workflow_review_status/pytest_full.xml "
                "--evidence tmp/workflow_review_status/evidence.json "
                "--claim tmp/workflow_review_status/claim.json"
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
