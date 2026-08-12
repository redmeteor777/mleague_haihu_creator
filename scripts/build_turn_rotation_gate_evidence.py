from __future__ import annotations

import argparse
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from mleague_haihu_creator.turn_timeline import build_turn_timeline  # noqa: E402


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


def _river() -> dict:
    return {
        "artifactType": "reviewed_river_state_count",
        "roundId": "1z1-0",
        "source": {"rawUsedForGeneration": False},
        "players": [
            {
                "seatIndex": 0,
                "player": "A",
                "stateGroups": [[1.0], [5.0]],
                "terminalWithoutDiscardGroups": [],
            },
            {
                "seatIndex": 1,
                "player": "B",
                "stateGroups": [[2.0], [6.0]],
                "terminalWithoutDiscardGroups": [[6.0]],
            },
            {
                "seatIndex": 2,
                "player": "C",
                "stateGroups": [[3.0]],
                "terminalWithoutDiscardGroups": [],
            },
            {
                "seatIndex": 3,
                "player": "D",
                "stateGroups": [[4.0]],
                "terminalWithoutDiscardGroups": [],
            },
        ],
    }


def _normal_mismatch_river() -> dict:
    value = _river()
    value["players"][0]["stateGroups"] = [[1.0], [4.0]]
    value["players"][1]["stateGroups"] = [[5.0]]
    value["players"][1]["terminalWithoutDiscardGroups"] = []
    value["players"][2]["stateGroups"] = [[2.0], [6.0]]
    value["players"][2]["terminalWithoutDiscardGroups"] = [[6.0]]
    value["players"][3]["stateGroups"] = [[3.0]]
    return value


def _terminal_mismatch_river() -> dict:
    value = _river()
    value["players"][1]["stateGroups"] = [[2.0]]
    value["players"][1]["terminalWithoutDiscardGroups"] = []
    value["players"][2]["stateGroups"] = [[3.0], [6.0]]
    value["players"][2]["terminalWithoutDiscardGroups"] = [[6.0]]
    return value


def _matched_values(timeline: dict) -> list[bool]:
    return [
        next(
            signal["matched"]
            for signal in turn["actorResolution"]["signals"]
            if signal["kind"] == "turn_sequence_constraint"
        )
        for turn in timeline["turns"]
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pytest-xml", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--claim", type=Path, required=True)
    args = parser.parse_args()

    no_mismatch = build_turn_timeline(_river(), dealer=0)
    normal_mismatch = build_turn_timeline(_normal_mismatch_river(), dealer=0)
    terminal_mismatch = build_turn_timeline(_terminal_mismatch_river(), dealer=0)

    xml_root = ET.parse(args.pytest_xml).getroot()
    suite = xml_root if xml_root.tag == "testsuite" else xml_root.find("testsuite")
    if suite is None:
        raise ValueError("pytest XML does not contain a testsuite")
    tests = int(suite.attrib["tests"])
    failures = int(suite.attrib.get("failures", 0))
    errors = int(suite.attrib.get("errors", 0))

    checks = {
        "noMismatchRemainsVerified": (
            no_mismatch["summary"]["perPlayerActorMismatchCount"]
            == [0, 0, 0, 0]
            and no_mismatch["summary"]["unverifiedRotationTurnCount"] == 0
            and all(
                turn["verifiedAgainstOriginalRotation"]
                for turn in no_mismatch["turns"]
            )
        ),
        "normalMismatchUsesObservedActorAndResyncs": (
            [turn["actor"] for turn in normal_mismatch["turns"]]
            == [0, 2, 3, 0, 1, 2]
            and _matched_values(normal_mismatch)
            == [True, False, True, True, True, True]
        ),
        "normalMismatchKeepsOriginalRotationUnverified": (
            [
                turn["verifiedAgainstOriginalRotation"]
                for turn in normal_mismatch["turns"]
            ]
            == [True, False, False, False, False, False]
            and normal_mismatch["summary"]["perPlayerActorMismatchCount"]
            == [0, 0, 1, 0]
            and normal_mismatch["summary"]["unverifiedRotationTurnCount"] == 5
        ),
        "terminalMismatchIsIncluded": (
            _matched_values(terminal_mismatch)[-1] is False
            and terminal_mismatch["turns"][-1][
                "verifiedAgainstOriginalRotation"
            ]
            is False
            and terminal_mismatch["summary"]["perPlayerActorMismatchCount"]
            == [0, 0, 1, 0]
            and terminal_mismatch["summary"]["unverifiedRotationTurnCount"] == 1
        ),
        "fullAutomaticTestsPassed": tests == 444
        and failures == 0
        and errors == 0,
    }
    if not all(checks.values()):
        raise RuntimeError(f"turn rotation gate evidence checks failed: {checks}")

    files = [
        REPOSITORY_ROOT / "src/mleague_haihu_creator/turn_timeline.py",
        REPOSITORY_ROOT / "tests/test_turn_timeline.py",
    ]
    evidence = {
        "schemaVersion": 1,
        "artifactType": "turn_rotation_consistency_evidence",
        "manualLabelsUsed": False,
        "automaticEvaluationEligible": True,
        "goalDecisionEligible": True,
        "scope": (
            "build_turn_timeline actor mismatch continuation, original-rotation "
            "verification flags, and per-seat mismatch summaries"
        ),
        "excludedScope": [
            "reconstruct_manifest/workflow wiring",
            "terminal kinds other than the existing tsumo shape",
            "multiple ron and pao",
            "other subject-resolution paths",
            "real-video accuracy",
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
        "cases": {
            "noMismatch": no_mismatch,
            "normalMismatch": normal_mismatch,
            "terminalMismatch": terminal_mismatch,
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
                "build_turn_timeline records actor mismatches without aborting "
                "and preserves original-rotation verification state"
            ),
            "scope": evidence["scope"],
        },
        "artifact": {"path": str(args.evidence), "sha256": evidence_sha},
        "generation": {
            "command": (
                "python scripts/build_turn_rotation_gate_evidence.py "
                "--pytest-xml tmp/turn_rotation_gate/pytest_full.xml "
                "--evidence tmp/turn_rotation_gate/evidence.json "
                "--claim tmp/turn_rotation_gate/claim.json"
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
