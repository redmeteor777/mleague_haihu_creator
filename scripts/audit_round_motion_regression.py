from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any
from xml.etree import ElementTree


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _junit_counts(path: Path) -> dict[str, int]:
    root = ElementTree.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    return {
        key: sum(int(suite.attrib.get(key, 0)) for suite in suites)
        for key in ("tests", "failures", "errors", "skipped")
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--motions", type=Path, required=True)
    parser.add_argument("--calls", type=Path, required=True)
    parser.add_argument("--junit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    scenes = _read_json(args.scenes)
    motions = _read_json(args.motions)
    calls = _read_json(args.calls)
    junit = _junit_counts(args.junit)
    transitions = scenes.get("roundTransitions", [])
    east3 = next(
        (value for value in transitions if value.get("expectedRoundId") == "1z3-0"),
        None,
    )
    first_east3_reading = next(
        (
            value
            for value in scenes.get("frames", [])
            if value.get("roundLabel") == "東3局"
        ),
        None,
    )
    event_times = {
        float(value["timestampSeconds"])
        for value in motions.get("events", [])
    }
    suppressed = motions.get("automaticCrossShotDeduplication", {}).get(
        "suppressed", []
    )
    call_events = calls.get("events", [])

    checks = {
        "all_sources_automatic": all(
            artifact.get("manualLabelsUsed") is False
            for artifact in (scenes, motions, calls)
        ),
        "junit_passed": (
            junit["tests"] > 0
            and junit["failures"] == 0
            and junit["errors"] == 0
        ),
        "east3_transition_uses_first_resolved_reading": (
            east3 is not None
            and first_east3_reading is not None
            and float(east3["candidateStartSeconds"])
            == float(first_east3_reading["timestampSeconds"])
        ),
        "known_portrait_motion_candidates_absent": (
            607.541667 not in event_times and 613.041667 not in event_times
        ),
        "isolated_boundary_duplicate_suppressed": any(
            value.get("reason") == "isolated_then_observed_motion"
            for value in suppressed
        ),
        "candidate_promotion_remains_closed": (
            motions.get("summary", {}).get("candidatePromotionEligible") is False
            and motions.get("summary", {}).get("boundaryDecisionEligible") is False
        ),
        "one_call_state_bracketed": (
            len(call_events) == 1
            and call_events[0].get("status") == "bracketed"
        ),
    }
    passed = all(checks.values())
    result = {
        "schemaVersion": 1,
        "artifactType": "round_motion_regression_audit",
        "scope": "existing full sample East-2 component regression",
        "sources": [
            {"path": str(path), "sha256": _sha256(path)}
            for path in (args.scenes, args.motions, args.calls, args.junit)
        ],
        "checks": checks,
        "metrics": {
            "roundOcrReadingCount": scenes.get("roundOcr", {}).get(
                "readingCount"
            ),
            "roundOcrResolvedCount": scenes.get("roundOcr", {}).get(
                "resolvedReadingCount"
            ),
            "east3CandidateStartSeconds": (
                None if east3 is None else east3.get("candidateStartSeconds")
            ),
            "discardMotionCandidateCount": motions.get("summary", {}).get(
                "candidateCount"
            ),
            "callBracketCount": len(call_events),
            "tests": junit,
        },
        "status": "passed" if passed else "failed",
        "manualLabelsUsed": False,
        "automaticEvaluationEligible": True,
        "goalDecisionEligible": False,
        "limitations": [
            "This audit validates regression behavior, not real-world boundary accuracy.",
            "Discard candidate count is not a one-to-one discard match.",
            "The video is an existing development sample, not an unseen evaluation video.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0 if passed else 3


if __name__ == "__main__":
    raise SystemExit(main())
