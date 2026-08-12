#!/usr/bin/env python3
"""Reject unsupported status, completion, accuracy, and match claims."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import tempfile
from pathlib import Path
from typing import Any


VALID_KINDS = {"candidate", "observed", "validated", "done", "success", "accuracy", "match"}
VALIDATED_KINDS = {"validated", "done", "success", "accuracy", "match"}
GOAL_KINDS = {"done", "success"}
METRIC_KINDS = {"accuracy", "match"}
OVERCLAIM_TERMS = re.compile(
    r"(?:done|complete(?:d)?|success|accur(?:acy|ate)|validated|verified|"
    r"完了|成功|精度|一致率|完全一致|検証済み|確認済み|確定)",
    re.IGNORECASE,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_path(payload: Any, path: str) -> Any:
    current = payload
    for part in path.split("."):
        if not part:
            raise KeyError(path)
        if isinstance(current, list):
            current = current[int(part)]
        elif isinstance(current, dict):
            current = current[part]
        else:
            raise KeyError(path)
    return current


def _resolve(raw: str, manifest_path: Path, repo_root: Path) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path.resolve()
    repo_candidate = (repo_root / path).resolve()
    if repo_candidate.exists():
        return repo_candidate
    return (manifest_path.parent / path).resolve()


def verify(manifest_path: Path, repo_root: Path) -> dict[str, Any]:
    failures: list[str] = []
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - command-line guard
        return {"passed": False, "failures": [f"manifest_read_error: {exc}"]}

    if manifest.get("schemaVersion") != 1:
        failures.append("schemaVersion must equal 1")

    claim = manifest.get("claim") or {}
    kind = claim.get("kind")
    text = str(claim.get("text") or "").strip()
    scope = str(claim.get("scope") or "").strip()
    if kind not in VALID_KINDS:
        failures.append(f"claim.kind must be one of {sorted(VALID_KINDS)}")
    if not text:
        failures.append("claim.text is required")
    if not scope:
        failures.append("claim.scope is required")
    if kind in {"candidate", "observed"} and OVERCLAIM_TERMS.search(text):
        failures.append(f"claim.text overstates the declared {kind} state")

    generation = manifest.get("generation") or {}
    if not str(generation.get("command") or "").strip():
        failures.append("generation.command is required")
    if generation.get("completed") is not True:
        failures.append("generation.completed must be true")
    if generation.get("unmodifiedProgramOutput") is not True:
        failures.append("generation.unmodifiedProgramOutput must be true")

    artifact_spec = manifest.get("artifact") or {}
    artifact_path: Path | None = None
    artifact: Any = None
    raw_artifact_path = str(artifact_spec.get("path") or "")
    if not raw_artifact_path:
        failures.append("artifact.path is required")
    else:
        artifact_path = _resolve(raw_artifact_path, manifest_path, repo_root)
        if not artifact_path.is_file():
            failures.append(f"artifact does not exist: {artifact_path}")
        else:
            expected_hash = str(artifact_spec.get("sha256") or "").lower()
            actual_hash = _sha256(artifact_path)
            if not expected_hash:
                failures.append("artifact.sha256 is required")
            elif expected_hash != actual_hash:
                failures.append("artifact.sha256 does not match the untouched artifact")
            try:
                artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
            except Exception as exc:
                failures.append(f"artifact must be JSON: {exc}")

    evidence_paths = manifest.get("artifactEvidencePaths") or {}

    def require_artifact_value(name: str, expected: Any) -> None:
        path = evidence_paths.get(name)
        if not isinstance(path, str) or not path:
            failures.append(f"artifactEvidencePaths.{name} is required")
            return
        if artifact is None:
            return
        try:
            actual = _json_path(artifact, path)
        except (KeyError, IndexError, ValueError, TypeError):
            failures.append(f"artifact JSON path not found for {name}: {path}")
            return
        if actual is not expected:
            failures.append(f"artifact {path} must be {expected!r}, got {actual!r}")

    require_artifact_value("manualLabelsUsed", False)
    if kind in VALIDATED_KINDS:
        require_artifact_value("automaticEvaluationEligible", True)
    if kind in GOAL_KINDS:
        require_artifact_value("goalDecisionEligible", True)

    criteria = manifest.get("acceptanceCriteria")
    if kind in VALIDATED_KINDS:
        if not isinstance(criteria, list) or not criteria:
            failures.append("validated-or-higher claims require non-empty acceptanceCriteria")
        else:
            for index, criterion in enumerate(criteria):
                if not str(criterion.get("id") or "").strip():
                    failures.append(f"acceptanceCriteria[{index}].id is required")
                if criterion.get("passed") is not True:
                    failures.append(f"acceptance criterion did not pass: {criterion.get('id', index)}")
                if not str(criterion.get("evidence") or "").strip():
                    failures.append(f"acceptanceCriteria[{index}].evidence is required")

    unresolved = manifest.get("unresolved")
    if not isinstance(unresolved, list):
        failures.append("unresolved must be a list")
    elif kind in GOAL_KINDS and unresolved:
        failures.append("done/success claims cannot contain unresolved items")

    if kind in METRIC_KINDS:
        metric = manifest.get("metric") or {}
        numerator = metric.get("numerator")
        denominator = metric.get("denominator")
        not_evaluable = metric.get("notEvaluable")
        reported = metric.get("reportedValue")
        if not isinstance(numerator, int) or isinstance(numerator, bool):
            failures.append("metric.numerator must be an integer")
        if not isinstance(denominator, int) or isinstance(denominator, bool) or denominator <= 0:
            failures.append("metric.denominator must be a positive integer")
        if not isinstance(not_evaluable, int) or isinstance(not_evaluable, bool) or not_evaluable < 0:
            failures.append("metric.notEvaluable must be a non-negative integer")
        if isinstance(numerator, int) and isinstance(denominator, int) and denominator > 0:
            if numerator < 0 or numerator > denominator:
                failures.append("metric.numerator must be within the evaluable denominator")
            expected_value = numerator / denominator
            if not isinstance(reported, (int, float)) or isinstance(reported, bool):
                failures.append("metric.reportedValue must be numeric")
            elif not math.isclose(float(reported), expected_value, rel_tol=1e-9, abs_tol=1e-12):
                failures.append("metric.reportedValue does not equal numerator / denominator")

        truth = manifest.get("groundTruth") or {}
        if truth.get("used") is not True:
            failures.append("accuracy/match claims require groundTruth.used=true")
        if truth.get("independentFromPrediction") is not True:
            failures.append("Ground Truth must be independent from prediction")
        if truth.get("frozenBeforeGeneration") is not True:
            failures.append("Ground Truth must be frozen before generation")
        truth_path_raw = str(truth.get("path") or "")
        if not truth_path_raw:
            failures.append("groundTruth.path is required")
        else:
            truth_path = _resolve(truth_path_raw, manifest_path, repo_root)
            if not truth_path.is_file():
                failures.append(f"Ground Truth does not exist: {truth_path}")
            else:
                expected_truth_hash = str(truth.get("sha256") or "").lower()
                if not expected_truth_hash:
                    failures.append("groundTruth.sha256 is required")
                elif expected_truth_hash != _sha256(truth_path):
                    failures.append("groundTruth.sha256 does not match")

    return {
        "passed": not failures,
        "claimKind": kind,
        "claimScope": scope,
        "artifact": str(artifact_path) if artifact_path else None,
        "failures": failures,
    }


def manifest_template(kind: str) -> dict[str, Any]:
    template: dict[str, Any] = {
        "schemaVersion": 1,
        "claim": {"kind": kind, "text": "REPLACE_ME", "scope": "REPLACE_ME"},
        "artifact": {"path": "path/to/untouched-artifact.json", "sha256": "REPLACE_ME"},
        "generation": {
            "command": "REPLACE_ME",
            "completed": True,
            "unmodifiedProgramOutput": True,
        },
        "artifactEvidencePaths": {"manualLabelsUsed": "manualLabelsUsed"},
        "acceptanceCriteria": [],
        "unresolved": [],
    }
    if kind in VALIDATED_KINDS:
        template["artifactEvidencePaths"]["automaticEvaluationEligible"] = (
            "automaticEvaluationEligible"
        )
        template["acceptanceCriteria"] = [
            {"id": "REPLACE_ME", "passed": False, "evidence": "REPLACE_ME"}
        ]
    if kind in GOAL_KINDS:
        template["artifactEvidencePaths"]["goalDecisionEligible"] = "goalDecisionEligible"
    if kind in METRIC_KINDS:
        template["metric"] = {
            "name": "REPLACE_ME",
            "numerator": 0,
            "denominator": 1,
            "notEvaluable": 0,
            "reportedValue": 0.0,
        }
        template["groundTruth"] = {
            "used": True,
            "path": "path/to/frozen-ground-truth.json",
            "sha256": "REPLACE_ME",
            "independentFromPrediction": False,
            "frozenBeforeGeneration": False,
        }
    return template


def _self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}
    with tempfile.TemporaryDirectory() as raw_tmp:
        root = Path(raw_tmp)
        artifact = root / "artifact.json"
        artifact.write_text(
            json.dumps(
                {
                    "manualLabelsUsed": False,
                    "automaticEvaluationEligible": True,
                    "goalDecisionEligible": True,
                }
            ),
            encoding="utf-8",
        )
        manifest = root / "claim.json"
        valid = {
            "schemaVersion": 1,
            "claim": {"kind": "done", "text": "component Done", "scope": "self-test"},
            "artifact": {"path": str(artifact), "sha256": _sha256(artifact)},
            "generation": {
                "command": "self-test",
                "completed": True,
                "unmodifiedProgramOutput": True,
            },
            "artifactEvidencePaths": {
                "manualLabelsUsed": "manualLabelsUsed",
                "automaticEvaluationEligible": "automaticEvaluationEligible",
                "goalDecisionEligible": "goalDecisionEligible",
            },
            "acceptanceCriteria": [{"id": "self", "passed": True, "evidence": "self-test"}],
            "unresolved": [],
        }
        manifest.write_text(json.dumps(valid), encoding="utf-8")
        checks["validDoneAccepted"] = verify(manifest, root)["passed"]
        invalid = dict(valid)
        invalid["artifact"] = dict(valid["artifact"])
        invalid["artifact"]["sha256"] = "0" * 64
        manifest.write_text(json.dumps(invalid), encoding="utf-8")
        checks["wrongArtifactHashRejected"] = not verify(manifest, root)["passed"]

        observed_overclaim = manifest_template("observed")
        observed_overclaim["claim"] = {
            "kind": "observed",
            "text": "処理は完了した",
            "scope": "self-test",
        }
        observed_overclaim["artifact"] = {
            "path": str(artifact),
            "sha256": _sha256(artifact),
        }
        observed_overclaim["generation"]["command"] = "self-test"
        manifest.write_text(json.dumps(observed_overclaim), encoding="utf-8")
        checks["observedOverclaimRejected"] = not verify(manifest, root)["passed"]

        unresolved_done = dict(valid)
        unresolved_done["unresolved"] = ["not actually finished"]
        manifest.write_text(json.dumps(unresolved_done), encoding="utf-8")
        checks["unresolvedDoneRejected"] = not verify(manifest, root)["passed"]
    return {
        "artifactType": "evidence_gated_reporting_self_test",
        "manualLabelsUsed": False,
        "automaticEvaluationEligible": True,
        "goalDecisionEligible": False,
        "selfTestPassed": all(checks.values()),
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", nargs="?", type=Path)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--print-template", choices=sorted(VALID_KINDS))
    args = parser.parse_args()
    if args.self_test:
        result = _self_test()
        rendered = json.dumps(result, ensure_ascii=False, indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0 if result["selfTestPassed"] else 1
    if args.print_template:
        print(json.dumps(manifest_template(args.print_template), ensure_ascii=False, indent=2))
        return 0
    if args.manifest is None:
        parser.error("manifest is required unless --self-test is used")
    result = verify(args.manifest.resolve(), args.repo_root.resolve())
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
