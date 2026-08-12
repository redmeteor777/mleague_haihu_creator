from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import unquote

from .artifacts import write_json_atomic


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _decoded_round(value: Mapping[str, Any]) -> list[Any]:
    payload = value.get("payload")
    if not isinstance(payload, str):
        raise ValueError(f"round {value.get('roundId')} has no encoded payload")
    decoded = json.loads(unquote(payload))
    logs = decoded.get("log")
    if not isinstance(logs, list) or len(logs) != 1 or len(logs[0]) != 17:
        raise ValueError(f"round {value.get('roundId')} payload must contain one 17-field log")
    return logs[0]


def _comparison(
    *,
    target_ref: str,
    actual: Any,
    expected: Any,
    severity: str = "major",
    round_id: str | None = None,
    unordered: bool = False,
) -> dict[str, Any] | None:
    left = sorted(actual) if unordered else actual
    right = sorted(expected) if unordered else expected
    if left == right:
        return None
    value: dict[str, Any] = {
        "severity": severity,
        "targetRef": target_ref,
        "actual": actual,
        "expected": expected,
    }
    if round_id is not None:
        value["roundId"] = round_id
    return value


def _append(items: list[dict[str, Any]], value: dict[str, Any] | None) -> None:
    if value is not None:
        items.append(value)


def compare_compatible_raw(
    candidate: Mapping[str, Any], reference: Mapping[str, Any]
) -> tuple[dict[str, Any], ...]:
    items: list[dict[str, Any]] = []
    for field in ("gameId", "date"):
        _append(
            items,
            _comparison(
                target_ref=field,
                actual=candidate.get(field),
                expected=reference.get(field),
            ),
        )

    candidate_players = candidate.get("players", [])
    reference_players = reference.get("players", [])
    if not isinstance(candidate_players, list) or not isinstance(reference_players, list):
        raise ValueError("candidate and reference players must be lists")
    _append(
        items,
        _comparison(
            target_ref="players.length",
            actual=len(candidate_players),
            expected=len(reference_players),
        ),
    )
    for index, (actual, expected) in enumerate(zip(candidate_players, reference_players)):
        for field in ("name", "team", "rank"):
            _append(
                items,
                _comparison(
                    target_ref=f"players[{index}].{field}",
                    actual=actual.get(field),
                    expected=expected.get(field),
                ),
            )
        actual_point = actual.get("point")
        expected_point = expected.get("point")
        if actual_point != expected_point:
            severity = "major"
            if isinstance(actual_point, (int, float)) and isinstance(expected_point, (int, float)):
                severity = "minor" if abs(float(actual_point) - float(expected_point)) <= 0.1 else "major"
            _append(
                items,
                _comparison(
                    target_ref=f"players[{index}].point",
                    actual=actual_point,
                    expected=expected_point,
                    severity=severity,
                ),
            )

    candidate_rounds_raw = candidate.get("rounds", [])
    reference_rounds_raw = reference.get("rounds", [])
    if not isinstance(candidate_rounds_raw, list) or not isinstance(reference_rounds_raw, list):
        raise ValueError("candidate and reference rounds must be lists")
    candidate_ids = [str(value["roundId"]) for value in candidate_rounds_raw]
    reference_ids = [str(value["roundId"]) for value in reference_rounds_raw]
    _append(
        items,
        _comparison(
            target_ref="rounds.order",
            actual=candidate_ids,
            expected=reference_ids,
        ),
    )
    candidate_rounds = {str(value["roundId"]): value for value in candidate_rounds_raw}
    reference_rounds = {str(value["roundId"]): value for value in reference_rounds_raw}
    for round_id in candidate_ids:
        if round_id not in reference_rounds:
            continue
        actual_round = candidate_rounds[round_id]
        expected_round = reference_rounds[round_id]
        _append(
            items,
            _comparison(
                target_ref=f"rounds.{round_id}.displayName",
                round_id=round_id,
                actual=actual_round.get("round"),
                expected=expected_round.get("round"),
                severity="minor",
            ),
        )
        actual_log = _decoded_round(actual_round)
        expected_log = _decoded_round(expected_round)
        for index, name in enumerate(("roundHeader", "scoresBefore", "doraIndicators", "uraIndicators")):
            _append(
                items,
                _comparison(
                    target_ref=f"rounds.{round_id}.{name}",
                    round_id=round_id,
                    actual=actual_log[index],
                    expected=expected_log[index],
                ),
            )
        for player, base in enumerate((4, 7, 10, 13)):
            _append(
                items,
                _comparison(
                    target_ref=f"rounds.{round_id}.P{player}.initialHand",
                    round_id=round_id,
                    actual=actual_log[base],
                    expected=expected_log[base],
                    unordered=True,
                ),
            )
            _append(
                items,
                _comparison(
                    target_ref=f"rounds.{round_id}.P{player}.drawsAndCalls",
                    round_id=round_id,
                    actual=actual_log[base + 1],
                    expected=expected_log[base + 1],
                ),
            )
            _append(
                items,
                _comparison(
                    target_ref=f"rounds.{round_id}.P{player}.discardsAndDeclarations",
                    round_id=round_id,
                    actual=actual_log[base + 2],
                    expected=expected_log[base + 2],
                ),
            )
        _append(
            items,
            _comparison(
                target_ref=f"rounds.{round_id}.result",
                round_id=round_id,
                actual=actual_log[16],
                expected=expected_log[16],
            ),
        )
    return tuple(items)


def build_fact_check(
    *,
    reconstructed_path: str | Path,
    candidate_path: str | Path,
    reference_path: str | Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    reconstructed_path = Path(reconstructed_path)
    candidate_path = Path(candidate_path)
    reference_path = Path(reference_path)

    # Freeze and read video-only artifacts before opening the evaluation reference.
    reconstructed_hash = sha256_file(reconstructed_path)
    candidate_hash = sha256_file(candidate_path)
    reconstructed = json.loads(reconstructed_path.read_text(encoding="utf-8"))
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    if reconstructed.get("gameId") != candidate.get("gameId"):
        raise ValueError("reconstructed and candidate gameId do not match")

    reference_hash = sha256_file(reference_path)
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    mismatches = compare_compatible_raw(candidate, reference)
    major = [value for value in mismatches if value["severity"] == "major"]
    minor = [value for value in mismatches if value["severity"] == "minor"]
    checked_at = datetime.now().astimezone().isoformat()
    report = {
        "schemaVersion": 1,
        "artifactType": "post_freeze_fact_check",
        "gameId": candidate.get("gameId"),
        "checkedAt": checked_at,
        "videoOnlyFreeze": {
            "reconstructedPath": str(reconstructed_path),
            "reconstructedSha256": reconstructed_hash,
            "candidatePath": str(candidate_path),
            "candidateSha256": candidate_hash,
        },
        "reference": {
            "path": str(reference_path),
            "sha256": reference_hash,
            "gameId": reference.get("gameId"),
        },
        "summary": {
            "comparisonCount": len(mismatches),
            "majorCount": len(major),
            "minorCount": len(minor),
            "outputGateOpen": not major,
        },
        "mismatches": list(mismatches),
    }
    reviews = {
        "schemaVersion": 1,
        "artifactType": "review_queue",
        "gameId": candidate.get("gameId"),
        "items": [
            {
                "reviewId": f"official-result-mismatch-{index:04d}",
                "status": "open",
                "targetRef": mismatch["targetRef"],
                "reasonCode": "official_result_mismatch",
                "question": "映像のみの復元結果と事後参照データのどちらが正しいか確認する",
                "checklist": [
                    "生成時に参照データが使われていないことをハッシュで確認する",
                    "対象局の証拠フレームと復元イベントを確認する",
                    "参照値で生成結果を自動上書きしない",
                ],
                "candidates": [
                    {"source": "video_only", "value": mismatch["actual"]},
                    {"source": "reference", "value": mismatch["expected"]},
                ],
                "images": [],
                "resolution": None,
            }
            for index, mismatch in enumerate(major, start=1)
        ],
    }
    return report, reviews


def finalize_fact_checked_candidate(
    *,
    report: Mapping[str, Any],
    candidate_path: str | Path,
    evidence_path: str | Path,
    output_dir: str | Path,
) -> tuple[Path, Path]:
    if not report.get("summary", {}).get("outputGateOpen"):
        raise ValueError("fact-check has not opened the final output gate")
    candidate_path = Path(candidate_path)
    evidence_path = Path(evidence_path)
    expected_hash = report.get("videoOnlyFreeze", {}).get("candidateSha256")
    if not expected_hash or sha256_file(candidate_path) != expected_hash:
        raise ValueError("candidate changed after fact-check freeze")
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    game_id = candidate.get("gameId")
    if not game_id or evidence.get("gameId") != game_id or report.get("gameId") != game_id:
        raise ValueError("candidate, evidence and fact-check gameId do not match")
    root = Path(output_dir)
    raw_path = write_json_atomic(root / f"{game_id}.json", candidate)
    evidence_output = write_json_atomic(root / f"{game_id}.evidence.json", evidence)
    return raw_path, evidence_output
