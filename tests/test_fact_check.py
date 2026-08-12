from __future__ import annotations

import hashlib
import json
from urllib.parse import quote

from mleague_haihu_creator.fact_check import (
    build_fact_check,
    compare_compatible_raw,
    finalize_fact_checked_candidate,
)


def _raw(*, discard: int = 11, reversed_hand: bool = False) -> dict:
    hand = list(range(11, 20)) + [21, 22, 23, 24]
    if reversed_hand:
        hand.reverse()
    log: list[object] = [[0, 0, 0], [25000] * 4, [41], []]
    for player in range(4):
        log.extend([hand, [31] if player == 0 else [], [discard] if player == 0 else []])
    log.append(["流局", [0, 0, 0, 0]])
    payload = quote(json.dumps({"log": [log]}, separators=(",", ":")), safe="")
    return {
        "gameId": "g",
        "date": "2025-09-25",
        "players": [
            {"name": f"P{i}", "team": f"T{i}", "point": 0.0, "rank": i + 1}
            for i in range(4)
        ],
        "rounds": [{"roundId": "1z1-0", "round": "東1局0本場", "payload": payload}],
    }


def test_initial_hands_are_compared_as_multisets() -> None:
    assert compare_compatible_raw(_raw(), _raw(reversed_hand=True)) == ()


def test_fact_check_records_freeze_hash_and_opens_gate_when_equal(tmp_path) -> None:
    reconstructed_path = tmp_path / "reconstructed.json"
    candidate_path = tmp_path / "candidate.json"
    reference_path = tmp_path / "reference.json"
    reconstructed_path.write_text(json.dumps({"gameId": "g", "rounds": []}), encoding="utf-8")
    candidate_path.write_text(json.dumps(_raw()), encoding="utf-8")
    reference_path.write_text(json.dumps(_raw()), encoding="utf-8")

    report, reviews = build_fact_check(
        reconstructed_path=reconstructed_path,
        candidate_path=candidate_path,
        reference_path=reference_path,
    )

    expected_hash = hashlib.sha256(reconstructed_path.read_bytes()).hexdigest()
    assert report["videoOnlyFreeze"]["reconstructedSha256"] == expected_hash
    assert report["summary"] == {
        "comparisonCount": 0,
        "majorCount": 0,
        "minorCount": 0,
        "outputGateOpen": True,
    }
    assert reviews["items"] == []


def test_major_raw_mismatch_closes_gate_and_creates_review(tmp_path) -> None:
    reconstructed_path = tmp_path / "reconstructed.json"
    candidate_path = tmp_path / "candidate.json"
    reference_path = tmp_path / "reference.json"
    reconstructed_path.write_text(json.dumps({"gameId": "g", "rounds": []}), encoding="utf-8")
    candidate_path.write_text(json.dumps(_raw(discard=11)), encoding="utf-8")
    reference_path.write_text(json.dumps(_raw(discard=12)), encoding="utf-8")

    report, reviews = build_fact_check(
        reconstructed_path=reconstructed_path,
        candidate_path=candidate_path,
        reference_path=reference_path,
    )

    assert report["summary"]["majorCount"] == 1
    assert report["summary"]["outputGateOpen"] is False
    assert reviews["items"][0]["reasonCode"] == "official_result_mismatch"
    assert reviews["items"][0]["candidates"][0]["value"] == [11]


def test_clean_fact_check_promotes_unchanged_candidate(tmp_path) -> None:
    reconstructed_path = tmp_path / "reconstructed.json"
    candidate_path = tmp_path / "candidate.json"
    evidence_path = tmp_path / "candidate.evidence.json"
    reference_path = tmp_path / "reference.json"
    reconstructed_path.write_text(json.dumps({"gameId": "g", "rounds": []}), encoding="utf-8")
    candidate_path.write_text(json.dumps(_raw()), encoding="utf-8")
    evidence_path.write_text(json.dumps({"gameId": "g"}), encoding="utf-8")
    reference_path.write_text(json.dumps(_raw()), encoding="utf-8")
    report, _ = build_fact_check(
        reconstructed_path=reconstructed_path,
        candidate_path=candidate_path,
        reference_path=reference_path,
    )

    raw_path, final_evidence = finalize_fact_checked_candidate(
        report=report,
        candidate_path=candidate_path,
        evidence_path=evidence_path,
        output_dir=tmp_path / "final",
    )

    assert raw_path.name == "g.json"
    assert final_evidence.name == "g.evidence.json"


def test_changed_candidate_cannot_be_promoted(tmp_path) -> None:
    reconstructed_path = tmp_path / "reconstructed.json"
    candidate_path = tmp_path / "candidate.json"
    evidence_path = tmp_path / "candidate.evidence.json"
    reference_path = tmp_path / "reference.json"
    reconstructed_path.write_text(json.dumps({"gameId": "g", "rounds": []}), encoding="utf-8")
    candidate_path.write_text(json.dumps(_raw()), encoding="utf-8")
    evidence_path.write_text(json.dumps({"gameId": "g"}), encoding="utf-8")
    reference_path.write_text(json.dumps(_raw()), encoding="utf-8")
    report, _ = build_fact_check(
        reconstructed_path=reconstructed_path,
        candidate_path=candidate_path,
        reference_path=reference_path,
    )
    candidate_path.write_text(json.dumps(_raw(discard=12)), encoding="utf-8")

    import pytest

    with pytest.raises(ValueError, match="changed after"):
        finalize_fact_checked_candidate(
            report=report,
            candidate_path=candidate_path,
            evidence_path=evidence_path,
            output_dir=tmp_path / "final",
        )
