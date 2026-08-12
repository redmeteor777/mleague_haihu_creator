from __future__ import annotations

import json
import shutil

from mleague_haihu_creator.workflow import run_manifest_pipeline


HANDS = (
    (11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 24),
    (21, 22, 23, 24, 25, 26, 27, 28, 29, 31, 32, 33, 34),
    (31, 32, 33, 34, 35, 36, 37, 38, 39, 41, 42, 43, 44),
    (11, 12, 13, 21, 22, 23, 31, 32, 33, 45, 46, 47, 19),
)
TEAMS = (
    "KONAMI麻雀格闘倶楽部",
    "EX風林火山",
    "BEAST X",
    "セガサミーフェニックス",
)


def _manifest() -> dict:
    return {
        "schemaVersion": 1,
        "gameId": "g",
        "rounds": [
            {
                "roundId": "1z1-0",
                "dealer": 0,
                "scoresBefore": [25000, 25000, 25000, 25000],
                "initialHands": [
                    {
                        "player": player,
                        "candidates": [{"tiles": list(hand), "logScore": 0.0}],
                    }
                    for player, hand in enumerate(HANDS)
                ],
                "observations": [
                    {
                        "observationRef": "hand-001",
                        "handCandidates": [
                            {
                                "tiles": [
                                    11, 12, 13, 14, 15, 16, 17,
                                    18, 19, 21, 22, 23, 25,
                                ],
                                "logScore": -0.05,
                            }
                        ],
                        "subjectCandidates": [{"player": 0, "logScore": 0.0}],
                    }
                ],
                "resultObservation": {
                    "observationRef": "result-001",
                    "resultTypes": [{"value": "agari", "score": 0.99}],
                    "winners": [{"value": 1, "score": 0.99}],
                    "discarders": [{"value": 0, "score": 0.99}],
                    "isTsumo": [{"value": False, "score": 0.99}],
                    "scoreDeltas": [{"value": [-8000, 8000, 0, 0], "score": 0.99}],
                    "scoresAfter": [{"value": [17000, 33000, 25000, 25000], "score": 0.99}],
                    "detailTexts": [{"value": "ロン", "score": 0.99}],
                    "evidenceRefs": ["result-frame"],
                },
            }
        ],
    }


def _manifest_with_gated_round() -> dict:
    value = _manifest()
    value["rounds"].append(
        {
            "roundId": "1z2-0",
            "physicalTimeline": {
                "events": [
                    {
                        "eventRef": "draw-gated",
                        "kind": "draw",
                        "drawSource": "normal",
                        "timestampSeconds": 1.0,
                        "actorCandidates": [1],
                        "evidence": [
                            {"role": role, "image": f"gated-{role}.jpg"}
                            for role in ("before", "action", "after")
                        ],
                    }
                ],
                "terminal": {"kind": "exhaustive_draw"},
            },
        }
    )
    return value


def _spec() -> dict:
    return {
        "gameId": "g",
        "date": "2025-09-25",
        "title": "Mリーグ",
        "players": [
            {"name": f"P{i}", "team": TEAMS[i], "point": 0.0, "rank": i + 1}
            for i in range(4)
        ],
        "rounds": [
            {
                "roundId": "1z1-0",
                "scoresBefore": [25000, 25000, 25000, 25000],
                "kyotaku": 0,
                "doraIndicators": [41],
                "uraIndicators": [],
            }
        ],
    }


def _participants(*, gate_passed: bool = True) -> dict:
    return {
        "schemaVersion": 1,
        "artifactType": "opening_participants",
        "manualLabelsUsed": False,
        "gatePassed": gate_passed,
        "teamAssignmentMargin": 0.3,
        "minimumTeamAssignmentMargin": 0.1,
        "teamAssignment": {"ambiguous": False},
        "players": [
            {
                "seat": seat,
                "player": f"P{seat}",
                "team": TEAMS[seat],
                "points": 25000,
                "status": "resolved" if gate_passed else "unresolved",
            }
            for seat in range(4)
        ],
    }


def test_run_pipeline_reuses_completed_stages_and_can_promote_final(tmp_path) -> None:
    video = tmp_path / "video.mp4"
    manifest = tmp_path / "manifest.json"
    spec = tmp_path / "spec.json"
    participants = tmp_path / "participants.json"
    work = tmp_path / "work"
    video.write_bytes(b"sample video identity")
    manifest.write_text(json.dumps(_manifest()), encoding="utf-8")
    spec.write_text(json.dumps(_spec()), encoding="utf-8")
    participants.write_text(json.dumps(_participants()), encoding="utf-8")

    first = run_manifest_pipeline(
        video_path=video,
        manifest_path=manifest,
        spec_path=spec,
        participants_path=participants,
        work_dir=work,
    )

    assert first.exit_code == 0, (work / "validation.json").read_text(encoding="utf-8")
    assert first.stage == "export"
    assert (work / "exports" / "candidate.json").is_file()

    second = run_manifest_pipeline(
        video_path=video,
        manifest_path=manifest,
        spec_path=spec,
        participants_path=participants,
        work_dir=work,
    )

    assert second.reused_stages == (
        "participant-gate",
        "reconstruct",
        "validate",
        "export",
    )

    reference = tmp_path / "reference.json"
    shutil.copyfile(work / "exports" / "candidate.json", reference)
    final = run_manifest_pipeline(
        video_path=video,
        manifest_path=manifest,
        spec_path=spec,
        participants_path=participants,
        work_dir=work,
        reference_path=reference,
    )

    assert final.exit_code == 0
    assert final.stage == "finalize"
    assert (work / "final" / "g.json").is_file()
    state = json.loads((work / "run_state.json").read_text(encoding="utf-8"))
    assert state["status"] == "complete"
    assert state["reconstructionReviewRoundCount"] == 0


def test_run_pipeline_finishes_with_distinct_status_when_round_is_gated(
    tmp_path,
) -> None:
    video = tmp_path / "video.mp4"
    manifest = tmp_path / "manifest.json"
    spec = tmp_path / "spec.json"
    participants = tmp_path / "participants.json"
    work = tmp_path / "work"
    video.write_bytes(b"sample video identity")
    manifest.write_text(json.dumps(_manifest_with_gated_round()), encoding="utf-8")
    spec.write_text(json.dumps(_spec()), encoding="utf-8")
    participants.write_text(json.dumps(_participants()), encoding="utf-8")

    candidate = run_manifest_pipeline(
        video_path=video,
        manifest_path=manifest,
        spec_path=spec,
        participants_path=participants,
        work_dir=work,
    )

    assert candidate.exit_code == 5
    assert candidate.stage == "export"
    assert (work / "exports" / "candidate.json").is_file()
    candidate_state = json.loads(
        (work / "run_state.json").read_text(encoding="utf-8")
    )
    assert candidate_state["status"] == (
        "candidate_ready_with_reconstruction_reviews"
    )
    assert candidate_state["reconstructionReviewRoundCount"] == 1

    reference = tmp_path / "reference.json"
    shutil.copyfile(work / "exports" / "candidate.json", reference)
    final = run_manifest_pipeline(
        video_path=video,
        manifest_path=manifest,
        spec_path=spec,
        participants_path=participants,
        work_dir=work,
        reference_path=reference,
    )

    assert final.exit_code == 5
    assert final.exit_code not in {0, 3, 4}
    assert final.stage == "finalize"
    assert (work / "final" / "g.json").is_file()
    state = json.loads((work / "run_state.json").read_text(encoding="utf-8"))
    assert state["status"] == "complete_with_reconstruction_reviews"
    assert state["reconstructionReviewRoundCount"] == 1


def test_run_pipeline_stops_before_reconstruction_when_participants_fail(
    tmp_path,
) -> None:
    video = tmp_path / "video.mp4"
    manifest = tmp_path / "manifest.json"
    spec = tmp_path / "spec.json"
    participants = tmp_path / "participants.json"
    work = tmp_path / "work"
    video.write_bytes(b"sample video identity")
    manifest.write_text(json.dumps(_manifest()), encoding="utf-8")
    spec.write_text(json.dumps(_spec()), encoding="utf-8")
    participants.write_text(
        json.dumps(_participants(gate_passed=False)), encoding="utf-8"
    )

    result = run_manifest_pipeline(
        video_path=video,
        manifest_path=manifest,
        spec_path=spec,
        participants_path=participants,
        work_dir=work,
    )

    assert result.exit_code == 3
    assert result.stage == "participant-gate"
    assert not (work / "reconstructed.json").exists()
    gate = json.loads((work / "participant_gate.json").read_text(encoding="utf-8"))
    assert gate["gatePassed"] is False
