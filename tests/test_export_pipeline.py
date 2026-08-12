from __future__ import annotations

import json
from urllib.parse import unquote

import pytest

from mleague_haihu_creator.export_pipeline import export_reconstructed_game
from mleague_haihu_creator.validation import validate_reconstructed


HANDS = [
    [*range(11, 20), 21, 22, 23, 24],
    [*range(25, 30), *range(31, 39)],
    [39, *range(41, 48), 11, 12, 13, 14, 15],
    [*range(16, 20), *range(21, 30)],
]


def _reconstructed() -> dict:
    return {
        "gameId": "ML_S022_20250925_07_01",
        "rounds": [
            {
                "roundId": "1z1-0",
                "status": "inferred",
                "initialHands": HANDS,
                "events": [
                    {"sequence": 0, "type": "draw", "actor": 0, "tile": 31, "status": "inferred"},
                    {"sequence": 1, "type": "discard", "actor": 0, "tile": 31, "status": "inferred"},
                ],
                "result": {
                    "status": "confirmed",
                    "resultType": "agari",
                    "winner": 1,
                    "target": 0,
                    "scoreDelta": [-8000, 8000, 0, 0],
                    "scoresAfter": [17000, 33000, 25000, 25000],
                    "detailText": "ロン",
                    "reasons": [],
                    "evidenceRefs": ["result-frame"],
                },
            }
        ],
    }


def _spec() -> dict:
    return {
        "gameId": "ML_S022_20250925_07_01",
        "date": "2025-09-25",
        "title": "Mリーグ",
        "players": [
            {"name": "P0", "team": "T0", "point": 10.0, "rank": 1},
            {"name": "P1", "team": "T1", "point": 5.0, "rank": 2},
            {"name": "P2", "team": "T2", "point": -5.0, "rank": 3},
            {"name": "P3", "team": "T3", "point": -10.0, "rank": 4},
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


def test_export_pipeline_writes_compatible_raw_and_marks_tsumogiri(tmp_path) -> None:
    reconstructed = _reconstructed()
    validation = validate_reconstructed(reconstructed)
    assert validation["rawEligible"] is True

    raw_path, evidence_path = export_reconstructed_game(
        spec=_spec(),
        reconstructed=reconstructed,
        validation=validation,
        output_dir=tmp_path,
    )

    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    log = json.loads(unquote(raw["rounds"][0]["payload"]))["log"][0]
    assert log[5] == [31]
    assert log[6] == [60]
    assert log[16] == ["和了", [-8000, 8000, 0, 0], [1, 0, 1, "ロン"]]
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    assert evidence["roundAttempts"][0]["statisticsEligible"] is True


def test_export_refuses_closed_validation_gate(tmp_path) -> None:
    with pytest.raises(ValueError, match="has not opened"):
        export_reconstructed_game(
            spec=_spec(),
            reconstructed=_reconstructed(),
            validation={"rawEligible": False},
            output_dir=tmp_path,
        )


def test_export_requires_observed_dora_indicator(tmp_path) -> None:
    spec = _spec()
    spec["rounds"][0]["doraIndicators"] = []
    with pytest.raises(ValueError, match="requires doraIndicators"):
        export_reconstructed_game(
            spec=spec,
            reconstructed=_reconstructed(),
            validation={"rawEligible": True},
            output_dir=tmp_path,
        )


def test_export_keeps_chombo_attempt_only_in_evidence(tmp_path) -> None:
    spec = _spec()
    spec["rounds"][0]["roundAttemptId"] = "1z1-0@1"
    spec["rounds"][0]["priorAttempts"] = [
        {
            "resultType": "chombo",
            "scoresAtStart": [25000, 25000, 25000, 25000],
            "kyotakuAtStart": 0,
            "events": [{"sequence": 0, "type": "draw", "actor": 0, "tile": 11}],
            "evidenceRefs": ["chombo-caption"],
            "penalties": [
                {
                    "player": 0,
                    "basePoints": -20.0,
                    "reason": "invalid_agari",
                }
            ],
        }
    ]

    raw_path, evidence_path = export_reconstructed_game(
        spec=spec,
        reconstructed=_reconstructed(),
        validation={"rawEligible": True},
        output_dir=tmp_path,
    )

    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    assert len(raw["rounds"]) == 1
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    assert [value["statisticsEligible"] for value in evidence["roundAttempts"]] == [False, True]
    assert evidence["penalties"][0]["totalPoints"] == -20.0
