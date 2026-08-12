from __future__ import annotations

import json

from mleague_haihu_creator.cli import main
from mleague_haihu_creator.validation import validate_reconstructed


HANDS = [
    [*range(11, 20), 21, 22, 23, 24],
    [*range(25, 30), *range(31, 39)],
    [39, *range(41, 48), 11, 12, 13, 14, 15],
    [*range(16, 20), *range(21, 30)],
]


def test_export_cli_writes_raw_and_evidence(tmp_path) -> None:
    reconstructed = {
        "gameId": "ML_S022_20250925_07_01",
        "rounds": [
            {
                "roundId": "1z1-0",
                "status": "inferred",
                "initialHands": HANDS,
                "events": [],
                "result": {
                    "status": "confirmed",
                    "resultType": "exhaustive_draw",
                    "scoreDelta": [0, 0, 0, 0],
                    "scoresAfter": [25000, 25000, 25000, 25000],
                    "detailText": "流局",
                    "reasons": [],
                    "evidenceRefs": ["result-frame"],
                },
            }
        ],
    }
    validation = validate_reconstructed(reconstructed)
    assert validation["rawEligible"] is True
    spec = {
        "gameId": reconstructed["gameId"],
        "date": "2025-09-25",
        "title": "Mリーグ",
        "players": [
            {"name": f"P{i}", "team": f"T{i}", "point": 0.0, "rank": i + 1}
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
    spec_path = tmp_path / "spec.json"
    reconstructed_path = tmp_path / "reconstructed.json"
    validation_path = tmp_path / "validation.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    reconstructed_path.write_text(json.dumps(reconstructed), encoding="utf-8")
    validation_path.write_text(json.dumps(validation), encoding="utf-8")

    exit_code = main(
        [
            "export",
            "--spec",
            str(spec_path),
            "--reconstructed",
            str(reconstructed_path),
            "--validation",
            str(validation_path),
            "--output-dir",
            str(tmp_path / "exports"),
        ]
    )

    assert exit_code == 0
    assert (tmp_path / "exports" / "candidate.json").exists()
    assert (tmp_path / "exports" / "candidate.evidence.json").exists()


def test_export_cli_rejects_closed_validation_gate(tmp_path) -> None:
    for name, value in {
        "spec.json": {},
        "reconstructed.json": {},
        "validation.json": {"rawEligible": False},
    }.items():
        (tmp_path / name).write_text(json.dumps(value), encoding="utf-8")

    exit_code = main(
        [
            "export",
            "--spec",
            str(tmp_path / "spec.json"),
            "--reconstructed",
            str(tmp_path / "reconstructed.json"),
            "--validation",
            str(tmp_path / "validation.json"),
            "--output-dir",
            str(tmp_path / "exports"),
        ]
    )

    assert exit_code == 2
