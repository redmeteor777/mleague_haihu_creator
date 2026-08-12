from __future__ import annotations

import json

from mleague_haihu_creator.cli import main


def test_assemble_cli_writes_manifest_and_returns_review_code(monkeypatch, tmp_path) -> None:
    spec = tmp_path / "spec.json"
    recognition = tmp_path / "recognition.json"
    output = tmp_path / "manifest.json"
    spec.write_text(json.dumps({"gameId": "g", "rounds": []}), encoding="utf-8")
    recognition.write_text(
        json.dumps({"roundId": "unused", "observations": []}), encoding="utf-8"
    )

    def fake_assemble(spec_value, recognitions):
        return (
            {
                "schemaVersion": 1,
                "gameId": "g",
                "rounds": [],
                "pendingRounds": [{"roundId": "1z1-0"}],
                "summary": {
                    "assembledRoundCount": 0,
                    "requestedRoundCount": 1,
                },
            },
            {"schemaVersion": 1, "items": [{"reviewId": "r1"}]},
        )

    monkeypatch.setattr("mleague_haihu_creator.cli.assemble_game_manifest", fake_assemble)

    exit_code = main(
        [
            "assemble",
            "--spec",
            str(spec),
            "--recognition",
            str(recognition),
            "--output",
            str(output),
        ]
    )

    assert exit_code == 3
    assert json.loads(output.read_text(encoding="utf-8"))["pendingRounds"]
    assert (tmp_path / "assembly_review_queue.json").exists()
