from __future__ import annotations

import json

from mleague_haihu_creator.cli import main


def test_validate_cli_returns_three_for_invalid_reconstruction(tmp_path) -> None:
    source = tmp_path / "reconstructed.json"
    output = tmp_path / "validation.json"
    source.write_text(
        json.dumps(
            {
                "gameId": "g",
                "rounds": [
                    {
                        "roundId": "1z1-0",
                        "status": "needs_review",
                        "initialHands": None,
                        "events": [],
                        "result": None,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    exit_code = main(
        ["validate", "--input", str(source), "--output", str(output)]
    )

    assert exit_code == 3
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["valid"] is False
    assert result["summary"]["errorCount"] >= 1
