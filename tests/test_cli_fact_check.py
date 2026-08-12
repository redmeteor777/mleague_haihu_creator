from __future__ import annotations

import json

from mleague_haihu_creator.cli import main


def test_fact_check_cli_writes_report_and_review_queue(tmp_path) -> None:
    reconstructed = tmp_path / "reconstructed.json"
    candidate = tmp_path / "candidate.json"
    reference = tmp_path / "reference.json"
    output = tmp_path / "fact_check.json"
    review_output = tmp_path / "fact_check_reviews.json"
    reconstructed.write_text(json.dumps({"gameId": "g", "rounds": []}), encoding="utf-8")
    raw = {"gameId": "g", "date": "2025-09-25", "players": [], "rounds": []}
    candidate.write_text(json.dumps(raw), encoding="utf-8")
    reference.write_text(json.dumps(raw), encoding="utf-8")

    exit_code = main(
        [
            "fact-check",
            "--reconstructed",
            str(reconstructed),
            "--candidate",
            str(candidate),
            "--reference",
            str(reference),
            "--output",
            str(output),
            "--review-output",
            str(review_output),
        ]
    )

    assert exit_code == 0
    assert json.loads(output.read_text(encoding="utf-8"))["summary"]["outputGateOpen"] is True
    assert json.loads(review_output.read_text(encoding="utf-8"))["items"] == []
