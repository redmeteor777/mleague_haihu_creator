from __future__ import annotations

import json

from mleague_haihu_creator.cli import main


HANDS = (
    (11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 24),
    (21, 22, 23, 24, 25, 26, 27, 28, 29, 31, 32, 33, 34),
    (31, 32, 33, 34, 35, 36, 37, 38, 39, 41, 42, 43, 44),
    (11, 12, 13, 21, 22, 23, 31, 32, 33, 45, 46, 47, 19),
)


def _manifest(*, with_result: bool) -> dict:
    round_value = {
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
        "observations": [],
    }
    if with_result:
        round_value["resultObservation"] = {
            "observationRef": "result-1",
            "resultTypes": [{"value": "exhaustive_draw", "score": 0.95}],
            "scoreDeltas": [{"value": [0, 0, 0, 0], "score": 0.95}],
        }
    return {
        "schemaVersion": 1,
        "gameId": "ML_S022_20250925_07_01",
        "rounds": [round_value],
    }


def test_reconstruct_cli_writes_both_artifacts(tmp_path) -> None:
    source = tmp_path / "manifest.json"
    output = tmp_path / "reconstructed.json"
    reviews = tmp_path / "reviews.json"
    source.write_text(json.dumps(_manifest(with_result=True)), encoding="utf-8")

    exit_code = main(
        [
            "reconstruct",
            "--input",
            str(source),
            "--output",
            str(output),
            "--review-output",
            str(reviews),
        ]
    )

    assert exit_code == 0
    assert json.loads(output.read_text(encoding="utf-8"))["summary"]["status"] == "inferred"
    assert json.loads(reviews.read_text(encoding="utf-8"))["items"] == []


def test_reconstruct_cli_returns_three_when_review_is_needed(tmp_path) -> None:
    source = tmp_path / "manifest.json"
    output = tmp_path / "reconstructed.json"
    source.write_text(json.dumps(_manifest(with_result=False)), encoding="utf-8")

    exit_code = main(
        ["reconstruct", "--input", str(source), "--output", str(output)]
    )

    assert exit_code == 3
    assert (tmp_path / "review_queue.json").exists()
    assert json.loads(output.read_text(encoding="utf-8"))["summary"]["status"] == "needs_review"
