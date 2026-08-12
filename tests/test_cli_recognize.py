from __future__ import annotations

import json

from mleague_haihu_creator.cli import main


def test_recognize_cli_writes_observations_and_review_queue(monkeypatch, tmp_path) -> None:
    shots = tmp_path / "shots.json"
    output = tmp_path / "observations.json"
    reviews = tmp_path / "reviews.json"
    shots.write_text(json.dumps({"shots": []}), encoding="utf-8")
    monkeypatch.setattr(
        "mleague_haihu_creator.cli._build_tile_classifier", lambda args: object()
    )

    def fake_recognize(*args, **kwargs):
        return (
            {
                "schemaVersion": 1,
                "artifactType": "normalized_hand_observations",
                "observations": [],
                "summary": {"observationCount": 0, "reviewCount": 0, "status": "inferred"},
            },
            {"schemaVersion": 1, "artifactType": "review_queue", "items": []},
        )

    monkeypatch.setattr(
        "mleague_haihu_creator.cli.recognize_shot_index", fake_recognize
    )

    exit_code = main(
        [
            "recognize",
            "--shots",
            str(shots),
            "--round-id",
            "1z1-0",
            "--calibration-dir",
            str(tmp_path),
            "--count",
            "13",
            "--color-map",
            "blue=2",
            "--output",
            str(output),
            "--review-output",
            str(reviews),
        ]
    )

    assert exit_code == 0
    assert json.loads(output.read_text(encoding="utf-8"))["observations"] == []
    assert json.loads(reviews.read_text(encoding="utf-8"))["items"] == []


def test_invalid_color_map_is_an_input_error(monkeypatch, tmp_path) -> None:
    shots = tmp_path / "shots.json"
    shots.write_text(json.dumps({"shots": []}), encoding="utf-8")
    monkeypatch.setattr(
        "mleague_haihu_creator.cli._build_tile_classifier", lambda args: object()
    )

    assert (
        main(
            [
                "recognize",
                "--shots",
                str(shots),
                "--round-id",
                "1z1-0",
                "--calibration-dir",
                str(tmp_path),
                "--color-map",
                "blue=7",
                "--output",
                str(tmp_path / "out.json"),
            ]
        )
        == 2
    )
