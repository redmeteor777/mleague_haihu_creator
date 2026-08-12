from __future__ import annotations

import json
from pathlib import Path

from mleague_haihu_creator.cli import main


def test_build_meld_inventory_cli_writes_events(tmp_path: Path) -> None:
    source = tmp_path / "meld_observations.json"
    output = tmp_path / "meld_inventory.json"
    meld = {
        "actorCandidates": [0, 1, 2, 3],
        "kindCandidates": ["pon"],
        "tileCandidates": [[47, 47, 47]],
    }
    source.write_text(
        json.dumps(
            {
                "roundId": "1z1-0",
                "observations": [
                    {
                        "observationRef": "m1",
                        "timestampSeconds": 10.0,
                        "melds": [meld],
                    },
                    {
                        "observationRef": "m2",
                        "timestampSeconds": 11.0,
                        "melds": [meld],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    code = main(
        [
            "build-meld-inventory",
            "--observations",
            str(source),
            "--output",
            str(output),
        ]
    )

    assert code == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["summary"]["eventCount"] == 1
    assert payload["events"][0]["actorCandidates"] == [0, 1, 2, 3]
