from __future__ import annotations

import numpy as np
from PIL import Image

from mleague_haihu_creator.artifacts import read_json
from mleague_haihu_creator.nameplate_training import (
    export_nameplate_training_candidates,
)


def test_exports_spaced_anonymous_review_groups_without_touching_sources(
    tmp_path,
) -> None:
    sources = tmp_path / "sources"
    sources.mkdir()
    paths = []
    for index in range(4):
        path = sources / f"plate-{index}.png"
        Image.fromarray(
            np.full((20, 40, 3), index * 40, dtype=np.uint8)
        ).save(path)
        paths.append(path)
    events = []
    for index, (seat, timestamp) in enumerate(
        ((0, 1.0), (0, 2.0), (0, 8.0), (1, 3.0))
    ):
        events.append(
            {
                "eventRef": f"event-{index}",
                "timestampSeconds": timestamp,
                "actorIdentity": {
                    "seat": seat,
                    "player": f"player-{seat}",
                    "team": f"team-{seat}",
                },
                "actorResolution": {"status": "inferred"},
                "physicalNameplateOcr": {
                    "readings": [
                        {"evidenceImages": [str(paths[index])]}
                    ]
                },
            }
        )
    artifact = {
        "artifactType": "automatic_river_action_candidates",
        "participantIdentityMappingGate": {"gatePassed": True},
        "manualLabelsUsed": False,
        "events": events,
    }

    manifest_path = export_nameplate_training_candidates(
        artifact,
        tmp_path / "dataset",
        match_id="match-001",
        minimum_time_gap_seconds=5.0,
    )

    manifest = read_json(manifest_path)
    assert manifest["perPlateCandidateCount"] == [2, 1, 0, 0]
    assert manifest["candidateCount"] == 3
    assert all(path.exists() for path in paths)
    assert not any((manifest_path.parent / "accepted").rglob("*.png"))
    assert len(list((manifest_path.parent / "review_pending").rglob("*.png"))) == 3
