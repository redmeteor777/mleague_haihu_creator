from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from mleague_haihu_creator.draw_pickup_evidence import measure_pickup_evidence


def test_incomplete_evidence_is_never_promoted(tmp_path: Path) -> None:
    result = measure_pickup_evidence(
        {"evidence": [{"role": "before", "image": "before.png"}]},
        image_root=tmp_path,
    )

    assert result["featureStatus"] == "incomplete_evidence"
    assert result["strongPickupCandidate"] is False


def test_stationary_yellow_wall_is_not_a_strong_pickup(tmp_path: Path) -> None:
    rgb = np.zeros((200, 320, 3), dtype=np.uint8)
    rgb[:, :] = (35, 100, 80)
    rgb[30:80, 60:250] = (220, 170, 20)
    for role in ("before", "action", "after"):
        Image.fromarray(rgb).save(tmp_path / f"{role}.png")
    event = {
        "evidence": [
            {"role": role, "image": f"{role}.png"}
            for role in ("before", "action", "after")
        ]
    }

    result = measure_pickup_evidence(event, image_root=tmp_path)

    assert result["featureStatus"] == "measured"
    assert result["yellowWallContactPixels"] == 0
    assert result["strongPickupCandidate"] is False
