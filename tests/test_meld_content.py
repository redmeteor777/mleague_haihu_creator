from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from mleague_haihu_creator.meld_content import (
    extract_rectified_meld_contents,
    rectify_meld_inset_content,
)


def test_rectification_crops_and_expands_diagonal_content() -> None:
    rgb = np.zeros((100, 120, 3), dtype=np.uint8)
    rgb[20:80, 30:90] = 220

    rectified = rectify_meld_inset_content(rgb, (30, 20, 90, 80))

    assert rectified.shape[0] > 60
    assert rectified.shape[1] > 60
    assert int(rectified.max()) == 220


def test_extracts_one_rectified_image_per_content_state(tmp_path: Path) -> None:
    source = tmp_path / "frame.jpg"
    Image.fromarray(np.full((80, 100, 3), 180, dtype=np.uint8)).save(source)
    result = extract_rectified_meld_contents(
        {
            "roundId": "1z1-0",
            "profileId": "m_league_2025_26",
            "contentStates": [
                {
                    "contentStateRef": "state-1",
                    "representativeImage": source.as_posix(),
                    "representativeContentBox": [20, 10, 80, 70],
                    "contentWhiteFractionMedian": 0.5,
                    "candidateFineScanWindow": {
                        "startSeconds": 1.0,
                        "endSeconds": 4.0,
                    },
                }
            ],
        },
        output_dir=tmp_path / "rectified",
    )

    assert result["summary"]["contentStateCount"] == 1
    assert Path(result["observations"][0]["rectifiedImage"]).exists()
