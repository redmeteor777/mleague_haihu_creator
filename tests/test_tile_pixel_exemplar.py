from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from mleague_haihu_creator.tile_classifier import TilePixelExemplarClassifier


def test_pixel_exemplar_prefers_matching_broadcast_glyph(tmp_path) -> None:
    vertical = np.full((90, 60, 3), 245, dtype=np.uint8)
    vertical[20:72, 26:32] = 10
    horizontal = np.full((90, 60, 3), 245, dtype=np.uint8)
    horizontal[43:49, 8:52] = (210, 20, 20)
    Image.fromarray(vertical).save(tmp_path / "vertical.png")
    Image.fromarray(horizontal).save(tmp_path / "horizontal.png")
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "artifactType": "reference_assisted_tile_calibration",
                "productionInputEligible": False,
                "positionLabelsVerified": True,
                "tiles": [
                    {"tileCode": 11, "image": "vertical.png"},
                    {"tileCode": 12, "image": "horizontal.png"},
                ],
            }
        ),
        encoding="utf-8",
    )
    query = np.full((96, 64, 3), 245, dtype=np.uint8)
    query[23:78, 29:35] = 10

    predictions = TilePixelExemplarClassifier(tmp_path).predict(query, limit=2)

    assert [value.code for value in predictions] == [11, 12]


def test_reference_assisted_manifest_must_be_marked_non_production(tmp_path) -> None:
    image = np.full((90, 60, 3), 245, dtype=np.uint8)
    Image.fromarray(image).save(tmp_path / "tile.png")
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "artifactType": "reference_assisted_tile_calibration",
                "productionInputEligible": True,
                "tiles": [{"tileCode": 45, "image": "tile.png"}],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="must not be production input"):
        TilePixelExemplarClassifier(tmp_path)


def test_raw_multiset_cannot_be_used_as_unverified_position_labels(tmp_path) -> None:
    image = np.full((90, 60, 3), 245, dtype=np.uint8)
    Image.fromarray(image).save(tmp_path / "tile.png")
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "artifactType": "reference_assisted_tile_calibration",
                "productionInputEligible": False,
                "positionLabelsVerified": False,
                "tiles": [{"tileCode": 45, "image": "tile.png"}],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="verified positional labels"):
        TilePixelExemplarClassifier(tmp_path)

