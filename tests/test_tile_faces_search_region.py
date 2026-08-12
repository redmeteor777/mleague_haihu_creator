from __future__ import annotations

import numpy as np
import pytest

from mleague_haihu_creator.tile_faces import normalized_polygon_mask


def test_normalized_polygon_mask_limits_search_to_trapezoid() -> None:
    mask = normalized_polygon_mask(
        (100, 200),
        ((0.0, 0.6), (1.0, 0.2), (1.0, 0.4), (0.0, 0.9)),
    )
    assert mask.dtype == np.bool_
    assert mask[75, 10]
    assert mask[30, 190]
    assert not mask[10, 10]
    assert not mask[90, 190]


def test_normalized_polygon_mask_rejects_invalid_coordinates() -> None:
    with pytest.raises(ValueError, match="normalized"):
        normalized_polygon_mask(
            (100, 200), ((0.0, 0.6), (1.1, 0.2), (1.0, 0.4))
        )
