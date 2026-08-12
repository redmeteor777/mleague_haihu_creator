import numpy as np

from mleague_haihu_creator.learned_tile_classifier import (
    TILE_FOLDER_CODES,
    hog_colour_feature,
)


def test_training_folder_mapping_has_all_37_tile_classes() -> None:
    assert len(TILE_FOLDER_CODES) == 37
    assert TILE_FOLDER_CODES["1m"] == 11
    assert TILE_FOLDER_CODES["9s"] == 39
    assert TILE_FOLDER_CODES["東"] == 41
    assert TILE_FOLDER_CODES["中"] == 47
    assert TILE_FOLDER_CODES["0m"] == 51
    assert TILE_FOLDER_CODES["0p"] == 52
    assert TILE_FOLDER_CODES["0s"] == 53


def test_hog_colour_feature_is_fixed_size_for_partial_crops() -> None:
    full = np.full((120, 60, 3), 220, dtype=np.uint8)
    partial = np.full((48, 19, 3), 180, dtype=np.uint8)

    full_feature = hog_colour_feature(full)
    partial_feature = hog_colour_feature(partial)

    assert full_feature.shape == partial_feature.shape
    assert full_feature.ndim == 1
    assert np.isfinite(full_feature).all()
    assert np.isfinite(partial_feature).all()
