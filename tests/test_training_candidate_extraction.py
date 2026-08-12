import pytest
import inspect

from mleague_haihu_creator.training_candidate_extraction import (
    TILE_CLASS_FOLDERS,
    _create_curation_folders,
    assess_physical_single_tile_patch,
    assess_single_tile_patch,
    extract_diverse_tile_training_candidates,
    hash_distance,
    infer_visible_tile_count,
    perceptual_hash,
)
import numpy as np


def test_class_folder_set_contains_37_physical_tile_classes() -> None:
    assert len(TILE_CLASS_FOLDERS) == 37
    assert {"1m", "9p", "0s", "東", "白", "中"} <= set(TILE_CLASS_FOLDERS)


def test_broad_candidate_selection_is_the_default() -> None:
    parameter = inspect.signature(
        extract_diverse_tile_training_candidates
    ).parameters["candidate_selection_mode"]
    assert parameter.default == "broad"


def test_curation_folders_are_scoped_to_hand_tile_classification(
    tmp_path,
) -> None:
    _create_curation_folders(tmp_path)

    assert (tmp_path / "classified" / "full" / "1m").is_dir()
    assert (tmp_path / "classified" / "partial" / "中").is_dir()
    assert (tmp_path / "non_hand").is_dir()
    assert (tmp_path / "ambiguous").is_dir()
    assert (tmp_path / "reject").is_dir()
    assert not (tmp_path / "classified" / "river").exists()
    assert not (tmp_path / "classified" / "meld").exists()


@pytest.mark.parametrize(
    ("shape", "expected"),
    [
        ((120, 1000, 3), 13),
        ((120, 770, 3), 10),
        ((120, 615, 3), 8),
        ((120, 310, 3), 4),
    ],
)
def test_infer_visible_tile_count(shape: tuple[int, ...], expected: int) -> None:
    count, residual = infer_visible_tile_count(shape)
    assert count == expected
    assert residual < 0.6


def test_single_tile_assessment_rejects_a_wide_row_fragment() -> None:
    rgb = np.full((120, 180, 3), 240, dtype=np.uint8)
    result = assess_single_tile_patch(rgb)
    assert result["accepted"] is False
    assert result["reason"] == "implausible_tile_aspect"


def test_physical_assessment_accepts_dense_face_rejected_by_glyph_filter() -> None:
    rgb = np.full((120, 60, 3), 240, dtype=np.uint8)
    rgb[:28] = (50, 120, 220)
    for row in (42, 66, 90):
        for column in (6, 30, 54):
            yy, xx = np.ogrid[:120, :60]
            mask = (yy - row) ** 2 + (xx - column) ** 2 <= 7**2
            rgb[mask] = (20, 20, 20)

    legacy = assess_single_tile_patch(rgb)
    physical = assess_physical_single_tile_patch(rgb)

    assert legacy["accepted"] is False
    assert legacy["reason"] in {
        "no_dominant_white_face",
        "glyph_or_neighbour_at_crop_edge",
        "off_center_glyph",
    }
    assert physical["accepted"] is True


def test_physical_assessment_still_rejects_a_wide_fragment() -> None:
    rgb = np.full((120, 180, 3), 240, dtype=np.uint8)
    rgb[:28] = (50, 120, 220)

    result = assess_physical_single_tile_patch(rgb)

    assert result["accepted"] is False
    assert result["reason"] == "implausible_tile_aspect"


def test_perceptual_hash_is_stable_for_an_identical_image() -> None:
    rgb = np.full((120, 50, 3), 240, dtype=np.uint8)
    rgb[40:80, 15:35] = 20
    value = perceptual_hash(rgb)
    assert value == perceptual_hash(rgb.copy())
    assert hash_distance(value, value) == 0
