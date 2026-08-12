import numpy as np
import pytest

from mleague_haihu_creator.tile_faces import (
    _fractions_between_lines,
    HandRowGeometry,
    concealed_tile_count_candidates,
    detect_hand_block_spans,
    extend_row_geometry,
    rectify_hand_row,
    split_aligned_tiles,
    split_equal_tiles,
    split_hand_tiles,
    trim_rectified_row,
)


def test_rectify_hand_row_has_requested_height() -> None:
    image = np.zeros((200, 300, 3), dtype=np.uint8)
    geometry = HandRowGeometry(
        corners=((50, 50), (250, 40), (250, 140), (50, 150)),
        score=1.0,
        light_fraction=1.0,
    )

    result = rectify_hand_row(image, geometry, output_height=100)

    assert result.shape[0] == 100
    assert result.shape[1] >= 190


def test_integral_line_fractions_match_column_slice_means() -> None:
    pixels = np.asarray(
        [[(row + column) % 3 == 0 for column in range(8)] for row in range(10)],
        dtype=np.int32,
    )
    integral = np.vstack(
        (np.zeros((1, 8), dtype=np.int32), np.cumsum(pixels, axis=0))
    )
    x_values = np.arange(1, 7, dtype=np.int32)
    actual = _fractions_between_lines(
        integral,
        x_values=x_values,
        top_slope=0.11,
        top_intercept=2.2,
        bottom_slope=-0.07,
        bottom_intercept=7.3,
        center_x=4.0,
        height=10,
    )
    expected = []
    for x in x_values:
        top = max(0, min(9, round(2.2 + 0.11 * (x - 4.0))))
        bottom = max(top + 1, min(10, round(7.3 - 0.07 * (x - 4.0))))
        expected.append(float(np.mean(pixels[top:bottom, x])))
    assert np.allclose(actual, expected)


def test_extend_row_geometry_projects_fitted_edges_to_component_bounds() -> None:
    geometry = HandRowGeometry(
        corners=((100, 60), (300, 40), (300, 140), (100, 160)),
        score=1.0,
        light_fraction=1.0,
    )

    result = extend_row_geometry(geometry, horizontal_bounds=(90, 340))

    assert result.corners[0][0] == 90
    assert result.corners[1][0] == 340
    assert result.corners[1][1] == 36
    assert result.corners[2][1] == 136


@pytest.mark.parametrize("count", [1, 2, 4, 5, 7, 8, 10, 11, 13, 14])
def test_split_equal_tiles_preserves_supported_concealed_count(count: int) -> None:
    image = np.zeros((100, count * 50, 3), dtype=np.uint8)

    result = split_equal_tiles(image, count)

    assert len(result) == count
    assert sum(tile.shape[1] for tile in result) == count * 50


@pytest.mark.parametrize(
    ("meld_count", "expected"),
    [(0, (13, 14)), (1, (10, 11)), (2, (7, 8)), (3, (4, 5)), (4, (1, 2))],
)
def test_concealed_tile_count_candidates_follow_meld_count(
    meld_count: int, expected: tuple[int, ...]
) -> None:
    assert concealed_tile_count_candidates(meld_count) == expected


def test_concealed_tile_count_can_select_draw_state() -> None:
    assert concealed_tile_count_candidates(2, drawn_tile_present=False) == (7,)
    assert concealed_tile_count_candidates(2, drawn_tile_present=True) == (8,)


def test_split_aligned_tiles_trims_side_padding() -> None:
    image = np.full((100, 450, 3), 220, dtype=np.uint8)
    image[:, :25] = 40
    image[:, 425:] = 40
    for x in range(25, 426, 100):
        image[:, max(0, x - 2) : min(image.shape[1], x + 2)] = 20

    result = split_aligned_tiles(trim_rectified_row(image), 4)

    assert len(result) == 4
    assert all(95 <= tile.shape[1] <= 105 for tile in result)


def test_split_aligned_tiles_keeps_visible_left_side_as_first_tile() -> None:
    tile_width = 50
    image = np.full((100, 14 * tile_width, 3), 235, dtype=np.uint8)
    image[:, :tile_width] = 145
    image[:12, :] = (210, 170, 20)
    for x in range(tile_width, image.shape[1], tile_width):
        image[:, x : x + 2] = 35

    result = split_aligned_tiles(image, 13)

    assert len(result) == 13
    assert float(np.mean(result[0])) < 190


def test_trim_rectified_row_removes_dark_sides() -> None:
    image = np.zeros((100, 500, 3), dtype=np.uint8)
    image[:, 100:400] = 220

    result = trim_rectified_row(image)

    assert 300 <= result.shape[1] < 330


def _separated_hand_image() -> np.ndarray:
    image = np.full((120, 760, 3), (30, 105, 95), dtype=np.uint8)
    for left, tile_count in ((50, 4), (300, 9)):
        right = left + tile_count * 50
        image[:, left:right] = (238, 238, 225)
        image[:18, left:right] = (235, 190, 20)
        for boundary in range(left + 50, right, 50):
            image[18:, boundary - 1 : boundary + 1] = 45
    return image


def test_detects_two_cap_blocks_and_allocates_four_plus_nine_tiles() -> None:
    image = _separated_hand_image()

    blocks = detect_hand_block_spans(image, 13)

    assert [value[2] for value in blocks] == [4, 9]
    assert abs(blocks[0][0] - 50) <= 3
    assert abs(blocks[1][0] - 300) <= 3


def test_split_hand_tiles_splits_each_detected_block_independently() -> None:
    result = split_hand_tiles(_separated_hand_image(), 13)

    assert len(result) == 13
    assert all(45 <= tile.shape[1] <= 55 for tile in result)


def test_single_cap_run_uses_the_same_side_aware_block_splitter() -> None:
    image = np.full((120, 650, 3), (238, 238, 225), dtype=np.uint8)
    image[:18] = (235, 190, 20)

    blocks = detect_hand_block_spans(image, 13)
    assert len(blocks) == 1
    assert blocks[0][2] == 13
    assert len(split_hand_tiles(image, 13)) == 13


def test_row_without_reliable_coloured_cap_uses_legacy_fallback() -> None:
    image = np.full((120, 650, 3), (238, 238, 225), dtype=np.uint8)

    assert detect_hand_block_spans(image, 13) == ()
    assert len(split_hand_tiles(image, 13)) == 13
