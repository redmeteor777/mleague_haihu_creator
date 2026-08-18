import cv2
import numpy as np
import pytest
from PIL import Image

import mleague_haihu_creator.tile_faces as tile_faces
from mleague_haihu_creator.tile_faces import (
    _block_ink_fraction,
    _fractions_between_lines,
    _interval_overlap_fraction,
    _template_curve_peaks,
    ANGLE_A_LINE_SLOPE_RANGE,
    ANGLE_B_LINE_SLOPE_RANGE,
    HandRowGeometry,
    MAXIMUM_BLOCK_INK_FRACTION,
    concealed_tile_count_candidates,
    detect_hand_block_spans,
    detect_row_geometry_multi_angle,
    detect_tile_positions_via_template_matching,
    extend_row_geometry,
    load_tile_face_templates,
    rectify_hand_row,
    select_tile_face_template_paths,
    split_aligned_tiles,
    split_equal_tiles,
    split_hand_tiles,
    split_tile_canvas_via_template_matching,
    trim_rectified_row,
    trim_table_green_padding,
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


def test_detect_row_geometry_multi_angle_keeps_the_higher_scoring_range(monkeypatch) -> None:
    calls = []

    def fake_detect_row_geometry(rgb, *, expected_tile_counts=None, line_slope_range, **kwargs):
        calls.append(line_slope_range)
        score = 5.0 if line_slope_range == ANGLE_B_LINE_SLOPE_RANGE else 1.0
        return HandRowGeometry(
            corners=((0, 0), (1, 0), (1, 1), (0, 1)), score=score, light_fraction=1.0
        )

    monkeypatch.setattr(tile_faces, "detect_row_geometry", fake_detect_row_geometry)

    result = detect_row_geometry_multi_angle(
        np.zeros((10, 10, 3), dtype=np.uint8), expected_tile_counts=(13,)
    )

    assert calls == [ANGLE_A_LINE_SLOPE_RANGE, ANGLE_B_LINE_SLOPE_RANGE]
    assert result.score == 5.0


def test_detect_row_geometry_multi_angle_falls_back_when_first_range_fails(monkeypatch) -> None:
    def fake_detect_row_geometry(rgb, *, expected_tile_counts=None, line_slope_range, **kwargs):
        if line_slope_range == ANGLE_A_LINE_SLOPE_RANGE:
            return None
        return HandRowGeometry(
            corners=((0, 0), (1, 0), (1, 1), (0, 1)), score=2.0, light_fraction=1.0
        )

    monkeypatch.setattr(tile_faces, "detect_row_geometry", fake_detect_row_geometry)

    result = detect_row_geometry_multi_angle(
        np.zeros((10, 10, 3), dtype=np.uint8), expected_tile_counts=(13,)
    )

    assert result is not None
    assert result.score == 2.0


def test_split_aligned_tiles_trims_side_padding() -> None:
    # Tile proportions matched to the production rectify_hand_row output
    # height (120) and the measured plausible single-tile width range
    # (28-60px, mean ~41px) rather than an arbitrary square aspect ratio, so
    # this stays inside TILE-006/BUG-061's plausibility-based trim search.
    image = np.full((120, 226, 3), 220, dtype=np.uint8)
    image[:, :25] = 40
    image[:, 201:] = 40
    for x in range(25, 202, 44):
        image[:, max(0, x - 2) : min(image.shape[1], x + 2)] = 20

    result = split_aligned_tiles(trim_rectified_row(image), 4)

    assert len(result) == 4
    assert all(40 <= tile.shape[1] <= 48 for tile in result)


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


def test_trim_rectified_row_bridges_dark_gaps_between_tiles() -> None:
    # BUG-060 follow-up: trim_rectified_row shares trim_table_green_padding's
    # "longest single run" fragility. Dark inter-tile boundaries intermittently
    # fail the "light" test, chopping a genuine tile row into fragments.
    width, height = 700, 100
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, 40 : width - 40] = 220
    for boundary in range(40 + 50, width - 40, 50):
        image[:, boundary - 3 : boundary + 3] = 20

    result = trim_rectified_row(image)

    assert result.shape[1] > width * 0.7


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


def test_split_hand_tiles_ignores_saturated_felt_mistaken_for_a_block() -> None:
    # BUG-059 reproduction: a genuine single tile block plus an unrelated
    # saturated "felt" region that happens to carry a matching coloured cap
    # strip. detect_hand_block_spans finds two candidate blocks here, but
    # the felt region is not a tile face: its ink_pixels fraction stays high
    # across its full height instead of being confined to a thin cap over an
    # otherwise light face. split_hand_tiles must not allocate any of the 7
    # tiles to that felt region.
    image = np.full((120, 760, 3), (30, 150, 95), dtype=np.uint8)
    tile_left, tile_right = 50, 50 + 7 * 50
    image[:, tile_left:tile_right] = (238, 238, 225)
    image[:18, tile_left:tile_right] = (235, 190, 20)
    for boundary in range(tile_left + 50, tile_right, 50):
        image[18:, boundary - 1 : boundary + 1] = 45
    felt_left, felt_right = 500, 700
    image[:18, felt_left:felt_right] = (235, 190, 20)

    blocks = detect_hand_block_spans(image, 7)
    assert blocks, "test setup must actually bait detect_hand_block_spans"
    assert any(
        _block_ink_fraction(image, left, right) > MAXIMUM_BLOCK_INK_FRACTION
        for left, right, _ in blocks
    ), "test setup must include an implausibly ink-heavy candidate block"

    tiles = split_hand_tiles(image, 7)

    assert len(tiles) == 7
    # None of the returned tiles should be sampled from inside the felt-only
    # region; every tile's mean colour should stay close to the light face.
    for tile in tiles:
        assert float(np.mean(tile)) > 180


def test_trim_table_green_padding_bridges_shadow_gaps_between_tiles() -> None:
    # BUG-060 pattern 3 reproduction: a genuine, unbroken tile row where thin
    # felt-coloured shadow strips between tiles intermittently pass the felt
    # test. Without bridging, the row shatters into several not-felt
    # fragments and only the single longest one survives, discarding most of
    # the real tiles.
    width, height = 700, 120
    image = np.full((height, width, 3), (238, 238, 225), dtype=np.uint8)
    felt = (30, 150, 95)
    image[:, :40] = felt
    image[:, width - 40 :] = felt
    for boundary in range(40 + 50, width - 40, 50):
        image[:, boundary - 3 : boundary + 3] = felt

    trimmed = trim_table_green_padding(image)

    assert trimmed.shape[1] > width * 0.7


def _write_png(path, array: np.ndarray) -> None:
    Image.fromarray(array, mode="RGB").save(path)


def test_select_tile_face_template_paths_is_deterministic_and_skips_next(tmp_path) -> None:
    for label, names in (
        ("0m", ["b.png", "a.png"]),
        ("1p", ["z.png"]),
        ("next", ["should_be_skipped.png"]),
    ):
        folder = tmp_path / label
        folder.mkdir()
        for name in names:
            _write_png(folder / name, np.zeros((120, 40, 3), dtype=np.uint8))

    selected = select_tile_face_template_paths(tmp_path, per_label=1)

    assert [p.name for p in selected] == ["a.png", "z.png"]
    assert all(p.parent.name != "next" for p in selected)


def test_load_tile_face_templates_skips_height_mismatched_crops(tmp_path) -> None:
    folder = tmp_path / "0m"
    folder.mkdir()
    _write_png(folder / "right_height.png", np.full((120, 40, 3), 200, dtype=np.uint8))
    _write_png(folder / "wrong_height.png", np.full((100, 40, 3), 200, dtype=np.uint8))

    templates = load_tile_face_templates(tmp_path, per_label=2, output_height=120)

    assert len(templates) == 1
    label, template = templates[0]
    assert label == "0m"
    assert template.shape == (120, 40)


def test_template_curve_peaks_suppresses_nearby_weaker_peak() -> None:
    curve = np.zeros(100, dtype=np.float32)
    curve[20] = 0.9
    curve[25] = 0.6  # within the suppression window of the stronger peak at 20
    curve[70] = 0.8  # far enough away to survive independently

    peaks = _template_curve_peaks(curve, template_width=20, score_threshold=0.35, max_peaks=5)

    assert peaks[0] == (20, pytest.approx(0.9))
    assert any(idx == 70 for idx, _ in peaks)
    assert all(idx != 25 for idx, _ in peaks)


def test_template_curve_peaks_respects_score_threshold() -> None:
    curve = np.full(50, 0.1, dtype=np.float32)

    assert _template_curve_peaks(curve, template_width=10, score_threshold=0.35, max_peaks=5) == []


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ((0, 10), (0, 10), 1.0),
        ((0, 10), (20, 30), 0.0),
        ((0, 10), (5, 15), pytest.approx(5 / 15)),
    ],
)
def test_interval_overlap_fraction(a, b, expected) -> None:
    assert _interval_overlap_fraction(*a, *b) == expected


def test_detect_tile_positions_via_template_matching_locates_pasted_templates() -> None:
    # A synthetic row where three known template patches are pasted at known
    # offsets, separated by felt-coloured gaps. Since the templates are
    # exact copies of the pasted content, normalized cross-correlation
    # should peak essentially at 1.0 at the true paste offsets.
    height = 120
    rng = np.random.default_rng(0)
    patches = [rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8) for width in (40, 50, 45)]
    gap = 15
    offsets = []
    x = gap
    canvas = np.full((height, gap, 3), (30, 150, 95), dtype=np.uint8)
    for patch in patches:
        offsets.append(x)
        canvas = np.concatenate(
            [canvas, patch, np.full((height, gap, 3), (30, 150, 95), dtype=np.uint8)], axis=1
        )
        x += patch.shape[1] + gap

    templates = [
        (f"label{i}", cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)) for i, patch in enumerate(patches)
    ]

    result = detect_tile_positions_via_template_matching(canvas, 3, templates, score_threshold=0.5)

    assert result.reached_target_count
    assert len(result.positions) == 3
    found_lefts = sorted(left for left, _ in result.positions)
    assert found_lefts == sorted(offsets)
    assert all(score > 0.9 for score in result.scores)


def test_split_tile_canvas_via_template_matching_splits_blocks_independently() -> None:
    # Mirrors split_hand_tiles' own block-vs-whole-row branch (BUG-059):
    # a called-tile block visually separated from the concealed tiles by a
    # gap must not be scanned as one contiguous sequence, or a block's own
    # tile count gets misallocated across the wrong span.
    # detect_tile_positions_via_template_matching caps each template at
    # max_peaks_per_template=3 accepted peaks (a real hand rarely repeats
    # one exact tile crop many times), so each of the 13 tiles here needs
    # its own distinct pattern rather than reusing one repeated fill.
    height = 120
    tile_w = 50
    cap = np.full((18, tile_w, 3), (235, 190, 20), dtype=np.uint8)
    rng = np.random.default_rng(11)

    def make_pattern(seed_extra: int) -> np.ndarray:
        body = np.full((height - 18, tile_w, 3), (238, 238, 225), dtype=np.uint8)
        top = 8 + (seed_extra * 7) % 60
        left = 6 + (seed_extra * 5) % 30
        colour = (60 + seed_extra * 11 % 150, 70 + seed_extra * 17 % 140, 150 - seed_extra * 13 % 120)
        body[top : top + 14, left : left + 12] = colour
        return np.concatenate([cap, body], axis=0)

    patterns_a = [make_pattern(i) for i in range(4)]
    patterns_b = [make_pattern(i + 10) for i in range(9)]

    image = np.full((height, 760, 3), (30, 105, 95), dtype=np.uint8)
    for left, patterns in ((50, patterns_a), (300, patterns_b)):
        for i, pattern in enumerate(patterns):
            tile_left = left + i * tile_w
            image[:, tile_left : tile_left + tile_w] = pattern

    templates = [
        (f"a{i}", cv2.cvtColor(pattern, cv2.COLOR_RGB2GRAY)) for i, pattern in enumerate(patterns_a)
    ] + [
        (f"b{i}", cv2.cvtColor(pattern, cv2.COLOR_RGB2GRAY)) for i, pattern in enumerate(patterns_b)
    ]

    blocks = detect_hand_block_spans(image, 13)
    assert [value[2] for value in blocks] == [4, 9], "fixture must actually trigger block detection"

    result = split_tile_canvas_via_template_matching(image, 13, templates, score_threshold=0.5)

    assert result is not None
    assert len(result) == 13
    for tile, pattern in zip(result[:4], patterns_a, strict=True):
        assert np.array_equal(tile, pattern)
    for tile, pattern in zip(result[4:], patterns_b, strict=True):
        assert np.array_equal(tile, pattern)


def test_split_tile_canvas_via_template_matching_falls_back_to_whole_row_without_blocks() -> None:
    # No coloured cap strip anywhere in this fixture, so detect_hand_block_spans
    # must find nothing and the whole-row scan path is exercised instead.
    height = 120
    rng = np.random.default_rng(12)
    patches = [rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8) for width in (40, 50, 45, 42)]
    for patch in patches:
        # detect_hand_block_spans only looks for a coloured cap within the
        # top 35% of height; keep that band fixed and low-saturation so no
        # random patch spuriously clusters into a fake cap hue there.
        patch[: round(height * 0.35) + 2] = (238, 238, 225)
    gap = 15
    canvas = np.full((height, gap, 3), (30, 150, 95), dtype=np.uint8)
    for patch in patches:
        canvas = np.concatenate(
            [canvas, patch, np.full((height, gap, 3), (30, 150, 95), dtype=np.uint8)], axis=1
        )
    templates = [
        (f"label{i}", cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)) for i, patch in enumerate(patches)
    ]

    assert detect_hand_block_spans(canvas, 4) == ()

    result = split_tile_canvas_via_template_matching(canvas, 4, templates, score_threshold=0.5)

    assert result is not None
    assert len(result) == 4


def test_detect_tile_positions_via_template_matching_reports_not_reached_when_short() -> None:
    height = 120
    rng = np.random.default_rng(1)
    canvas = np.full((height, 200, 3), (30, 150, 95), dtype=np.uint8)
    template = rng.integers(0, 255, size=(height, 30, 3), dtype=np.uint8)
    unrelated_template = rng.integers(0, 255, size=(height, 25, 3), dtype=np.uint8)

    templates = [("only_match", cv2.cvtColor(template, cv2.COLOR_RGB2GRAY))]
    canvas[:, 10:40] = template

    result = detect_tile_positions_via_template_matching(canvas, 3, templates, score_threshold=0.5)

    assert not result.reached_target_count
    assert len(result.positions) < 3
