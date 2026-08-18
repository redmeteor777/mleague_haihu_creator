from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mleague_haihu_creator import hand_band
from mleague_haihu_creator.hand_vision import HandRowCandidate
from mleague_haihu_creator.tile_faces import HandRowGeometry


def _frame() -> np.ndarray:
    values = np.arange(120 * 240 * 3, dtype=np.uint32) % 256
    return values.astype(np.uint8).reshape(120, 240, 3)


def _patch_detectors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        hand_band,
        "detect_hand_row",
        lambda _: HandRowCandidate((10, 20, 220, 110), 1000, 0.5, 100.0),
    )
    monkeypatch.setattr(
        hand_band,
        "_length_row_from_rectified_search_band",
        lambda *_args, **_kwargs: (
            np.zeros((120, 360, 3), dtype=np.uint8),
            80.0,
        ),
    )


def test_path_and_rgb_entry_points_build_identical_model_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_detectors(monkeypatch)
    rgb = _frame()
    path = tmp_path / "frame.png"
    Image.fromarray(rgb).save(path)

    direct = hand_band.build_hand_band_model_input(rgb)
    from_path = hand_band.build_hand_band_model_input_from_path(path)

    assert np.array_equal(direct.quality_row_rgb, from_path.quality_row_rgb)
    assert np.array_equal(direct.length_row_rgb, from_path.length_row_rgb)
    assert np.array_equal(direct.quality_feature, from_path.quality_feature)
    assert np.array_equal(direct.length_feature, from_path.length_feature)


@pytest.mark.parametrize(
    ("angle_class", "expected_polygon"),
    (
        ("angle_a", hand_band.ANGLE_A_HAND_SEARCH_POLYGON),
        ("angle_b", hand_band.ANGLE_B_HAND_SEARCH_POLYGON),
    ),
)
def test_angle_entry_point_selects_the_matching_search_polygon(
    angle_class: str,
    expected_polygon: tuple[tuple[float, float], ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = {}
    monkeypatch.setattr(
        hand_band,
        "detect_hand_row",
        lambda _: HandRowCandidate((10, 20, 220, 110), 1000, 0.5, 100.0),
    )

    def fake_length(rgb, search_polygon):
        captured["polygon"] = search_polygon
        return np.zeros((120, 360, 3), dtype=np.uint8), 80.0

    monkeypatch.setattr(
        hand_band, "_length_row_from_rectified_search_band", fake_length
    )
    result = hand_band.build_hand_band_model_input_for_angle(
        _frame(), angle_class=angle_class
    )
    assert result.length_feature is not None
    assert captured["polygon"] == expected_polygon


def test_angle_entry_point_rejects_unresolved_angle() -> None:
    with pytest.raises(ValueError, match="unsupported hand camera angle"):
        hand_band.hand_search_polygon_for_angle("not_a_hand")


def test_length_feature_preserves_physical_aspect() -> None:
    narrow = np.full((80, 80, 3), 200, dtype=np.uint8)
    wide = np.full((80, 240, 3), 200, dtype=np.uint8)
    narrow_feature = hand_band.length_row_feature(narrow)
    wide_feature = hand_band.length_row_feature(wide)
    assert narrow_feature.shape == wide_feature.shape
    assert narrow_feature[-1] < wide_feature[-1]


def test_old_hierarchical_artifact_is_rejected() -> None:
    with pytest.raises(ValueError, match="artifact type"):
        hand_band.validate_hierarchical_artifact(
            {
                "schemaVersion": 1,
                "artifactType": "hierarchical_hand_band_classifier_prototype",
            }
        )


def test_length_row_passes_angle_a_search_polygon(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = {}

    def fake_geometry(rgb, **kwargs):
        captured.update(kwargs)
        return None

    monkeypatch.setattr(hand_band, "detect_row_geometry", fake_geometry)
    row, score = hand_band.length_row_rgb(
        _frame(), search_polygon=hand_band.ANGLE_A_HAND_SEARCH_POLYGON
    )
    assert row is None
    assert score is None
    assert captured["search_polygon"] == hand_band.ANGLE_A_HAND_SEARCH_POLYGON


def test_face_component_in_rectified_band_excludes_saturated_table() -> None:
    band = np.full((180, 1000, 3), (100, 166, 162), dtype=np.uint8)
    band[45:145, 620:870] = (235, 235, 225)
    box = hand_band._hand_face_box_in_rectified_band(band)
    assert box is not None
    left, top, right, bottom = box
    assert 600 <= left <= 630
    assert 860 <= right <= 880
    assert top <= 50
    assert bottom >= 140


def test_angle_a_guards_trim_both_sides_along_perspective_edges() -> None:
    guarded = hand_band.ANGLE_A_HAND_SEARCH_POLYGON
    assert np.allclose(
        np.asarray(guarded),
        np.asarray(
            (
                (0.10, 0.627),
                (0.84, 0.2348),
                (0.84, 0.4596),
                (0.10, 0.874),
            )
        ),
    )


@pytest.mark.parametrize(
    ("left", "right"),
    ((-0.1, 0.8), (0.5, 0.5), (0.9, 0.2), (0.2, 1.1)),
)
def test_angle_a_guards_reject_invalid_ranges(left: float, right: float) -> None:
    with pytest.raises(ValueError, match="guard fractions"):
        hand_band.trim_quadrilateral_horizontally(
            hand_band.ANGLE_A_HAND_SEARCH_ENVELOPE,
            left_fraction=left,
            right_fraction=right,
        )


def test_angle_a_guards_exclude_outer_objects_and_keep_inner_hand_face() -> None:
    rgb = np.full((300, 600, 3), (70, 130, 120), dtype=np.uint8)
    rgb[:, :50] = (245, 20, 20)
    rgb[:, 520:] = (20, 20, 245)
    rgb[140:215, 220:380] = (235, 235, 225)

    guarded = hand_band.rectify_normalized_quadrilateral(
        rgb, hand_band.ANGLE_A_HAND_SEARCH_POLYGON
    )

    red_outer_pixels = np.count_nonzero(
        (guarded[:, :, 0] > 180)
        & (guarded[:, :, 1] < 80)
        & (guarded[:, :, 2] < 80)
    )
    blue_outer_pixels = np.count_nonzero(
        (guarded[:, :, 2] > 180)
        & (guarded[:, :, 0] < 80)
        & (guarded[:, :, 1] < 80)
    )
    assert red_outer_pixels == 0
    assert blue_outer_pixels == 0
    assert hand_band._hand_face_box_in_rectified_band(guarded) is not None
