"""Synthetic stage-1 tests using the real 2025-26 geometry profile."""

from __future__ import annotations

import cv2
import numpy as np
import mleague_haihu_creator.hand_angle_router as hand_angle_router

from mleague_haihu_creator.hand_angle_router import (
    EMPTY_EVIDENCE,
    EMPTY_NAMEPLATE_EVIDENCE,
    detect_table_geometry,
    route_camera_angle,
    route_physical_nameplate_angle,
)
from mleague_haihu_creator.season_profile import AngleGeometryProfile, get_season_profile


HEIGHT = 360
WIDTH = 640
PROFILE = get_season_profile("2025-26").broadcast_vision.angle_geometry


def _pixel(point: tuple[float, float]) -> tuple[int, int]:
    return int(round(point[0] * (WIDTH - 1))), int(round(point[1] * (HEIGHT - 1)))


def _draw_profile(
    profile: AngleGeometryProfile,
    *,
    angle: str,
    include_left: bool = True,
    include_right: bool = True,
    include_boundaries: bool = True,
) -> np.ndarray:
    image = np.full((HEIGHT, WIDTH, 3), 110, dtype=np.uint8)
    guides = (
        profile.angle_a_line_guides
        if angle == "angle_a"
        else profile.angle_b_line_guides
    )
    if include_boundaries:
        cv2.line(
            image,
            _pixel(guides.upper_boundary[0]),
            _pixel(guides.upper_boundary[1]),
            (8, 8, 8),
            5,
        )
        cv2.line(
            image,
            _pixel(guides.lower_boundary[0]),
            _pixel(guides.lower_boundary[1]),
            (8, 8, 8),
            5,
        )
    if include_left:
        cv2.line(
            image,
            _pixel(guides.left_seam[0]),
            _pixel(guides.left_seam[1]),
            (8, 8, 8),
            5,
        )
    if include_right:
        cv2.line(
            image,
            _pixel(guides.right_seam[0]),
            _pixel(guides.right_seam[1]),
            (8, 8, 8),
            5,
        )
    return image


def test_routes_synthetic_angle_a() -> None:
    """The real profile routes its own synthetic A envelope to angle A."""

    result = route_camera_angle(_draw_profile(PROFILE, angle="angle_a"), profile=PROFILE)
    assert result.angle_class == "angle_a"
    assert result.reason_code is None


def test_routes_synthetic_angle_b() -> None:
    """The real profile routes the mirrored synthetic envelope to angle B."""

    result = route_camera_angle(_draw_profile(PROFILE, angle="angle_b"), profile=PROFILE)
    assert result.angle_class == "angle_b"
    assert result.reason_code is None


def test_uniform_background_has_no_seam() -> None:
    """The real profile rejects a uniform frame before angle scoring."""

    image = np.full((HEIGHT, WIDTH, 3), 110, dtype=np.uint8)
    result = route_camera_angle(image, profile=PROFILE)
    assert result.angle_class == "not_a_hand"
    assert result.reason_code == "seam_not_detected"


def test_one_sided_seam_completes_partial_scoring() -> None:
    """The real profile accepts partial evidence without raising an exception."""

    image = _draw_profile(
        PROFILE,
        angle="angle_a",
        include_right=False,
        include_boundaries=False,
    )
    result = route_camera_angle(image, profile=PROFILE)
    assert result.angle_class in {"not_a_hand", "angle_a", "angle_b"}
    assert result.evidence.left_seam.detected is True
    assert result.evidence.right_seam.detected is False


def test_symmetric_geometry_is_rejected_as_both_profiles() -> None:
    """A dedicated test profile makes symmetric evidence deliberately ambiguous."""

    balanced = AngleGeometryProfile(
        profile_version="balanced-test",
        angle_a_envelope=PROFILE.angle_a_envelope,
        angle_a_guard_fractions=PROFILE.angle_a_guard_fractions,
        angle_a_line_guides=PROFILE.angle_a_line_guides,
        angle_b_envelope=PROFILE.angle_a_envelope,
        angle_b_guard_fractions=PROFILE.angle_a_guard_fractions,
        angle_b_line_guides=PROFILE.angle_a_line_guides,
        angle_a_nameplate_guide=PROFILE.angle_a_nameplate_guide,
        angle_b_nameplate_guide=PROFILE.angle_b_nameplate_guide,
        seam_search_band=PROFILE.seam_search_band,
        minimum_seam_strength=PROFILE.minimum_seam_strength,
        minimum_angle_margin=PROFILE.minimum_angle_margin,
        minimum_nameplate_strength=PROFILE.minimum_nameplate_strength,
        minimum_nameplate_margin=PROFILE.minimum_nameplate_margin,
    )
    result = route_camera_angle(
        _draw_profile(balanced, angle="angle_a"), profile=balanced
    )
    assert result.angle_class == "not_a_hand"
    assert result.reason_code == "geometry_matches_both_profiles"


def test_unsupported_frame_format_returns_empty_evidence() -> None:
    """The real profile rejects grayscale and RGBA before geometry detection."""

    for image in (
        np.zeros((HEIGHT, WIDTH), dtype=np.uint8),
        np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8),
    ):
        result = route_camera_angle(image, profile=PROFILE)
        assert result.angle_class == "not_a_hand"
        assert result.reason_code == "unsupported_frame_format"
        assert result.evidence == EMPTY_EVIDENCE


def test_router_does_not_mutate_input() -> None:
    """The real profile implementation treats the caller's array as immutable."""

    image = _draw_profile(PROFILE, angle="angle_a")
    before = image.copy()
    route_camera_angle(image, profile=PROFILE)
    route_physical_nameplate_angle(image, profile=PROFILE)
    assert np.array_equal(image, before)
    detect_table_geometry(image, profile=PROFILE)
    assert np.array_equal(image, before)


def _draw_nameplate(angle: str) -> np.ndarray:
    image = np.full((HEIGHT, WIDTH, 3), 110, dtype=np.uint8)
    guide = (
        PROFILE.angle_a_nameplate_guide
        if angle == "angle_a"
        else PROFILE.angle_b_nameplate_guide
    )
    cv2.line(
        image,
        _pixel(guide.long_edge[0]),
        _pixel(guide.long_edge[1]),
        (245, 245, 245),
        7,
    )
    return image


def test_routes_synthetic_angle_a_from_physical_nameplate() -> None:
    result = route_physical_nameplate_angle(
        _draw_nameplate("angle_a"), profile=PROFILE
    )
    assert result.angle_class == "angle_a"
    assert result.reason_code is None
    assert result.evidence.angle_a_line.detected is True


def test_routes_synthetic_angle_b_from_physical_nameplate() -> None:
    result = route_physical_nameplate_angle(
        _draw_nameplate("angle_b"), profile=PROFILE
    )
    assert result.angle_class == "angle_b"
    assert result.reason_code is None
    assert result.evidence.angle_b_line.detected is True


def test_nameplate_router_rejects_missing_plate() -> None:
    image = np.full((HEIGHT, WIDTH, 3), 110, dtype=np.uint8)
    result = route_physical_nameplate_angle(image, profile=PROFILE)
    assert result.angle_class == "not_a_hand"
    assert result.reason_code == "nameplate_not_detected"


def test_nameplate_router_rejects_unsupported_format() -> None:
    result = route_physical_nameplate_angle(
        np.zeros((HEIGHT, WIDTH), dtype=np.uint8), profile=PROFILE
    )
    assert result.angle_class == "not_a_hand"
    assert result.reason_code == "unsupported_frame_format"
    assert result.evidence == EMPTY_NAMEPLATE_EVIDENCE


def test_nameplate_router_skips_b_search_when_a_is_strong(monkeypatch) -> None:
    calls: list[object] = []

    def fake_detect(rgb, *, guide):
        calls.append(guide)
        if guide is PROFILE.angle_b_nameplate_guide:
            raise AssertionError("B search must be skipped after strong A evidence")
        return hand_angle_router.LineEvidence(
            True,
            (0.1, 0.7),
            (0.8, 0.6),
            PROFILE.minimum_nameplate_strength
            + PROFILE.minimum_nameplate_margin
            + 0.01,
        )

    monkeypatch.setattr(hand_angle_router, "_detect_nameplate_line", fake_detect)
    result = route_physical_nameplate_angle(
        np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8), profile=PROFILE
    )

    assert result.angle_class == "angle_a"
    assert result.evidence.angle_a_evaluated is True
    assert result.evidence.angle_b_evaluated is False
    assert calls == [PROFILE.angle_a_nameplate_guide]


def test_nameplate_router_evaluates_b_after_weak_a(monkeypatch) -> None:
    calls: list[object] = []

    def fake_detect(rgb, *, guide):
        calls.append(guide)
        if guide is PROFILE.angle_a_nameplate_guide:
            return hand_angle_router.LineEvidence(
                True, (0.1, 0.7), (0.8, 0.6), 0.01
            )
        return hand_angle_router.LineEvidence(
            True, (0.1, 0.7), (0.8, 0.6), 0.30
        )

    monkeypatch.setattr(hand_angle_router, "_detect_nameplate_line", fake_detect)
    result = route_physical_nameplate_angle(
        np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8), profile=PROFILE
    )

    assert result.angle_class == "angle_b"
    assert result.evidence.angle_a_evaluated is True
    assert result.evidence.angle_b_evaluated is True
    assert calls == [
        PROFILE.angle_a_nameplate_guide,
        PROFILE.angle_b_nameplate_guide,
    ]
