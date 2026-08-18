from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from .season_profile import (
    AngleGeometryProfile,
    AngleLineGuideProfile,
    NameplateAngleGuideProfile,
)


AngleClass = Literal["angle_a", "angle_b", "not_a_hand"]
NotAHandReasonCode = Literal[
    "seam_not_detected",
    "geometry_matches_neither_profile",
    "geometry_matches_both_profiles",
    "unsupported_frame_format",
    "hand_region_off_screen_or_occluded",
]
NameplateNotAHandReasonCode = Literal[
    "nameplate_not_detected",
    "nameplate_geometry_matches_neither_profile",
    "nameplate_geometry_matches_both_profiles",
    "unsupported_frame_format",
]


@dataclass(frozen=True)
class LineEvidence:
    detected: bool
    start: tuple[float, float] | None
    end: tuple[float, float] | None
    strength: float


@dataclass(frozen=True)
class HandRowCentroidEvidence:
    detected: bool
    centroid: tuple[float, float] | None
    strength: float


@dataclass(frozen=True)
class AngleRouterEvidence:
    left_seam: LineEvidence
    right_seam: LineEvidence
    upper_boundary: LineEvidence
    lower_boundary: LineEvidence
    hand_row_candidate: HandRowCentroidEvidence


@dataclass(frozen=True)
class AngleRouterResult:
    angle_class: AngleClass
    confidence: float
    evidence: AngleRouterEvidence
    profile_version: str
    reason_code: NotAHandReasonCode | None


@dataclass(frozen=True)
class NameplateAngleEvidence:
    angle_a_line: LineEvidence
    angle_b_line: LineEvidence
    angle_a_score: float
    angle_b_score: float
    angle_a_evaluated: bool
    angle_b_evaluated: bool


@dataclass(frozen=True)
class NameplateAngleResult:
    angle_class: AngleClass
    confidence: float
    evidence: NameplateAngleEvidence
    profile_version: str
    reason_code: NameplateNotAHandReasonCode | None


_EMPTY_LINE = LineEvidence(False, None, None, 0.0)
_EMPTY_HAND_ROW = HandRowCentroidEvidence(False, None, 0.0)
EMPTY_EVIDENCE = AngleRouterEvidence(
    left_seam=_EMPTY_LINE,
    right_seam=_EMPTY_LINE,
    upper_boundary=_EMPTY_LINE,
    lower_boundary=_EMPTY_LINE,
    hand_row_candidate=_EMPTY_HAND_ROW,
)
EMPTY_NAMEPLATE_EVIDENCE = NameplateAngleEvidence(
    angle_a_line=_EMPTY_LINE,
    angle_b_line=_EMPTY_LINE,
    angle_a_score=0.0,
    angle_b_score=0.0,
    angle_a_evaluated=False,
    angle_b_evaluated=False,
)

# Stage-1 evidence weights are deliberately local and singular.  They are not
# calibrated probabilities; stage 2 may justify adding them to the profile.
_EVIDENCE_WEIGHTS = {
    "left_seam": 0.25,
    "right_seam": 0.25,
    "upper_boundary": 0.20,
    "lower_boundary": 0.20,
    "hand_row_candidate": 0.10,
}


def _valid_rgb(rgb: np.ndarray) -> bool:
    return isinstance(rgb, np.ndarray) and rgb.ndim == 3 and rgb.shape[2] == 3


def _normalized_line(
    line: tuple[int, int, int, int], *, width: int, height: int
) -> LineEvidence:
    x1, y1, x2, y2 = line
    if x2 < x1:
        x1, y1, x2, y2 = x2, y2, x1, y1
    length = float(np.hypot(x2 - x1, y2 - y1))
    diagonal = max(float(np.hypot(width, height)), 1.0)
    return LineEvidence(
        detected=True,
        start=(x1 / max(width - 1, 1), y1 / max(height - 1, 1)),
        end=(x2 / max(width - 1, 1), y2 / max(height - 1, 1)),
        strength=float(np.clip(length / (0.45 * diagonal), 0.0, 1.0)),
    )


def _line_midpoint(line: LineEvidence) -> tuple[float, float]:
    assert line.start is not None and line.end is not None
    return (
        (line.start[0] + line.end[0]) / 2.0,
        (line.start[1] + line.end[1]) / 2.0,
    )


def _line_slope(line: LineEvidence) -> float:
    assert line.start is not None and line.end is not None
    dx = line.end[0] - line.start[0]
    if abs(dx) < 1e-6:
        return float(np.sign(line.end[1] - line.start[1]) * 10.0)
    return (line.end[1] - line.start[1]) / dx


def _angle_difference(first: LineEvidence, second: LineEvidence) -> float:
    assert first.start is not None and first.end is not None
    assert second.start is not None and second.end is not None
    first_angle = float(
        np.arctan2(first.end[1] - first.start[1], first.end[0] - first.start[0])
    )
    second_angle = float(
        np.arctan2(second.end[1] - second.start[1], second.end[0] - second.start[0])
    )
    difference = abs(first_angle - second_angle) % np.pi
    return float(min(difference, np.pi - difference))


def _point_to_guide_distance(
    point: tuple[float, float],
    guide: LineEvidence,
) -> tuple[float, float]:
    assert guide.start is not None and guide.end is not None
    start = np.asarray(guide.start, dtype=np.float64)
    end = np.asarray(guide.end, dtype=np.float64)
    position = np.asarray(point, dtype=np.float64)
    direction = end - start
    squared_length = float(np.dot(direction, direction))
    if squared_length <= 1e-12:
        return float("inf"), float("inf")
    projection = float(np.dot(position - start, direction) / squared_length)
    closest = start + projection * direction
    return float(np.linalg.norm(position - closest)), projection


def _pick_line_near_guide(
    lines: list[tuple[int, int, int, int]],
    *,
    guide_points: tuple[tuple[float, float], tuple[float, float]],
    table_green_mask: np.ndarray,
    require_table_support: bool,
    width: int,
    height: int,
) -> LineEvidence:
    """Select a possibly occluded Hough fragment near one profile guide."""

    expected = LineEvidence(True, guide_points[0], guide_points[1], 1.0)
    maximum_angle_difference = float(np.deg2rad(32.0))
    maximum_distance = 0.13
    best: tuple[float, LineEvidence] | None = None
    for raw_line in lines:
        observed = _normalized_line(raw_line, width=width, height=height)
        angle_difference = _angle_difference(observed, expected)
        if angle_difference > maximum_angle_difference:
            continue
        distance, projection = _point_to_guide_distance(
            _line_midpoint(observed), expected
        )
        # Do not let a collinear overlay or rail far beyond the calibrated
        # guide endpoints win merely because it is longer than the table cut.
        if distance > maximum_distance or not -0.10 <= projection <= 1.10:
            continue
        angle_score = 1.0 - angle_difference / maximum_angle_difference
        distance_score = 1.0 - distance / maximum_distance
        table_support = _line_table_support(table_green_mask, raw_line)
        if require_table_support and table_support < 0.45:
            continue
        support_score = 1.0 if not require_table_support else table_support
        selection_score = (
            observed.strength * angle_score * distance_score * support_score
        )
        if best is None or selection_score > best[0]:
            best = (selection_score, observed)
    if best is None:
        return _EMPTY_LINE
    score, observed = best
    return LineEvidence(
        detected=True,
        start=observed.start,
        end=observed.end,
        strength=float(np.clip(score, 0.0, 1.0)),
    )


def _line_table_support(
    table_green_mask: np.ndarray,
    line: tuple[int, int, int, int],
) -> float:
    """Measure green felt beside, rather than on, a dark line fragment."""

    x1, y1, x2, y2 = (float(value) for value in line)
    dx, dy = x2 - x1, y2 - y1
    length = max(float(np.hypot(dx, dy)), 1.0)
    perpendicular_x, perpendicular_y = -dy / length, dx / length
    height, width = table_green_mask.shape
    samples_by_side: dict[int, list[float]] = {-1: [], 1: []}
    for fraction in np.linspace(0.05, 0.95, 18):
        center_x = x1 + fraction * dx
        center_y = y1 + fraction * dy
        for offset in (-7.0, -4.0, 4.0, 7.0):
            x = int(round(center_x + perpendicular_x * offset))
            y = int(round(center_y + perpendicular_y * offset))
            if 0 <= x < width and 0 <= y < height:
                side = -1 if offset < 0 else 1
                samples_by_side[side].append(float(table_green_mask[y, x] > 0))
    if not samples_by_side[-1] or not samples_by_side[1]:
        return 0.0
    return float(
        min(np.mean(samples_by_side[-1]), np.mean(samples_by_side[1]))
    )


def _detect_hand_row(rgb: np.ndarray) -> HandRowCentroidEvidence:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.asarray((0, 0, 165)), np.asarray((179, 90, 255)))
    count, _, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    frame_area = rgb.shape[0] * rgb.shape[1]
    candidates: list[tuple[int, int]] = []
    for index in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[index])
        if area < max(20, frame_area * 0.001):
            continue
        if width < height or width / max(height, 1) < 1.5:
            continue
        candidates.append((index, area))
    if not candidates:
        return _EMPTY_HAND_ROW
    index, area = max(candidates, key=lambda item: item[1])
    cx, cy = centroids[index]
    return HandRowCentroidEvidence(
        detected=True,
        centroid=(cx / max(rgb.shape[1] - 1, 1), cy / max(rgb.shape[0] - 1, 1)),
        strength=float(np.clip(area / max(frame_area * 0.08, 1.0), 0.0, 1.0)),
    )


def _hough_lines_in_band(
    rgb: np.ndarray,
    *,
    band_box: tuple[float, float, float, float],
) -> list[tuple[int, int, int, int]]:
    height, width = rgb.shape[:2]
    left, top, right, bottom = band_box
    x0, x1 = int(round(left * width)), int(round(right * width))
    y0, y1 = int(round(top * height)), int(round(bottom * height))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("profile seam_search_band has no pixel area")
    band = np.array(rgb[y0:y1, x0:x1], copy=True)
    gray = cv2.cvtColor(band, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 45, 135, apertureSize=3)
    raw_lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180.0,
        threshold=max(12, int(min(band.shape[:2]) * 0.08)),
        minLineLength=max(10, int(band.shape[1] * 0.08)),
        maxLineGap=max(4, int(band.shape[1] * 0.02)),
    )
    lines: list[tuple[int, int, int, int]] = []
    if raw_lines is not None:
        for values in raw_lines[:, 0, :]:
            bx1, by1, bx2, by2 = (int(value) for value in values)
            lines.append((bx1 + x0, by1 + y0, bx2 + x0, by2 + y0))
    return lines


def _hough_lines(
    rgb: np.ndarray, *, profile: AngleGeometryProfile
) -> list[tuple[int, int, int, int]]:
    return _hough_lines_in_band(rgb, band_box=profile.seam_search_band)


def _detect_nameplate_line(
    rgb: np.ndarray,
    *,
    guide: NameplateAngleGuideProfile,
) -> LineEvidence:
    """Find one long physical-nameplate edge near a season guide."""

    lines = _hough_lines_in_band(rgb, band_box=guide.search_band)
    height, width = rgb.shape[:2]
    no_table_support = np.zeros((height, width), dtype=np.uint8)
    return _pick_line_near_guide(
        lines,
        guide_points=guide.long_edge,
        table_green_mask=no_table_support,
        require_table_support=False,
        width=width,
        height=height,
    )


def route_physical_nameplate_angle(
    rgb: np.ndarray, *, profile: AngleGeometryProfile
) -> NameplateAngleResult:
    """Classify A/B using an A-first cascade over physical nameplate edges.

    Angle A is the overwhelmingly common broadcast view.  A sufficiently
    strong A edge therefore short-circuits the router.  The B search is only
    evaluated when A is absent or not strong enough for early acceptance.
    """

    if not _valid_rgb(rgb):
        return NameplateAngleResult(
            angle_class="not_a_hand",
            confidence=0.0,
            evidence=EMPTY_NAMEPLATE_EVIDENCE,
            profile_version=profile.profile_version,
            reason_code="unsupported_frame_format",
        )
    angle_a_line = _detect_nameplate_line(
        rgb, guide=profile.angle_a_nameplate_guide
    )
    angle_a_score = angle_a_line.strength if angle_a_line.detected else 0.0
    # Requiring both the ordinary strength threshold and the comparison
    # margin makes the early exit stricter than the old final A/B decision.
    early_a_threshold = (
        profile.minimum_nameplate_strength + profile.minimum_nameplate_margin
    )
    if angle_a_score >= early_a_threshold:
        evidence = NameplateAngleEvidence(
            angle_a_line=angle_a_line,
            angle_b_line=_EMPTY_LINE,
            angle_a_score=angle_a_score,
            angle_b_score=0.0,
            angle_a_evaluated=True,
            angle_b_evaluated=False,
        )
        return NameplateAngleResult(
            "angle_a",
            angle_a_score,
            evidence,
            profile.profile_version,
            None,
        )

    angle_b_line = _detect_nameplate_line(
        rgb, guide=profile.angle_b_nameplate_guide
    )
    angle_b_score = angle_b_line.strength if angle_b_line.detected else 0.0
    evidence = NameplateAngleEvidence(
        angle_a_line=angle_a_line,
        angle_b_line=angle_b_line,
        angle_a_score=angle_a_score,
        angle_b_score=angle_b_score,
        angle_a_evaluated=True,
        angle_b_evaluated=True,
    )
    margin = abs(angle_a_score - angle_b_score)
    if not angle_a_line.detected and not angle_b_line.detected:
        return NameplateAngleResult(
            "not_a_hand",
            0.0,
            evidence,
            profile.profile_version,
            "nameplate_not_detected",
        )
    if (
        angle_a_score < profile.minimum_nameplate_strength
        and angle_b_score < profile.minimum_nameplate_strength
    ):
        return NameplateAngleResult(
            "not_a_hand",
            margin,
            evidence,
            profile.profile_version,
            "nameplate_geometry_matches_neither_profile",
        )
    if margin < profile.minimum_nameplate_margin:
        return NameplateAngleResult(
            "not_a_hand",
            margin,
            evidence,
            profile.profile_version,
            "nameplate_geometry_matches_both_profiles",
        )
    return NameplateAngleResult(
        "angle_a" if angle_a_score > angle_b_score else "angle_b",
        margin,
        evidence,
        profile.profile_version,
        None,
    )


def _evidence_for_guides(
    lines: list[tuple[int, int, int, int]],
    *,
    guides: AngleLineGuideProfile,
    hand_row_candidate: HandRowCentroidEvidence,
    table_green_mask: np.ndarray,
    require_table_support: bool,
    width: int,
    height: int,
) -> AngleRouterEvidence:
    return AngleRouterEvidence(
        left_seam=_pick_line_near_guide(
            lines,
            guide_points=guides.left_seam,
            table_green_mask=table_green_mask,
            require_table_support=require_table_support,
            width=width,
            height=height,
        ),
        right_seam=_pick_line_near_guide(
            lines,
            guide_points=guides.right_seam,
            table_green_mask=table_green_mask,
            require_table_support=require_table_support,
            width=width,
            height=height,
        ),
        upper_boundary=_pick_line_near_guide(
            lines,
            guide_points=guides.upper_boundary,
            table_green_mask=table_green_mask,
            require_table_support=require_table_support,
            width=width,
            height=height,
        ),
        lower_boundary=_pick_line_near_guide(
            lines,
            guide_points=guides.lower_boundary,
            table_green_mask=table_green_mask,
            require_table_support=require_table_support,
            width=width,
            height=height,
        ),
        hand_row_candidate=hand_row_candidate,
    )


def _detect_geometry_hypotheses(
    rgb: np.ndarray, *, profile: AngleGeometryProfile
) -> tuple[AngleRouterEvidence, AngleRouterEvidence]:
    lines = _hough_lines(rgb, profile=profile)
    height, width = rgb.shape[:2]
    hand_row_candidate = _detect_hand_row(rgb)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    table_green_mask = cv2.inRange(
        hsv,
        # The M-League felt is centred around HSV hue 84 in the inspected
        # 2025-26 frames. Keep blue tile backs and skin outside this support
        # mask so their edges cannot impersonate table cuts.
        np.asarray((65, 35, 25), dtype=np.uint8),
        np.asarray((95, 255, 245), dtype=np.uint8),
    )
    require_table_support = float(np.mean(table_green_mask > 0)) >= 0.10
    return (
        _evidence_for_guides(
            lines,
            guides=profile.angle_a_line_guides,
            hand_row_candidate=hand_row_candidate,
            table_green_mask=table_green_mask,
            require_table_support=require_table_support,
            width=width,
            height=height,
        ),
        _evidence_for_guides(
            lines,
            guides=profile.angle_b_line_guides,
            hand_row_candidate=hand_row_candidate,
            table_green_mask=table_green_mask,
            require_table_support=require_table_support,
            width=width,
            height=height,
        ),
    )


def detect_table_geometry(
    rgb: np.ndarray, *, profile: AngleGeometryProfile
) -> AngleRouterEvidence:
    """Return the stronger profile-guided geometry without mutating the input."""

    if not _valid_rgb(rgb):
        raise ValueError("rgb must be an HxWx3 numpy array")
    evidence_a, evidence_b = _detect_geometry_hypotheses(rgb, profile=profile)
    score_a = _profile_score(
        evidence_a,
        envelope=profile.angle_a_envelope,
        guides=profile.angle_a_line_guides,
    )
    score_b = _profile_score(
        evidence_b,
        envelope=profile.angle_b_envelope,
        guides=profile.angle_b_line_guides,
    )
    return evidence_a if score_a >= score_b else evidence_b


def _expected_lines(guides: AngleLineGuideProfile) -> dict[str, LineEvidence]:
    return {
        name: LineEvidence(True, points[0], points[1], 1.0)
        for name, points in (
            ("left_seam", guides.left_seam),
            ("right_seam", guides.right_seam),
            ("upper_boundary", guides.upper_boundary),
            ("lower_boundary", guides.lower_boundary),
        )
    }


def _line_compatibility(observed: LineEvidence, expected: LineEvidence) -> float:
    observed_midpoint = _line_midpoint(observed)
    expected_midpoint = _line_midpoint(expected)
    distance = float(np.hypot(
        observed_midpoint[0] - expected_midpoint[0],
        observed_midpoint[1] - expected_midpoint[1],
    ))
    slope_difference = abs(_line_slope(observed) - _line_slope(expected))
    position_score = float(np.clip(1.0 - distance / 0.55, 0.0, 1.0))
    slope_score = float(np.clip(1.0 - slope_difference / 1.25, 0.0, 1.0))
    return observed.strength * (0.45 * position_score + 0.55 * slope_score)


def _profile_score(
    evidence: AngleRouterEvidence,
    *,
    envelope: tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ],
    guides: AngleLineGuideProfile,
) -> float:
    expected = _expected_lines(guides)
    total = 0.0
    for name in ("left_seam", "right_seam", "upper_boundary", "lower_boundary"):
        observed = getattr(evidence, name)
        if not observed.detected:
            continue
        weight = _EVIDENCE_WEIGHTS[name]
        total += weight * _line_compatibility(observed, expected[name])
    hand = evidence.hand_row_candidate
    if hand.detected and hand.centroid is not None:
        center = tuple(np.mean(np.asarray(envelope), axis=0))
        distance = float(np.hypot(hand.centroid[0] - center[0], hand.centroid[1] - center[1]))
        compatibility = hand.strength * float(np.clip(1.0 - distance / 0.65, 0.0, 1.0))
        weight = _EVIDENCE_WEIGHTS["hand_row_candidate"]
        total += weight * compatibility
    # Missing evidence retains its zero contribution. Renormalizing by only
    # detected terms would let a lone hand centroid or one short edge masquerade
    # as a complete, high-confidence table geometry.
    return float(np.clip(total, 0.0, 1.0))


def route_camera_angle(
    rgb: np.ndarray, *, profile: AngleGeometryProfile
) -> AngleRouterResult:
    """Route an RGB frame through the six deterministic geometry steps."""

    if not _valid_rgb(rgb):
        return AngleRouterResult(
            angle_class="not_a_hand",
            confidence=0.0,
            evidence=EMPTY_EVIDENCE,
            profile_version=profile.profile_version,
            reason_code="unsupported_frame_format",
        )
    evidence_a, evidence_b = _detect_geometry_hypotheses(rgb, profile=profile)
    if not any(
        evidence.detected
        for evidence in (
            evidence_a.left_seam,
            evidence_a.right_seam,
            evidence_b.left_seam,
            evidence_b.right_seam,
        )
    ):
        return AngleRouterResult(
            "not_a_hand",
            0.0,
            evidence_a,
            profile.profile_version,
            "seam_not_detected",
        )
    score_a = _profile_score(
        evidence_a,
        envelope=profile.angle_a_envelope,
        guides=profile.angle_a_line_guides,
    )
    score_b = _profile_score(
        evidence_b,
        envelope=profile.angle_b_envelope,
        guides=profile.angle_b_line_guides,
    )
    margin = abs(score_a - score_b)
    evidence = evidence_a if score_a >= score_b else evidence_b
    if (
        score_a < profile.minimum_seam_strength
        and score_b < profile.minimum_seam_strength
    ):
        return AngleRouterResult(
            "not_a_hand",
            margin,
            evidence,
            profile.profile_version,
            "geometry_matches_neither_profile",
        )
    if margin < profile.minimum_angle_margin:
        return AngleRouterResult(
            "not_a_hand",
            margin,
            evidence,
            profile.profile_version,
            "geometry_matches_both_profiles",
        )
    return AngleRouterResult(
        "angle_a" if score_a > score_b else "angle_b",
        margin,
        evidence,
        profile.profile_version,
        None,
    )
