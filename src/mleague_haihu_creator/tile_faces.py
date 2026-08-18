from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from PIL import Image

from .hand_vision import detect_hand_row


VALID_CONCEALED_TILE_COUNTS = (1, 2, 4, 5, 7, 8, 10, 11, 13, 14)


def concealed_tile_count_candidates(
    meld_count: int, *, drawn_tile_present: bool | None = None
) -> tuple[int, ...]:
    """Return visible concealed-tile counts for a player state.

    A meld reduces the standing concealed row by three tiles.  The separately
    drawn tile adds one while it is still present.  ``None`` deliberately keeps
    both hypotheses alive because a broadcast frame may be captured mid-action.
    """
    if not 0 <= meld_count <= 4:
        raise ValueError("meld_count must be between 0 and 4")
    standing = 13 - 3 * meld_count
    if drawn_tile_present is True:
        return (standing + 1,)
    if drawn_tile_present is False:
        return (standing,)
    return (standing, standing + 1)


@dataclass(frozen=True)
class HandRowGeometry:
    corners: tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ]
    score: float
    light_fraction: float


def extend_row_geometry(
    geometry: HandRowGeometry,
    *,
    horizontal_bounds: tuple[int, int],
    maximum_extension_fraction: float = 0.30,
) -> HandRowGeometry:
    """Extend fitted top/bottom lines to a broader face/back component."""
    current_left = geometry.corners[0][0]
    current_right = geometry.corners[1][0]
    width = current_right - current_left
    hint_left, hint_right = horizontal_bounds
    limit = width * maximum_extension_fraction
    left = max(current_left - limit, min(current_left, float(hint_left)))
    right = min(current_right + limit, max(current_right, float(hint_right)))

    def project(first: tuple[float, float], second: tuple[float, float], x: float) -> float:
        slope = (second[1] - first[1]) / (second[0] - first[0])
        return first[1] + slope * (x - first[0])

    top_left, top_right, bottom_right, bottom_left = geometry.corners
    corners = (
        (left, project(top_left, top_right, left)),
        (right, project(top_left, top_right, right)),
        (right, project(bottom_left, bottom_right, right)),
        (left, project(bottom_left, bottom_right, left)),
    )
    return HandRowGeometry(corners, geometry.score, geometry.light_fraction)


def _line_candidates(
    gray: np.ndarray,
    *,
    minimum_expected_tiles: int,
    maximum_candidates: int = 120,
    edge_mask: np.ndarray | None = None,
    slope_range: tuple[float, float] = (-0.62, -0.12),
    intercept_range: tuple[float, float] = (0.25, 0.78),
) -> list[tuple[float, float, float]]:
    edges = cv2.Canny(gray, 60, 160)
    if edge_mask is not None:
        if edge_mask.shape != gray.shape or edge_mask.dtype != np.bool_:
            raise ValueError("edge_mask must be a boolean mask matching gray")
        edges = edges.copy()
        edges[~edge_mask] = 0
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 360,
        threshold=60,
        # A four-meld hand can have only one or two concealed tiles visible.
        # Keep short edges here and reject false positives using row geometry.
        minLineLength=max(
            24,
            round(gray.shape[1] * 0.025),
            minimum_expected_tiles * 10,
        ),
        maxLineGap=18,
    )
    if lines is None:
        return []
    center_x = gray.shape[1] / 2
    by_bin: dict[tuple[int, int], tuple[float, float, float]] = {}
    for value in lines:
        x1, y1, x2, y2 = (float(item) for item in value.reshape(-1)[:4])
        if x2 < x1:
            x1, y1, x2, y2 = x2, y2, x1, y1
        if x2 == x1:
            continue
        slope = (y2 - y1) / (x2 - x1)
        angle = np.degrees(np.arctan(slope))
        length = float(np.hypot(x2 - x1, y2 - y1))
        intercept = y1 + slope * (center_x - x1)
        if not slope_range[0] < slope < slope_range[1]:
            continue
        if not gray.shape[0] * intercept_range[0] < intercept < gray.shape[0] * intercept_range[1]:
            continue
        key = (round(intercept / 5), round(slope / 0.025))
        previous = by_bin.get(key)
        if previous is None or length > previous[2]:
            by_bin[key] = (slope, intercept, length)
    # Short-edge support increases the number of Hough candidates sharply.
    # Long, repeated rack edges are the useful ones; bounding this list keeps
    # the later top/bottom pairing tractable.
    return sorted(by_bin.values(), key=lambda value: value[2], reverse=True)[
        :maximum_candidates
    ]


def normalized_polygon_mask(
    shape: tuple[int, int],
    polygon: tuple[tuple[float, float], ...],
) -> np.ndarray:
    """Return a mask for a normalized convex search polygon."""
    height, width = shape
    if height < 1 or width < 1:
        raise ValueError("shape must be positive")
    if len(polygon) < 3 or any(
        not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0) for x, y in polygon
    ):
        raise ValueError("polygon must contain at least three normalized points")
    points = np.asarray(
        [
            (round(x * (width - 1)), round(y * (height - 1)))
            for x, y in polygon
        ],
        dtype=np.int32,
    )
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, points, 1)
    return mask.astype(bool)


def rectify_normalized_quadrilateral(
    rgb: np.ndarray,
    quadrilateral: tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ],
    *,
    output_height: int = 180,
) -> np.ndarray:
    """Rectify a normalized TL/TR/BR/BL quadrilateral into a rectangle."""
    if output_height < 2:
        raise ValueError("output_height must be at least two")
    height, width = rgb.shape[:2]
    if len(quadrilateral) != 4 or any(
        not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0)
        for x, y in quadrilateral
    ):
        raise ValueError("quadrilateral must contain four normalized points")
    source = np.asarray(
        [(x * (width - 1), y * (height - 1)) for x, y in quadrilateral],
        dtype=np.float32,
    )
    top_width = float(np.linalg.norm(source[1] - source[0]))
    bottom_width = float(np.linalg.norm(source[2] - source[3]))
    left_height = float(np.linalg.norm(source[3] - source[0]))
    right_height = float(np.linalg.norm(source[2] - source[1]))
    physical_width = max(top_width, bottom_width)
    physical_height = max(1.0, (left_height + right_height) / 2.0)
    output_width = max(2, round(physical_width * output_height / physical_height))
    target = np.asarray(
        (
            (0, 0),
            (output_width - 1, 0),
            (output_width - 1, output_height - 1),
            (0, output_height - 1),
        ),
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(source, target)
    return cv2.warpPerspective(rgb, transform, (output_width, output_height))


def _longest_true_run(values: np.ndarray) -> tuple[int, int] | None:
    best: tuple[int, int] | None = None
    start: int | None = None
    for index, value in enumerate(values):
        if value and start is None:
            start = index
        if not value and start is not None:
            if best is None or index - start > best[1] - best[0]:
                best = (start, index)
            start = None
    if start is not None and (best is None or len(values) - start > best[1] - best[0]):
        best = (start, len(values))
    return best


def _fractions_between_lines(
    integral: np.ndarray,
    *,
    x_values: np.ndarray,
    top_slope: float,
    top_intercept: float,
    bottom_slope: float,
    bottom_intercept: float,
    center_x: float,
    height: int,
) -> np.ndarray:
    """Return per-column fractions using a vertical integral image."""
    top = np.rint(top_intercept + top_slope * (x_values - center_x)).astype(
        np.int32
    )
    bottom = np.rint(
        bottom_intercept + bottom_slope * (x_values - center_x)
    ).astype(np.int32)
    top = np.clip(top, 0, height - 1)
    bottom = np.minimum(height, np.maximum(top + 1, bottom))
    sums = integral[bottom, x_values] - integral[top, x_values]
    return sums / (bottom - top)


def detect_row_geometry(
    rgb: np.ndarray,
    *,
    expected_tile_counts: tuple[int, ...] | None = None,
    maximum_line_candidates: int = 120,
    search_polygon: tuple[tuple[float, float], ...] | None = None,
    line_slope_range: tuple[float, float] = (-0.62, -0.12),
    line_intercept_range: tuple[float, float] = (0.25, 0.78),
    top_intercept_range: tuple[float, float] = (0.42, 0.53),
    bottom_intercept_range: tuple[float, float] = (0.54, 0.67),
    separation_range: tuple[float, float] = (0.09, 0.20),
    position_targets: tuple[float, float, float] = (0.48, 0.61, 0.08),
) -> HandRowGeometry | None:
    height, width = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    counts = expected_tile_counts or VALID_CONCEALED_TILE_COUNTS
    if not counts or any(value not in VALID_CONCEALED_TILE_COUNTS for value in counts):
        raise ValueError("expected_tile_counts contains an invalid concealed-hand count")
    if maximum_line_candidates < 2:
        raise ValueError("maximum_line_candidates must be at least two")
    search_mask = (
        normalized_polygon_mask((height, width), search_polygon)
        if search_polygon is not None
        else None
    )
    candidates = _line_candidates(
        gray,
        minimum_expected_tiles=min(counts),
        maximum_candidates=maximum_line_candidates,
        edge_mask=search_mask,
        slope_range=line_slope_range,
        intercept_range=line_intercept_range,
    )
    center_x = width / 2
    sample_left = round(width * 0.08)
    sample_right = round(width * 0.92)
    kernel = np.ones(11, dtype=np.float32) / 11
    light_pixels = ((hsv[:, :, 2] >= 135) & (hsv[:, :, 1] <= 105)).astype(
        np.int32
    )
    ink_pixels = (
        (hsv[:, :, 2] < 105)
        | ((hsv[:, :, 1] > 105) & (hsv[:, :, 2] < 205))
    ).astype(np.int32)
    light_integral = np.vstack(
        (np.zeros((1, width), dtype=np.int32), np.cumsum(light_pixels, axis=0))
    )
    ink_integral = np.vstack(
        (np.zeros((1, width), dtype=np.int32), np.cumsum(ink_pixels, axis=0))
    )
    x_values = np.arange(sample_left, sample_right, dtype=np.int32)
    best: HandRowGeometry | None = None

    top_candidates = tuple(
        candidate
        for candidate in candidates
        if height * top_intercept_range[0]
        < candidate[1]
        < height * top_intercept_range[1]
    )
    bottom_candidates = tuple(
        candidate
        for candidate in candidates
        if height * bottom_intercept_range[0]
        < candidate[1]
        < height * bottom_intercept_range[1]
    )
    for top_slope, top_intercept, _ in top_candidates:
        for bottom_slope, bottom_intercept, _ in bottom_candidates:
            separation = bottom_intercept - top_intercept
            if not height * separation_range[0] < separation < height * separation_range[1]:
                continue
            if abs(top_slope - bottom_slope) > 0.14:
                continue

            fractions = _fractions_between_lines(
                light_integral,
                x_values=x_values,
                top_slope=top_slope,
                top_intercept=top_intercept,
                bottom_slope=bottom_slope,
                bottom_intercept=bottom_intercept,
                center_x=center_x,
                height=height,
            )
            ink_fractions = _fractions_between_lines(
                ink_integral,
                x_values=x_values,
                top_slope=top_slope,
                top_intercept=top_intercept,
                bottom_slope=bottom_slope,
                bottom_intercept=bottom_intercept,
                center_x=center_x,
                height=height,
            )
            smooth = np.convolve(fractions, kernel, mode="same")
            smooth_ink = np.convolve(
                ink_fractions,
                np.ones(31, dtype=np.float32) / 31,
                mode="same",
            )
            # White dragons and strongly lit faces can contain almost no ink.
            # Find the continuous light face band first; requiring ink in every
            # column truncates the row at blank tiles. Validate ink over the
            # complete band after its endpoints have been found instead.
            run = _longest_true_run(smooth >= 0.34)
            if run is None:
                continue
            left_index, right_index = run
            if float(np.mean(smooth_ink[left_index:right_index])) < 0.055:
                continue
            run_width = right_index - left_index
            if run_width < max(12, separation * 0.22):
                continue
            aspect = run_width / separation
            # Tile faces are narrower than they are tall. Gaps around a drawn
            # tile and perspective correction widen the observed range, so this
            # is a compatibility score gate rather than an exact division rule.
            compatible_count = any(
                max(0.18, count * 0.22) < aspect < count * 0.72 + 0.35
                for count in counts
            )
            if not compatible_count:
                continue
            left = sample_left + left_index
            right = sample_left + right_index - 1
            if search_mask is not None:
                boundary_points = (
                    (left, round(top_intercept + top_slope * (left - center_x))),
                    (left, round(bottom_intercept + bottom_slope * (left - center_x))),
                    (right, round(top_intercept + top_slope * (right - center_x))),
                    (right, round(bottom_intercept + bottom_slope * (right - center_x))),
                )
                if any(
                    not (0 <= x < width and 0 <= y < height and search_mask[y, x])
                    for x, y in boundary_points
                ):
                    continue
            left_separation = (
                bottom_intercept
                + bottom_slope * (left - center_x)
                - top_intercept
                - top_slope * (left - center_x)
            )
            right_separation = (
                bottom_intercept
                + bottom_slope * (right - center_x)
                - top_intercept
                - top_slope * (right - center_x)
            )
            if min(left_separation, right_separation) < height * 0.07:
                continue
            mean_light = float(np.mean(smooth[left_index:right_index]))
            target_top, target_bottom, tolerance = position_targets
            top_error = (top_intercept - height * target_top) / (height * tolerance)
            bottom_error = (bottom_intercept - height * target_bottom) / (height * tolerance)
            position_fit = float(np.exp(-(top_error**2 + bottom_error**2)))
            score = run_width * mean_light * position_fit
            if best is not None and score <= best.score:
                continue
            corners = (
                (float(left), float(top_intercept + top_slope * (left - center_x))),
                (float(right), float(top_intercept + top_slope * (right - center_x))),
                (float(right), float(bottom_intercept + bottom_slope * (right - center_x))),
                (float(left), float(bottom_intercept + bottom_slope * (left - center_x))),
            )
            best = HandRowGeometry(corners, score, mean_light)
    return best


# training_data/hand_band's "angle B" images are the mirrored seat position
# around the table from "angle A": the tile row's top/bottom edge lines have
# the opposite slope sign, not a different slope magnitude. Measured on
# count_13_14_b's 40-image calibration set: detect_row_geometry's angle-A
# default line_slope_range=(-0.62,-0.12) alone finds any geometry in only
# 6/40 images; adding the sign-flipped range below raises that to 40/40.
# top_intercept_range/bottom_intercept_range/position_targets/separation_range
# were checked and already fit angle-B's data without change (the row sits in
# the same vertical band of the frame either way).
ANGLE_A_LINE_SLOPE_RANGE = (-0.62, -0.12)
ANGLE_B_LINE_SLOPE_RANGE = (0.12, 0.62)

# Moved here (from hand_recognition.py) so every caller of
# detect_row_geometry_multi_angle, production or provisional, gates on the
# same single threshold instead of each defining its own.
MINIMUM_ROW_GEOMETRY_SCORE = 40.0


def detect_row_geometry_multi_angle(
    rgb: np.ndarray,
    *,
    expected_tile_counts: tuple[int, ...] | None = None,
    slope_ranges: tuple[tuple[float, float], ...] = (
        ANGLE_A_LINE_SLOPE_RANGE,
        ANGLE_B_LINE_SLOPE_RANGE,
    ),
    **kwargs,
) -> HandRowGeometry | None:
    """Try detect_row_geometry under each camera-angle slope hypothesis in
    turn and return the highest-scoring result, without requiring an
    external angle classifier. Provisional: not wired into production.
    """
    best: HandRowGeometry | None = None
    for slope_range in slope_ranges:
        candidate = detect_row_geometry(
            rgb,
            expected_tile_counts=expected_tile_counts,
            line_slope_range=slope_range,
            **kwargs,
        )
        if candidate is not None and (best is None or candidate.score > best.score):
            best = candidate
    return best


def rectify_hand_row(
    rgb: np.ndarray,
    geometry: HandRowGeometry,
    *,
    output_height: int = 120,
) -> np.ndarray:
    source = np.asarray(geometry.corners, dtype=np.float32)
    top_width = np.linalg.norm(source[1] - source[0])
    bottom_width = np.linalg.norm(source[2] - source[3])
    output_width = max(1, round(max(top_width, bottom_width) * output_height / max(
        np.linalg.norm(source[3] - source[0]),
        np.linalg.norm(source[2] - source[1]),
    )))
    target = np.asarray(
        [
            [0, 0],
            [output_width - 1, 0],
            [output_width - 1, output_height - 1],
            [0, output_height - 1],
        ],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(source, target)
    return cv2.warpPerspective(rgb, transform, (output_width, output_height))


def split_equal_tiles(rectified: np.ndarray, count: int) -> list[np.ndarray]:
    if not 1 <= count <= 14:
        raise ValueError("physical tile block count must be from 1 to 14")
    boundaries = np.linspace(0, rectified.shape[1], count + 1).round().astype(int)
    return [
        rectified[:, boundaries[index] : boundaries[index + 1]]
        for index in range(count)
    ]


def _true_runs(values: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, value in enumerate(values):
        if value and start is None:
            start = index
        if not value and start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, len(values)))
    return runs


def _close_short_false_runs(values: np.ndarray, maximum_gap: int) -> np.ndarray:
    result = values.copy()
    for left, right in _true_runs(~values):
        if left > 0 and right < len(values) and right - left <= maximum_gap:
            result[left:right] = True
    return result


def _positive_compositions(total: int, parts: int) -> list[tuple[int, ...]]:
    if parts == 1:
        return [(total,)]
    return [
        tuple(right - left for left, right in zip((0, *cuts), (*cuts, total)))
        for cuts in combinations(range(1, total), parts - 1)
    ]


def detect_hand_block_spans(
    rectified: np.ndarray,
    count: int,
    *,
    maximum_blocks: int = 4,
) -> tuple[tuple[int, int, int], ...]:
    """Detect separated concealed-hand blocks from their coloured top caps.

    A discard can leave a gap in an otherwise sorted hand.  Treating the
    complete bounding span as one equal grid shifts every tile after that gap.
    Broadcast racks expose a saturated back/cap strip above the white face;
    repeated cap runs provide both block starts and a common tile pitch.
    """
    if count not in VALID_CONCEALED_TILE_COUNTS:
        raise ValueError(
            "concealed hand tile count must be one of "
            f"{VALID_CONCEALED_TILE_COUNTS}"
        )
    height, width = rectified.shape[:2]
    if width < count or height < 8:
        return ()
    hsv = cv2.cvtColor(rectified, cv2.COLOR_RGB2HSV)
    upper_bottom = max(3, round(height * 0.35))
    upper = hsv[:upper_bottom]
    saturated = (upper[:, :, 1] >= 55) & (upper[:, :, 2] >= 80)
    if np.count_nonzero(saturated) < max(20, count * 4):
        return ()
    histogram = np.bincount(upper[:, :, 0][saturated], minlength=180)
    hue_candidates: list[int] = []
    for hue in np.argsort(histogram)[::-1]:
        hue = int(hue)
        if histogram[hue] < max(10, count * 2):
            break
        if all(min(abs(hue - prior), 180 - abs(hue - prior)) > 8 for prior in hue_candidates):
            hue_candidates.append(hue)
        if len(hue_candidates) >= 12:
            break

    best: tuple[float, tuple[tuple[int, int, int], ...]] | None = None
    maximum_gap = max(3, round(height * 0.18))
    minimum_run = max(8, round(height * 0.40))
    for hue in hue_candidates:
        hue_values = upper[:, :, 0].astype(np.int16)
        distance = np.minimum(
            np.abs(hue_values - hue), 180 - np.abs(hue_values - hue)
        )
        cap_fraction = np.mean(saturated & (distance <= 8), axis=0)
        smoothed = np.convolve(
            cap_fraction, np.ones(5, dtype=np.float32) / 5, mode="same"
        )
        mask = _close_short_false_runs(smoothed >= 0.03, maximum_gap)
        runs = [
            (left, right)
            for left, right in _true_runs(mask)
            if right - left >= minimum_run
        ]
        if not 1 <= len(runs) <= maximum_blocks:
            continue
        total_width = sum(right - left for left, right in runs)
        common_pitch = total_width / count
        if not height * 0.28 <= common_pitch <= height * 0.68:
            continue
        for allocation in _positive_compositions(count, len(runs)):
            pitches = [
                (right - left) / block_count
                for (left, right), block_count in zip(runs, allocation, strict=True)
            ]
            if any(not height * 0.25 <= pitch <= height * 0.75 for pitch in pitches):
                continue
            pitch_error = sum(
                ((pitch - common_pitch) / common_pitch) ** 2 for pitch in pitches
            )
            # Prefer cap colours that cover the selected spans rather than a
            # coincidental saturated object elsewhere in the rectified row.
            coverage = sum(
                float(np.mean(smoothed[left:right])) * (right - left)
                for left, right in runs
            ) / total_width
            score = pitch_error + (1.0 - min(1.0, coverage)) * 0.08
            value = tuple(
                (left, right, block_count)
                for (left, right), block_count in zip(runs, allocation, strict=True)
            )
            if best is None or score < best[0]:
                best = (score, value)
    return best[1] if best is not None else ()


# Plain green felt is highly saturated at a moderate brightness, so it can
# score as high "cap" saturation and pass detect_hand_block_spans' colour
# check even though no tile is present. Genuine tile rows are mostly light,
# low-saturation faces with only sparse dark glyph ink, so their ink_pixels
# fraction stays well below this bound in practice (observed ~0.22-0.29 on
# confirmed single-block hands, versus ~0.65-0.93 on felt mistaken for a
# block). Reject block spans above the bound rather than trust them blindly.
MAXIMUM_BLOCK_INK_FRACTION = 0.5


def _block_ink_fraction(rectified: np.ndarray, left: int, right: int) -> float:
    hsv = cv2.cvtColor(rectified[:, left:right], cv2.COLOR_RGB2HSV)
    ink = (hsv[:, :, 2] < 105) | ((hsv[:, :, 1] > 105) & (hsv[:, :, 2] < 205))
    return float(np.mean(ink))


def split_hand_tiles(rectified: np.ndarray, count: int) -> list[np.ndarray]:
    """Split one or more separated hand blocks into physical tile patches."""
    blocks = detect_hand_block_spans(rectified, count)
    if blocks and any(
        _block_ink_fraction(rectified, left, right) > MAXIMUM_BLOCK_INK_FRACTION
        for left, right, _ in blocks
    ):
        # At least one candidate block looks like saturated felt rather than a
        # tile face. Do not trust a mix of a real block and a felt block
        # either: a block set built from the wrong number of real blocks
        # would misallocate `count` across them. Fall back to the single-span
        # path below, exactly as when no blocks are detected at all.
        blocks = ()
    if not blocks:
        return split_aligned_tiles(
            trim_rectified_row(trim_table_green_padding(rectified)), count
        )
    tiles: list[np.ndarray] = []
    for left, right, block_count in blocks:
        pitch = (right - left) / block_count
        gray = cv2.cvtColor(rectified, cv2.COLOR_RGB2GRAY).astype(np.float32)
        edge_energy = np.mean(
            np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)), axis=0
        )
        edge_energy = np.convolve(
            edge_energy, np.ones(3, dtype=np.float32) / 3, mode="same"
        )
        search_left = max(left, round(left + pitch * 0.25))
        search_right = min(len(edge_energy) - 1, round(left + pitch * 0.80))
        shift = 0
        if search_left <= search_right:
            seam = max(
                range(search_left, search_right + 1),
                key=lambda index: float(edge_energy[index]),
            )
            baseline = float(np.median(edge_energy[left:right]))
            if float(edge_energy[seam]) >= max(20.0, baseline * 1.25):
                shift = seam - left
        # The cap starts at the outer edge of the visible side plane. Move the
        # complete fixed-width block by that side width so tile zero begins at
        # the first front face instead of half a tile before it.
        shifted_left = min(rectified.shape[1] - 1, left + shift)
        shifted_right = min(rectified.shape[1], right + shift)
        if shifted_right - shifted_left < block_count:
            shifted_left, shifted_right = left, right
        # Once the coloured cap and the front-face origin are known, its span
        # is a stronger geometric ruler than glyph edges.  Equal division also
        # remains stable for white dragons, whose faces provide no ink seam.
        tiles.extend(
            split_equal_tiles(
                rectified[:, shifted_left:shifted_right], block_count
            )
        )
    return tiles


def split_aligned_tiles(rectified: np.ndarray, count: int) -> list[np.ndarray]:
    """Split a row after aligning its outer edges to repeated tile boundaries.

    Perspective rectification commonly leaves a partial side face at either
    end.  Equal division of that padded image shifts every crop.  This searches
    a small range of left/right trims and chooses the regularly spaced boundary
    grid with the strongest full-height vertical edges.
    """
    if not 1 <= count <= 14:
        raise ValueError("physical tile block count must be from 1 to 14")
    height, width = rectified.shape[:2]
    if width < count:
        raise ValueError("rectified row is narrower than its tile count")

    gray = cv2.cvtColor(rectified, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(rectified, cv2.COLOR_RGB2HSV)
    top = max(0, round(height * 0.06))
    bottom = max(top + 1, round(height * 0.94))
    gradient = np.abs(cv2.Sobel(gray[top:bottom], cv2.CV_32F, 1, 0, ksize=3))
    edge_energy = np.mean(gradient, axis=0)

    # The top white thickness and coloured back/cap are much less affected by
    # tile glyphs than the engraved face. Weight their repeated vertical seams.
    upper_bottom = max(2, round(height * 0.38))
    upper_gradient = np.abs(
        cv2.Sobel(gray[:upper_bottom], cv2.CV_32F, 1, 0, ksize=3)
    )
    edge_energy += np.mean(upper_gradient, axis=0) * 1.4

    upper_hsv = hsv[:upper_bottom]
    saturated = (upper_hsv[:, :, 1] >= 55) & (upper_hsv[:, :, 2] >= 80)
    if np.count_nonzero(saturated) >= 20:
        histogram = np.bincount(upper_hsv[:, :, 0][saturated], minlength=180)
        dominant_hue = int(np.argmax(histogram))
        hue = upper_hsv[:, :, 0].astype(np.int16)
        hue_distance = np.minimum(
            np.abs(hue - dominant_hue), 180 - np.abs(hue - dominant_hue)
        )
        back_mask = saturated & (hue_distance <= 12)
        back_seams = np.mean(
            np.abs(np.diff(back_mask.astype(np.float32), axis=1)), axis=0
        )
        edge_energy[1:] += back_seams * 90.0

    white_mask = (upper_hsv[:, :, 1] <= 75) & (upper_hsv[:, :, 2] >= 145)
    white_seams = np.mean(
        np.abs(np.diff(white_mask.astype(np.float32), axis=1)), axis=0
    )
    edge_energy[1:] += white_seams * 65.0
    edge_energy = np.convolve(
        edge_energy, np.ones(3, dtype=np.float32) / 3, mode="same"
    )

    nominal = width / count
    # TILE-006/BUG-061: upstream trimming (trim_table_green_padding,
    # trim_rectified_row) can still leave substantial excess padding even
    # after the BUG-060 fixes, so width/count is sometimes far from a
    # physically plausible single-tile width (measured training range:
    # roughly 28-60px). When that happens, trust the known plausible tile
    # width over the unreliable count-derived nominal, and allow a much
    # larger trim search so genuine boundary edges outside the old narrow
    # "small bevel/crop correction" window can still be found.
    plausible_minimum_tile_width = 28.0
    plausible_maximum_tile_width = 60.0
    nominal_is_implausible = (
        nominal > plausible_maximum_tile_width * 1.2
        or nominal < plausible_minimum_tile_width * 0.8
    )
    if nominal_is_implausible:
        trim_nominal = float(
            np.clip(nominal, plausible_minimum_tile_width, plausible_maximum_tile_width)
        )
        maximum_left_trim = round(width * 0.45)
        maximum_right_trim = round(width * 0.45)
    else:
        trim_nominal = nominal
        # The visible side plane belongs to the first physical tile; it is
        # not padding to discard. trim_rectified_row already places its
        # outer edge near zero, so only allow a small bevel/crop correction
        # here.
        maximum_left_trim = min(round(trim_nominal * 0.30), round(width * 0.03))
        maximum_right_trim = min(round(trim_nominal * 0.65), round(width * 0.08))
    step = max(1, round(trim_nominal * 0.04))
    best_score = -float("inf")
    best_span = (0, width)
    scale = float(np.std(edge_energy)) or 1.0
    left_values = range(0, maximum_left_trim + 1, step)
    for left in left_values:
        for right_trim in range(0, maximum_right_trim + 1, step):
            right = width - right_trim
            tile_width = (right - left) / count
            if not trim_nominal * 0.80 <= tile_width <= trim_nominal * 1.20:
                continue
            positions = np.linspace(left, right, count + 1)
            boundary_score = 0.0
            for value in positions:
                index = int(round(value))
                low = max(0, index - 2)
                high = min(width, index + 3)
                if low < high:
                    boundary_score += float(np.max(edge_energy[low:high])) / scale
            trim_penalty = (left + right_trim) / trim_nominal * 0.25
            width_penalty = abs(tile_width - trim_nominal) / trim_nominal * count * 0.35
            score = boundary_score - trim_penalty - width_penalty
            if score > best_score:
                best_score = score
                best_span = (left, right)

    left, right = best_span
    average_width = (right - left) / count
    minimum_width = max(2, round(average_width * 0.80))
    maximum_width = max(minimum_width + 1, round(average_width * 1.20))
    normalized_edges = edge_energy / scale

    # Select exactly count-1 internal seams. Strong observed seams win; where a
    # reflection hides one, the width penalty supplies a geometrically plausible
    # boundary instead of shifting every later tile.
    previous_scores: dict[int, float] = {left: 0.0}
    parents: list[dict[int, int]] = []
    for boundary_number in range(1, count):
        scores: dict[int, float] = {}
        parent: dict[int, int] = {}
        low_x = left + boundary_number * minimum_width
        high_x = right - (count - boundary_number) * minimum_width
        for x in range(low_x, high_x + 1):
            best_value = -float("inf")
            best_parent: int | None = None
            for prior in range(
                max(left, x - maximum_width), x - minimum_width + 1
            ):
                prior_score = previous_scores.get(prior)
                if prior_score is None:
                    continue
                width_error = (x - prior - average_width) / average_width
                value = (
                    prior_score
                    + float(normalized_edges[x])
                    - width_error * width_error * 5.0
                )
                if value > best_value:
                    best_value = value
                    best_parent = prior
            if best_parent is not None:
                scores[x] = best_value
                parent[x] = best_parent
        previous_scores = scores
        parents.append(parent)

    best_last: int | None = None
    best_total = -float("inf")
    for prior, prior_score in previous_scores.items():
        final_width = right - prior
        if not minimum_width <= final_width <= maximum_width:
            continue
        width_error = (final_width - average_width) / average_width
        value = prior_score - width_error * width_error * 5.0
        if value > best_total:
            best_total = value
            best_last = prior
    if best_last is None:
        return split_equal_tiles(rectified[:, left:right], count)

    internal = [best_last]
    current = best_last
    for parent in reversed(parents[1:]):
        current = parent[current]
        internal.append(current)
    boundaries = [left, *reversed(internal), right]
    return [
        rectified[:, boundaries[index] : boundaries[index + 1]]
        for index in range(count)
    ]


# Matches the M-League 2025-26 felt calibration already used by
# hand_angle_router.py's table_green_mask (hue centred near 84, keeping blue
# tile backs and skin outside the range). Duplicated here rather than shared
# because the two modules currently have no common dependency point for
# season-specific colour constants; consolidate if/when hand_recognition.py
# is wired through the angle router (see ANGLE_ROUTER_DESIGN.md).
_TABLE_GREEN_HSV_LOWER = np.asarray((65, 35, 25), dtype=np.uint8)
_TABLE_GREEN_HSV_UPPER = np.asarray((95, 255, 245), dtype=np.uint8)

# Inter-tile shadows and some tile colours intermittently register as
# table-felt-coloured, chopping a genuine unbroken tile row into several
# not-felt fragments (BUG-060 pattern 3). Bridging felt gaps up to this
# width (comfortably larger than a shadow line, smaller than a plausible
# distinct hand block) keeps the whole row together instead of keeping
# only whichever single fragment happens to be longest.
MAXIMUM_BRIDGED_FELT_GAP = 60


def _bridge_short_false_runs(values: np.ndarray, max_gap: int) -> np.ndarray:
    """Fill False runs of length <= max_gap that have True on both sides."""
    bridged = values.copy()
    gap_start: int | None = None
    for index, value in enumerate(values):
        if value:
            if gap_start is not None:
                if gap_start > 0 and index - gap_start <= max_gap:
                    bridged[gap_start:index] = True
                gap_start = None
        elif gap_start is None:
            gap_start = index
    return bridged


def trim_table_green_padding(rectified: np.ndarray) -> np.ndarray:
    """Crop to the widest column run that is not table-felt coloured.

    extend_row_geometry can widen a row far past the tiles it actually
    contains (BUG-059). Unlike trim_rectified_row's brightness/saturation
    "light" heuristic, which plain felt can pass under some exposures, felt
    has a distinctive hue that skin and tile faces/backs do not share, so
    this is a more reliable first pass before the finer light-based trim.

    A genuine tile row is not reliably non-felt-coloured end to end: shadows
    between tiles and some tile colours intermittently pass the felt test,
    which without bridging (BUG-060 pattern 3) shatters the row into
    fragments and keeps only the longest one, discarding the rest of the
    real tiles. Short felt gaps flanked by non-felt columns on both sides
    are bridged before picking the widest run.
    """
    hsv = cv2.cvtColor(rectified, cv2.COLOR_RGB2HSV)
    is_felt = cv2.inRange(hsv, _TABLE_GREEN_HSV_LOWER, _TABLE_GREEN_HSV_UPPER) > 0
    not_felt = np.mean(is_felt, axis=0) < 0.30
    bridged = _bridge_short_false_runs(not_felt, MAXIMUM_BRIDGED_FELT_GAP)
    run = _longest_true_run(bridged)
    if run is None:
        return rectified
    left, right = run
    if right - left < rectified.shape[1] * 0.10:
        return rectified
    return rectified[:, left:right]


def trim_rectified_row(rectified: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rectified, cv2.COLOR_RGB2HSV)
    light = (hsv[:, :, 2] >= 135) & (hsv[:, :, 1] <= 115)
    column_fraction = np.mean(light, axis=0)
    smooth = np.convolve(
        column_fraction,
        np.ones(9, dtype=np.float32) / 9,
        mode="same",
    )
    # Same "longest single run" fragility as trim_table_green_padding
    # (BUG-060): dark inter-tile boundaries and printed tile characters
    # intermittently fail the "light" test, chopping a genuine tile row
    # into fragments. Bridge short dark gaps before picking the widest run.
    bridged = _bridge_short_false_runs(smooth >= 0.30, MAXIMUM_BRIDGED_FELT_GAP)
    run = _longest_true_run(bridged)
    if run is None:
        return rectified
    left, right = run
    padding = max(2, round(rectified.shape[0] * 0.04))
    left = max(0, left - padding)
    right = min(rectified.shape[1], right + padding)
    if right - left < rectified.shape[1] * 0.35:
        return rectified
    return rectified[:, left:right]


# ---------------------------------------------------------------------------
# TILE-006 (BUG-061 follow-up): provisional tile-by-tile verified detection.
#
# The pipeline above (detect_row_geometry -> extend_row_geometry ->
# rectify_hand_row -> trim_table_green_padding -> trim_rectified_row ->
# split_aligned_tiles) treats each stage's output as trustworthy input for
# the next stage, with no stage verifying that its own result is actually
# complete or correct. Errors compound: a geometry that under- or
# over-captures the true row is baked into the rectified image, and every
# later stage tries to patch that with an unrelated heuristic instead of
# fixing the boundary itself.
#
# This block is a from-scratch, parallel implementation that does not modify
# or remove any of the functions above. It walks outward from a confident
# seed one tile-width at a time, verifying real tile-face evidence at each
# step, and stops extending a side the moment that evidence disappears,
# rather than blindly extrapolating to a coarse broad-box or trusting a
# width/count-derived nominal. It is not wired into split_hand_tiles or
# hand_recognition.py; call split_hand_tiles_v2 directly to use it.
# ---------------------------------------------------------------------------

_TILE_FACE_LIGHT_HSV_MIN_V = 130
_TILE_FACE_LIGHT_HSV_MAX_S = 120
MINIMUM_TILE_FACE_LIGHT_FRACTION = 0.40
MAXIMUM_TILE_STEP_FELT_FRACTION = 0.40


def _autocorrelation_pitch(
    rectified: np.ndarray,
    *,
    minimum_lag_fraction: float = 0.03,
    maximum_lag_fraction: float = 0.20,
) -> float | None:
    """Estimate the repeating single-tile spacing from the row's own edge
    signal via autocorrelation. Scale-independent: does not assume any fixed
    absolute pixel width, unlike width/count or a hard-coded plausible range.
    """
    height, width = rectified.shape[:2]
    if width < 20:
        return None
    gray = cv2.cvtColor(rectified, cv2.COLOR_RGB2GRAY).astype(np.float32)
    top, bottom = max(0, round(height * 0.10)), max(1, round(height * 0.95))
    if bottom <= top:
        return None
    gradient = np.abs(cv2.Sobel(gray[top:bottom], cv2.CV_32F, 1, 0, ksize=3))
    edge = np.mean(gradient, axis=0)
    centred = edge - edge.mean()
    n = len(centred)
    padded = np.zeros(2 * n, dtype=np.float64)
    padded[:n] = centred
    spectrum = np.fft.rfft(padded)
    acf = np.fft.irfft(spectrum * np.conj(spectrum))[:n]
    denom = acf[0]
    if denom <= 1e-6:
        return None
    acf /= denom
    lag_min = max(3, round(n * minimum_lag_fraction))
    lag_max = max(lag_min + 1, min(n - 1, round(n * maximum_lag_fraction)))
    if lag_max <= lag_min:
        return None
    window = acf[lag_min:lag_max]
    best_offset = int(np.argmax(window))
    if window[best_offset] <= 0:
        return None
    return float(lag_min + best_offset)


MINIMUM_SEAM_EDGE_RATIO = 1.15


def _boundary_has_seam_evidence(
    rectified: np.ndarray,
    boundary_x: int,
    *,
    pitch: float,
    search_radius: int = 4,
    seam_edge_ratio: float = MINIMUM_SEAM_EDGE_RATIO,
) -> bool:
    """Check for a genuine tile-to-tile seam near ``boundary_x``.

    A step passing the generic tile-face colour check alone is not enough:
    resampling further inside the same physical tile with a too-small pitch
    also looks like "tile face, not felt" at every step (observed on
    hand-shot-0094, where an 18px autocorrelation misfire produced ten
    18px-wide "tiles" that were really one real tile resampled repeatedly).
    A real seam between tiles shows a locally elevated vertical-edge peak
    (the physical gap/shadow between tiles); a position mid-way through a
    single tile face does not.
    """
    height, width = rectified.shape[:2]
    top, bottom = max(0, round(height * 0.10)), max(1, round(height * 0.95))
    if bottom <= top:
        return False
    window = max(search_radius, round(pitch * 0.6))
    lo = max(0, boundary_x - window)
    hi = min(width, boundary_x + window)
    if hi - lo < 3:
        return False
    gray = cv2.cvtColor(rectified[top:bottom, lo:hi], cv2.COLOR_RGB2GRAY).astype(np.float32)
    gradient = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    edge_energy = np.mean(gradient, axis=0)
    if edge_energy.size < 3:
        return False
    near = max(0, boundary_x - lo - search_radius)
    far = min(edge_energy.size, boundary_x - lo + search_radius + 1)
    if far <= near:
        return False
    peak = float(np.max(edge_energy[near:far]))
    baseline = float(np.median(edge_energy)) + 1e-6
    return peak >= baseline * seam_edge_ratio


def _tile_step_has_face_evidence(
    rectified: np.ndarray,
    left: int,
    right: int,
    *,
    boundary_x: int,
    pitch: float,
    seam_edge_ratio: float = MINIMUM_SEAM_EDGE_RATIO,
) -> bool:
    """Check whether [left, right) in a rectified row shows genuine tile-face
    content (mostly bright/low-saturation, not mostly felt) AND that a real
    seam exists at the boundary being crossed, not just more of the same
    tile resampled with a too-small pitch.
    """
    height, width = rectified.shape[:2]
    left = max(0, left)
    right = min(width, right)
    if right - left < 3:
        return False
    strip = rectified[:, left:right]
    hsv = cv2.cvtColor(strip, cv2.COLOR_RGB2HSV)
    light = (hsv[:, :, 2] >= _TILE_FACE_LIGHT_HSV_MIN_V) & (
        hsv[:, :, 1] <= _TILE_FACE_LIGHT_HSV_MAX_S
    )
    light_fraction = float(np.mean(light))
    felt = cv2.inRange(hsv, _TABLE_GREEN_HSV_LOWER, _TABLE_GREEN_HSV_UPPER) > 0
    felt_fraction = float(np.mean(felt))
    if (
        light_fraction < MINIMUM_TILE_FACE_LIGHT_FRACTION
        or felt_fraction > MAXIMUM_TILE_STEP_FELT_FRACTION
    ):
        return False
    return _boundary_has_seam_evidence(
        rectified, boundary_x, pitch=pitch, seam_edge_ratio=seam_edge_ratio
    )


def _wide_scan_canvas(
    rgb: np.ndarray,
    seed: HandRowGeometry,
    *,
    search_widening_fraction: float = 0.60,
) -> np.ndarray:
    """Rectify a generously widened scan canvas around a confident seed.

    Reuses extend_row_geometry/rectify_hand_row's homography machinery
    purely to obtain a wide search area, not as a trusted final boundary
    (BUG-061): callers verify actual tile positions within this canvas
    themselves instead of trusting the widened box as-is.
    """
    canvas_geometry = seed
    broad = detect_hand_row(rgb)
    if broad is not None:
        canvas_geometry = extend_row_geometry(
            seed,
            horizontal_bounds=(broad.box[0], broad.box[2]),
            maximum_extension_fraction=search_widening_fraction,
        )
    return rectify_hand_row(rgb, canvas_geometry)


@dataclass(frozen=True)
class VerifiedTileSpan:
    """Result of walking outward from a seed, verifying one tile at a time."""

    canvas: np.ndarray
    left: int
    right: int
    tile_count: int
    pitch: float
    reached_target_count: bool


def detect_verified_tile_span(
    rgb: np.ndarray,
    *,
    count: int,
    expected_tile_counts: tuple[int, ...] | None = None,
    search_widening_fraction: float = 0.60,
    seam_edge_ratio: float = MINIMUM_SEAM_EDGE_RATIO,
) -> VerifiedTileSpan | None:
    """Find a tile-row span by verifying real tile-face evidence one tile
    at a time from a confident seed, instead of trusting a single global
    geometry fit or a width/count-derived nominal.

    Returns ``None`` if no seed is found. If verification cannot reach
    ``count`` tiles before evidence runs out on both sides,
    ``reached_target_count`` is ``False`` and callers should treat the
    result as needing review rather than a confirmed ``count``-tile span.
    """
    seed = detect_row_geometry(
        rgb, expected_tile_counts=expected_tile_counts or (count,)
    )
    if seed is None:
        return None

    # Use the existing broad-box extrapolation purely as a wide search
    # canvas to verify within, not as a trusted final boundary. This reuses
    # extend_row_geometry/rectify_hand_row's homography machinery without
    # trusting their combined output as-is (BUG-061).
    canvas = _wide_scan_canvas(rgb, seed, search_widening_fraction=search_widening_fraction)
    canvas_geometry = seed
    broad = detect_hand_row(rgb)
    if broad is not None:
        canvas_geometry = extend_row_geometry(
            seed,
            horizontal_bounds=(broad.box[0], broad.box[2]),
            maximum_extension_fraction=search_widening_fraction,
        )

    # Locate the seed's own span within the wide canvas by re-deriving the
    # same homography scale extend_row_geometry/rectify_hand_row used.
    canvas_width = canvas.shape[1]
    canvas_left_x = canvas_geometry.corners[0][0]
    canvas_right_x = canvas_geometry.corners[1][0]
    canvas_span = canvas_right_x - canvas_left_x
    if canvas_span <= 0:
        return None
    scale = canvas_width / canvas_span
    seed_left = round((seed.corners[0][0] - canvas_left_x) * scale)
    seed_right = round((seed.corners[1][0] - canvas_left_x) * scale)
    seed_left = max(0, min(canvas_width, seed_left))
    seed_right = max(seed_left, min(canvas_width, seed_right))

    pitch = None
    if seed_right - seed_left >= 20:
        pitch = _autocorrelation_pitch(canvas[:, seed_left:seed_right])
    if pitch is None or pitch < 4:
        # Fall back to a count-derived estimate scoped to the seed only
        # (not the whole, possibly-wrong, canvas width) when the seed is too
        # narrow or too weak-signalled for autocorrelation.
        seed_tile_count = max(1, round((seed_right - seed_left) / max(1.0, canvas_width / max(count, 1))))
        pitch = (seed_right - seed_left) / max(1, seed_tile_count)
    if pitch < 4:
        return None

    # Do not derive tile_count from (seed_width / pitch): an unreliable
    # pitch estimate (e.g. too small) makes that division overshoot count
    # and short-circuits the verification walk below entirely, which
    # reintroduces exactly the "trust the width blindly" flaw this function
    # exists to avoid. Instead, always start from a single verified pitch
    # centred on the seed and grow the span one verified step at a time, so
    # tile_count is never anything but 1 + the number of steps that actually
    # passed evidence verification.
    seed_centre = (seed_left + seed_right) / 2.0
    left = seed_centre - pitch / 2.0
    right = seed_centre + pitch / 2.0
    if left < 0:
        right -= left
        left = 0.0
    if right > canvas_width:
        left -= right - canvas_width
        right = float(canvas_width)
    left = max(0.0, left)
    tile_count = 1

    # Walk outward one pitch at a time, verifying real tile-face evidence,
    # until the target count is reached or evidence runs out on both sides.
    left_open = True
    right_open = True
    while tile_count < count and (left_open or right_open):
        extended = False
        if right_open:
            next_right = right + pitch
            if _tile_step_has_face_evidence(
                canvas, round(right), round(next_right),
                boundary_x=round(right), pitch=pitch, seam_edge_ratio=seam_edge_ratio,
            ):
                right = next_right
                tile_count += 1
                extended = True
            else:
                right_open = False
        if tile_count >= count:
            break
        if left_open:
            next_left = left - pitch
            if next_left >= 0 and _tile_step_has_face_evidence(
                canvas, round(next_left), round(left),
                boundary_x=round(left), pitch=pitch, seam_edge_ratio=seam_edge_ratio,
            ):
                left = next_left
                tile_count += 1
                extended = True
            else:
                left_open = False
        if not extended and not left_open and not right_open:
            break

    left_i = max(0, round(left))
    right_i = min(canvas_width, round(right))
    return VerifiedTileSpan(
        canvas=canvas,
        left=left_i,
        right=right_i,
        tile_count=tile_count,
        pitch=pitch,
        reached_target_count=tile_count >= count,
    )


def split_hand_tiles_v2(
    rgb: np.ndarray,
    count: int,
    *,
    expected_tile_counts: tuple[int, ...] | None = None,
    seam_edge_ratio: float = MINIMUM_SEAM_EDGE_RATIO,
) -> list[np.ndarray] | None:
    """Provisional replacement entry point for split_hand_tiles built on
    detect_verified_tile_span. Returns ``None`` (needs_review) instead of a
    plausible-looking but unverified guess when the target count cannot be
    confirmed by tile-by-tile evidence. Not wired into production.

    TILE-006 status: calibrated (40 images/pattern) and validated (disjoint
    10 images/pattern) via the evidence-gated-reporting process; best
    ``seam_edge_ratio`` reached only 18.8% calibration / 16.0% validation
    plausible-success rate. Rejected as insufficient for adoption; left in
    place, unmodified, as a record of a tried-and-rejected approach. Further
    tuning of this specific approach is not planned -- see
    split_hand_tiles_via_template_matching below for the approach pursued
    next.
    """
    span = detect_verified_tile_span(
        rgb, count=count, expected_tile_counts=expected_tile_counts,
        seam_edge_ratio=seam_edge_ratio,
    )
    if span is None or not span.reached_target_count:
        return None
    row = span.canvas[:, span.left : span.right]
    return split_equal_tiles(row, count)


# ---------------------------------------------------------------------------
# TILE-006 approach 3: template matching against existing labelled tile-face
# crops (training_data/tile_candidates), instead of geometry/pitch-derived
# boundaries. Chosen over training a new object-detection model because it
# needs no new per-tile bounding-box ground truth. Provisional: not wired
# into split_hand_tiles/hand_recognition.py.
# ---------------------------------------------------------------------------


def select_tile_face_template_paths(
    templates_root: Path,
    *,
    labels: Sequence[str] | None = None,
    per_label: int = 2,
) -> list[Path]:
    """Deterministically select a small set of individual tile-face crops to
    use as template-matching templates.

    Selection is by ascending filename within each label folder -- not by
    any quality or match-success signal -- so the template set stays
    reproducible and is not cherry-picked from cases already known to work.
    """
    root = Path(templates_root)
    if labels is None:
        labels = sorted(p.name for p in root.iterdir() if p.is_dir() and p.name != "next")
    selected: list[Path] = []
    for label in labels:
        files = sorted((root / label).glob("*.png"))
        selected.extend(files[:per_label])
    return selected


def load_tile_face_templates(
    templates_root: Path,
    *,
    labels: Sequence[str] | None = None,
    per_label: int = 2,
    output_height: int = 120,
) -> list[tuple[str, np.ndarray]]:
    """Load grayscale template crops for template matching.

    Template crops from training_data/tile_candidates already share
    ``output_height`` with rectify_hand_row's canonical output (both are
    120px by default), so matching against a freshly rectified row needs no
    further resizing. Crops that do not match ``output_height`` are skipped
    rather than resized, since resizing would distort their aspect ratio
    relative to a genuinely-scaled row.
    """
    templates: list[tuple[str, np.ndarray]] = []
    for path in select_tile_face_template_paths(templates_root, labels=labels, per_label=per_label):
        with Image.open(path) as source:
            rgb = np.asarray(source.convert("RGB"))
        if rgb.shape[0] != output_height:
            continue
        templates.append((path.parent.name, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)))
    return templates


def _template_curve_peaks(
    curve: np.ndarray, template_width: int, *, score_threshold: float, max_peaks: int
) -> list[tuple[int, float]]:
    """Greedily extract up to ``max_peaks`` local maxima from a single
    template's match-score curve, suppressing a window around each accepted
    peak so the same template does not fire twice on the same physical tile.
    """
    remaining = curve.astype(np.float32).copy()
    suppress = max(1, round(template_width * 0.5))
    peaks: list[tuple[int, float]] = []
    for _ in range(max_peaks):
        idx = int(np.argmax(remaining))
        score = float(remaining[idx])
        if score < score_threshold:
            break
        peaks.append((idx, score))
        lo = max(0, idx - suppress)
        hi = min(remaining.size, idx + suppress + 1)
        remaining[lo:hi] = -np.inf
    return peaks


def _interval_overlap_fraction(
    a_left: float, a_right: float, b_left: float, b_right: float
) -> float:
    intersection = max(0.0, min(a_right, b_right) - max(a_left, b_left))
    union = max(a_right, b_right) - min(a_left, b_left)
    return intersection / union if union > 0 else 0.0


@dataclass(frozen=True)
class TemplateMatchResult:
    """Non-overlapping tile positions found by template matching, sorted
    left-to-right. ``reached_target_count`` is False when fewer than the
    requested count of sufficiently-confident, non-overlapping matches were
    found -- callers should treat that as needs_review, not a guess.
    """

    positions: tuple[tuple[int, int], ...]
    scores: tuple[float, ...]
    labels: tuple[str, ...]
    reached_target_count: bool


def detect_tile_positions_via_template_matching(
    canvas: np.ndarray,
    count: int,
    templates: Sequence[tuple[str, np.ndarray]],
    *,
    score_threshold: float = 0.35,
    overlap_threshold: float = 0.35,
    max_peaks_per_template: int = 3,
) -> TemplateMatchResult:
    """Scan ``canvas`` (RGB or grayscale) for the ``count`` best,
    non-overlapping tile-face matches against ``templates``.

    Each template is matched independently via normalized cross-correlation
    (cv2.matchTemplate, TM_CCOEFF_NORMED); candidates from every template are
    pooled and greedily accepted highest-score-first, rejecting any
    candidate that overlaps an already-accepted one by more than
    ``overlap_threshold`` of their combined horizontal span. This does not
    assume a fixed pitch or tile width -- position and width both come from
    wherever each template actually matches best.
    """
    row_gray = canvas if canvas.ndim == 2 else cv2.cvtColor(canvas, cv2.COLOR_RGB2GRAY)
    candidates: list[tuple[int, int, float, str]] = []
    for label, template_gray in templates:
        width = template_gray.shape[1]
        if template_gray.shape[0] != row_gray.shape[0] or width > row_gray.shape[1]:
            continue
        curve = cv2.matchTemplate(row_gray, template_gray, cv2.TM_CCOEFF_NORMED)[0]
        for left, score in _template_curve_peaks(
            curve, width, score_threshold=score_threshold, max_peaks=max_peaks_per_template
        ):
            candidates.append((left, left + width, score, label))

    candidates.sort(key=lambda candidate: candidate[2], reverse=True)
    accepted: list[tuple[int, int, float, str]] = []
    for left, right, score, label in candidates:
        if len(accepted) >= count:
            break
        if any(
            _interval_overlap_fraction(left, right, a_left, a_right) >= overlap_threshold
            for a_left, a_right, _, _ in accepted
        ):
            continue
        accepted.append((left, right, score, label))

    accepted.sort(key=lambda candidate: candidate[0])
    return TemplateMatchResult(
        positions=tuple((left, right) for left, right, _, _ in accepted),
        scores=tuple(score for _, _, score, _ in accepted),
        labels=tuple(label for _, _, _, label in accepted),
        reached_target_count=len(accepted) == count,
    )


def split_tile_canvas_via_template_matching(
    canvas: np.ndarray,
    count: int,
    templates: Sequence[tuple[str, np.ndarray]],
    *,
    score_threshold: float = 0.35,
    overlap_threshold: float = 0.35,
) -> list[np.ndarray] | None:
    """Split an already-rectified, already-trimmed row canvas into ``count``
    tile crops via template matching. Returns ``None`` (needs_review) when
    template evidence cannot confirm ``count`` distinct, non-overlapping tile
    positions.

    Reuses split_hand_tiles' detect_hand_block_spans/_block_ink_fraction
    handling for hands with melds already exposed, where a called-tile block
    is visually separated from the concealed tiles by a gap: each detected
    block is matched independently against its own tile-count share instead
    of scanning the whole row as one contiguous sequence, exactly like
    split_hand_tiles does for the same case (BUG-059).
    """
    blocks = detect_hand_block_spans(canvas, count)
    if blocks and any(
        _block_ink_fraction(canvas, left, right) > MAXIMUM_BLOCK_INK_FRACTION
        for left, right, _ in blocks
    ):
        blocks = ()
    if blocks:
        tiles: list[np.ndarray] = []
        for left, right, block_count in blocks:
            block_canvas = canvas[:, left:right]
            block_result = detect_tile_positions_via_template_matching(
                block_canvas, block_count, templates,
                score_threshold=score_threshold, overlap_threshold=overlap_threshold,
            )
            if not block_result.reached_target_count:
                return None
            tiles.extend(
                block_canvas[:, block_left:block_right]
                for block_left, block_right in block_result.positions
            )
        return tiles

    result = detect_tile_positions_via_template_matching(
        canvas, count, templates,
        score_threshold=score_threshold, overlap_threshold=overlap_threshold,
    )
    if not result.reached_target_count:
        return None
    return [canvas[:, left:right] for left, right in result.positions]


def split_hand_tiles_via_template_matching(
    rgb: np.ndarray,
    count: int,
    templates: Sequence[tuple[str, np.ndarray]],
    *,
    expected_tile_counts: tuple[int, ...] | None = None,
    score_threshold: float = 0.35,
    overlap_threshold: float = 0.35,
    minimum_row_geometry_score: float = MINIMUM_ROW_GEOMETRY_SCORE,
    search_widening_fraction: float = 0.60,
    slope_ranges: tuple[tuple[float, float], ...] = (
        ANGLE_A_LINE_SLOPE_RANGE,
        ANGLE_B_LINE_SLOPE_RANGE,
    ),
) -> list[np.ndarray] | None:
    """TILE-006 approach 3 entry point: locate tile positions by matching
    existing labelled tile-face crops against a wide scan canvas, instead of
    trusting geometry/pitch-derived boundaries. Returns ``None``
    (needs_review) when template evidence cannot confirm ``count`` distinct,
    non-overlapping tile positions. Not wired into production.

    Tries every slope hypothesis in ``slope_ranges`` (angle-A and angle-B by
    default) and keeps the highest-scoring seed, so callers do not need an
    external angle classifier to use this for either camera angle.

    Reuses production logic where the two measurably agree, and keeps this
    function's own choice where measurement showed reuse was actually worse:
    the same minimum_row_geometry_score gate as hand_recognition.py, and the
    same trim_rectified_row(trim_table_green_padding(...)) composition
    split_hand_tiles already applies (BUG-060) so template matching cannot
    spuriously match felt padding at the row edges. Unlike split_hand_tiles,
    this still widens the canvas via extend_row_geometry before trimming:
    measured directly (40-cal/10-val, tmp/claim_manifest_template_matching_*),
    dropping the extension and rectifying only the tight seed (matching
    split_hand_tiles exactly) regressed the plausible-success rate from
    85.2%/84.0% to 69.9%/74.0% across every folder, not just the long hands
    BUG-061 flagged -- template matching benefits from search room beyond the
    tight seed's exact aspect-ratio-derived width more broadly than
    split_hand_tiles's equal-division approach does.

    Block-vs-whole-row splitting itself is delegated to
    split_tile_canvas_via_template_matching.
    """
    seed = detect_row_geometry_multi_angle(
        rgb, expected_tile_counts=expected_tile_counts or (count,), slope_ranges=slope_ranges
    )
    if seed is None or seed.score < minimum_row_geometry_score:
        return None
    canvas = trim_rectified_row(
        trim_table_green_padding(
            _wide_scan_canvas(rgb, seed, search_widening_fraction=search_widening_fraction)
        )
    )
    return split_tile_canvas_via_template_matching(
        canvas, count, templates,
        score_threshold=score_threshold, overlap_threshold=overlap_threshold,
    )
