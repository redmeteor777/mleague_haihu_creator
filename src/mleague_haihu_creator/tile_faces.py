from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np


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


def split_hand_tiles(rectified: np.ndarray, count: int) -> list[np.ndarray]:
    """Split one or more separated hand blocks into physical tile patches."""
    blocks = detect_hand_block_spans(rectified, count)
    if not blocks:
        return split_aligned_tiles(trim_rectified_row(rectified), count)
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
    # The visible side plane belongs to the first physical tile; it is not
    # padding to discard. trim_rectified_row already places its outer edge near
    # zero, so only allow a small bevel/crop correction here.
    maximum_left_trim = min(round(nominal * 0.30), round(width * 0.03))
    maximum_right_trim = min(round(nominal * 0.65), round(width * 0.08))
    step = max(1, round(nominal * 0.04))
    best_score = -float("inf")
    best_span = (0, width)
    scale = float(np.std(edge_energy)) or 1.0
    left_values = range(0, maximum_left_trim + 1, step)
    for left in left_values:
        for right_trim in range(0, maximum_right_trim + 1, step):
            right = width - right_trim
            tile_width = (right - left) / count
            if not nominal * 0.80 <= tile_width <= nominal * 1.04:
                continue
            positions = np.linspace(left, right, count + 1)
            boundary_score = 0.0
            for value in positions:
                index = int(round(value))
                low = max(0, index - 2)
                high = min(width, index + 3)
                if low < high:
                    boundary_score += float(np.max(edge_energy[low:high])) / scale
            trim_penalty = (left + right_trim) / nominal * 0.25
            width_penalty = abs(tile_width - nominal) / nominal * count * 0.35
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


def trim_rectified_row(rectified: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rectified, cv2.COLOR_RGB2HSV)
    light = (hsv[:, :, 2] >= 135) & (hsv[:, :, 1] <= 115)
    column_fraction = np.mean(light, axis=0)
    smooth = np.convolve(
        column_fraction,
        np.ones(9, dtype=np.float32) / 9,
        mode="same",
    )
    run = _longest_true_run(smooth >= 0.30)
    if run is None:
        return rectified
    left, right = run
    padding = max(2, round(rectified.shape[0] * 0.04))
    left = max(0, left - padding)
    right = min(rectified.shape[1], right + padding)
    if right - left < rectified.shape[1] * 0.35:
        return rectified
    return rectified[:, left:right]
