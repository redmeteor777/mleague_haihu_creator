from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from .action_tracking import OrientedTilePrediction, predict_oriented_tile
from .tile_classifier import TilePrediction


NormalizedBox = tuple[float, float, float, float]


class TileClassifier(Protocol):
    def predict(self, rgb: np.ndarray, *, limit: int = 3) -> list[TilePrediction]: ...


@dataclass(frozen=True)
class RiverLayout:
    """Camera-specific river geometry expressed as fractions of the frame.

    ``change_roi`` restricts change detection to the visible discard lane.
    ``exclusions`` removes overlays or walls that overlap that lane.  Patch
    padding expands the changed glyph/face fragment to a complete tile crop;
    its values are left, top, right and bottom frame fractions.
    """

    change_roi: NormalizedBox
    patch_padding: tuple[float, float, float, float]
    patch_padding_variants: tuple[tuple[float, float, float, float], ...] = ()
    exclusions: tuple[NormalizedBox, ...] = ()
    reject_roi_border: bool = False

    def __post_init__(self) -> None:
        _validate_normalized_box(self.change_roi, name="change_roi")
        for index, box in enumerate(self.exclusions):
            _validate_normalized_box(box, name=f"exclusions[{index}]")
        for index, padding in enumerate(
            (self.patch_padding, *self.patch_padding_variants)
        ):
            if len(padding) != 4 or any(value < 0.0 or value > 1.0 for value in padding):
                raise ValueError(
                    f"patch padding {index} must contain four values between zero and one"
                )


@dataclass(frozen=True)
class ClassifiedRiverTile:
    change: NewRiverTileCandidate
    patch_boxes: tuple[tuple[int, int, int, int], ...]
    predictions: tuple[OrientedTilePrediction, ...]

    @property
    def patch_box(self) -> tuple[int, int, int, int]:
        return self.patch_boxes[0]

    def discard_candidates(self, *, temperature: float = 0.10) -> list[dict[str, object]]:
        """Return beam-search evidence with the best candidate at log score zero."""
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if not self.predictions:
            return []
        best = min(value.score for value in self.predictions)
        result = []
        for value in self.predictions:
            score = round(-(value.score - best) / temperature, 6)
            result.append({"tile": value.code, "logScore": 0.0 if score == 0 else score})
        return result


@dataclass(frozen=True)
class NewRiverTileCandidate:
    box: tuple[int, int, int, int]
    changed_pixels: int
    fill_ratio: float
    score: float

    def to_dict(self) -> dict[str, object]:
        return {
            "box": list(self.box),
            "changedPixels": self.changed_pixels,
            "fillRatio": round(self.fill_ratio, 4),
            "score": round(self.score, 4),
        }


@dataclass(frozen=True)
class TimedRiverChange:
    frame_index: int
    timestamp_seconds: float
    candidate: NewRiverTileCandidate


@dataclass(frozen=True)
class RiverChangeCluster:
    start_frame_index: int
    end_frame_index: int
    observation_count: int
    representative: TimedRiverChange
    observations: tuple[TimedRiverChange, ...] = ()


@dataclass(frozen=True)
class RiverFrame:
    frame_index: int
    timestamp_seconds: float
    rgb: np.ndarray


@dataclass(frozen=True)
class RiverSequenceObservation:
    before: RiverFrame
    after: RiverFrame
    confirmation: RiverFrame
    cluster: RiverChangeCluster

    @property
    def candidate(self) -> NewRiverTileCandidate:
        return consensus_river_candidate(self.cluster)


@dataclass(frozen=True)
class RiverActionObservation:
    """One complete hand-motion episode inside a reviewed river ROI.

    ``action`` is the frame with the largest adjacent-frame change, while
    ``before`` and ``after`` are outside the motion window.  A persistent
    tile-face change is strong placement evidence.  When the discarded tile
    is immediately taken for a call, that evidence can be absent; the motion
    episode is then retained as ``motion_only`` for later intersection with
    meld evidence instead of being silently dropped.
    """

    before: RiverFrame
    action: RiverFrame
    after: RiverFrame | None
    confirmation: RiverFrame | None
    motion_start_frame_index: int
    motion_end_frame_index: int
    peak_motion_score: float
    change_candidate: NewRiverTileCandidate | None = None

    @property
    def detection_mode(self) -> str:
        if self.after is None:
            return "motion_only_boundary"
        return (
            "persistent_tile"
            if self.change_candidate is not None
            else "motion_only"
        )

    @property
    def has_complete_evidence(self) -> bool:
        return (
            self.after is not None
            and self.confirmation is not None
            and self.after.frame_index != self.confirmation.frame_index
        )


def _validate_normalized_box(box: NormalizedBox, *, name: str) -> None:
    left, top, right, bottom = box
    if not (
        0.0 <= left < right <= 1.0
        and 0.0 <= top < bottom <= 1.0
    ):
        raise ValueError(f"{name} must be a normalized box inside the frame")


def normalized_box_to_pixels(
    box: NormalizedBox,
    frame_shape: tuple[int, ...],
) -> tuple[int, int, int, int]:
    """Convert a resolution-independent box to an inclusive-exclusive ROI."""
    _validate_normalized_box(box, name="box")
    if len(frame_shape) < 2 or frame_shape[0] <= 0 or frame_shape[1] <= 0:
        raise ValueError("frame_shape must contain positive height and width")
    height, width = frame_shape[:2]
    left = max(0, min(width - 1, round(box[0] * width)))
    top = max(0, min(height - 1, round(box[1] * height)))
    right = max(left + 1, min(width, round(box[2] * width)))
    bottom = max(top + 1, min(height, round(box[3] * height)))
    return left, top, right, bottom


def river_tile_patch_box(
    candidate: NewRiverTileCandidate,
    frame_shape: tuple[int, ...],
    layout: RiverLayout,
) -> tuple[int, int, int, int]:
    """Expand a changed fragment to the configured complete-tile crop."""
    if len(frame_shape) < 2 or frame_shape[0] <= 0 or frame_shape[1] <= 0:
        raise ValueError("frame_shape must contain positive height and width")
    height, width = frame_shape[:2]
    pad_left, pad_top, pad_right, pad_bottom = layout.patch_padding
    left = max(0, candidate.box[0] - round(pad_left * width))
    top = max(0, candidate.box[1] - round(pad_top * height))
    right = min(width, candidate.box[2] + round(pad_right * width))
    bottom = min(height, candidate.box[3] + round(pad_bottom * height))
    if left >= right or top >= bottom:
        raise ValueError("expanded river tile patch is empty")
    return left, top, right, bottom


def river_tile_patch_boxes(
    candidate: NewRiverTileCandidate,
    frame_shape: tuple[int, ...],
    layout: RiverLayout,
) -> tuple[tuple[int, int, int, int], ...]:
    """Return distinct crop hypotheses for an imprecise changed fragment."""
    values = []
    for padding in (layout.patch_padding, *layout.patch_padding_variants):
        variant = RiverLayout(
            change_roi=layout.change_roi,
            patch_padding=padding,
            exclusions=layout.exclusions,
            reject_roi_border=layout.reject_roi_border,
        )
        box = river_tile_patch_box(candidate, frame_shape, variant)
        if box not in values:
            values.append(box)
    return tuple(values)


def _box_center_inside(
    box: tuple[int, int, int, int], region: tuple[int, int, int, int]
) -> bool:
    center_x = (box[0] + box[2]) / 2.0
    center_y = (box[1] + box[3]) / 2.0
    return region[0] <= center_x < region[2] and region[1] <= center_y < region[3]


def _box_iou(
    left: tuple[int, int, int, int], right: tuple[int, int, int, int]
) -> float:
    x0 = max(left[0], right[0])
    y0 = max(left[1], right[1])
    x1 = min(left[2], right[2])
    y1 = min(left[3], right[3])
    intersection = max(0, x1 - x0) * max(0, y1 - y0)
    left_area = (left[2] - left[0]) * (left[3] - left[1])
    right_area = (right[2] - right[0]) * (right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union else 0.0


def deduplicate_river_changes(
    observations: list[TimedRiverChange],
    *,
    maximum_frame_gap: int = 4,
    minimum_iou: float = 0.30,
) -> list[RiverChangeCluster]:
    if maximum_frame_gap < 0:
        raise ValueError("maximum_frame_gap must be non-negative")
    values = sorted(observations, key=lambda value: value.frame_index)
    groups: list[list[TimedRiverChange]] = []
    for value in values:
        matched: list[TimedRiverChange] | None = None
        for group in reversed(groups):
            previous = group[-1]
            if value.frame_index - previous.frame_index > maximum_frame_gap:
                break
            if _box_iou(value.candidate.box, previous.candidate.box) >= minimum_iou:
                matched = group
                break
        if matched is None:
            groups.append([value])
        else:
            matched.append(value)
    return [
        RiverChangeCluster(
            start_frame_index=group[0].frame_index,
            end_frame_index=group[-1].frame_index,
            observation_count=len(group),
            representative=max(group, key=lambda value: value.candidate.score),
            observations=tuple(group),
        )
        for group in groups
    ]


def consensus_river_candidate(cluster: RiverChangeCluster) -> NewRiverTileCandidate:
    """Use median geometry so one shadow-inflated component cannot shift a crop."""
    values = cluster.observations or (cluster.representative,)
    boxes = np.asarray([value.candidate.box for value in values], dtype=np.float64)
    box = tuple(int(value + 0.5) for value in np.median(boxes, axis=0))
    changed_pixels = int(
        float(np.median([value.candidate.changed_pixels for value in values])) + 0.5
    )
    fill_ratio = float(np.median([value.candidate.fill_ratio for value in values]))
    score = float(np.median([value.candidate.score for value in values]))
    return NewRiverTileCandidate(box, changed_pixels, fill_ratio, score)


def _light_tile_mask(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return (hsv[:, :, 2] >= 145) & (hsv[:, :, 1] <= 120)


def _felt_mask(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return (
        (hsv[:, :, 0] >= 35)
        & (hsv[:, :, 0] <= 100)
        & (hsv[:, :, 1] >= 55)
        & (hsv[:, :, 2] >= 35)
    )


def detect_new_river_tile_candidates(
    before_rgb: np.ndarray,
    after_rgb: np.ndarray,
    *,
    confirmation_rgb: np.ndarray | None = None,
    roi: tuple[int, int, int, int] | None = None,
    minimum_changed_pixels: int = 80,
    reject_roi_border: bool = True,
) -> list[NewRiverTileCandidate]:
    """Locate regions that changed from green felt to a light tile face.

    Frames must already share the same camera geometry.  The function only
    emits visual change candidates; callers must use a river ROI, persistence,
    and turn state before promoting one to a discard event.
    """
    if before_rgb.shape != after_rgb.shape:
        raise ValueError("before and after frames must have the same shape")
    if confirmation_rgb is not None and confirmation_rgb.shape != before_rgb.shape:
        raise ValueError("confirmation frame must have the same shape")
    if minimum_changed_pixels <= 0:
        raise ValueError("minimum_changed_pixels must be positive")
    height, width = before_rgb.shape[:2]
    if roi is None:
        left, top, right, bottom = 0, 0, width, height
    else:
        left, top, right, bottom = roi
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError("roi must be inside the image")

    before = before_rgb[top:bottom, left:right]
    after = after_rgb[top:bottom, left:right]
    persistent_light = _light_tile_mask(after)
    if confirmation_rgb is not None:
        confirmation = confirmation_rgb[top:bottom, left:right]
        persistent_light &= _light_tile_mask(confirmation)
    changed = (_felt_mask(before) & persistent_light).astype(np.uint8) * 255
    changed = cv2.morphologyEx(
        changed, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8)
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(changed, connectivity=8)
    candidates: list[NewRiverTileCandidate] = []
    for label in range(1, count):
        x, y, box_width, box_height, area = (int(value) for value in stats[label])
        if reject_roi_border and (
            x == 0
            or y == 0
            or x + box_width == right - left
            or y + box_height == bottom - top
        ):
            continue
        if area < minimum_changed_pixels:
            continue
        if box_width < 8 or box_height < 6:
            continue
        if box_width > width * 0.30 or box_height > height * 0.30:
            continue
        aspect = box_width / box_height
        if not 0.35 <= aspect <= 5.0:
            continue
        fill = area / (box_width * box_height)
        score = area * fill
        candidates.append(
            NewRiverTileCandidate(
                box=(left + x, top + y, left + x + box_width, top + y + box_height),
                changed_pixels=area,
                fill_ratio=fill,
                score=score,
            )
        )
    return sorted(candidates, key=lambda value: value.score, reverse=True)


def detect_river_changes_for_layout(
    before_rgb: np.ndarray,
    after_rgb: np.ndarray,
    layout: RiverLayout,
    *,
    confirmation_rgb: np.ndarray | None = None,
    minimum_changed_pixels: int = 80,
) -> list[NewRiverTileCandidate]:
    """Detect persistent changes using resolution-independent camera geometry."""
    roi = normalized_box_to_pixels(layout.change_roi, before_rgb.shape)
    exclusions = [
        normalized_box_to_pixels(box, before_rgb.shape) for box in layout.exclusions
    ]
    values = detect_new_river_tile_candidates(
        before_rgb,
        after_rgb,
        confirmation_rgb=confirmation_rgb,
        roi=roi,
        minimum_changed_pixels=minimum_changed_pixels,
        reject_roi_border=layout.reject_roi_border,
    )
    return [
        value
        for value in values
        if not any(_box_center_inside(value.box, region) for region in exclusions)
    ]


def classify_river_tile_candidate(
    frame_rgb: np.ndarray,
    candidate: NewRiverTileCandidate,
    layout: RiverLayout,
    classifier: TileClassifier,
    *,
    limit: int = 3,
    quarter_turns: tuple[int, ...] = (0, 1, 2, 3),
) -> ClassifiedRiverTile:
    """Expand and classify one detected discard without assuming its rotation."""
    patch_boxes = river_tile_patch_boxes(candidate, frame_rgb.shape, layout)
    by_code: dict[int, OrientedTilePrediction] = {}
    for left, top, right, bottom in patch_boxes:
        for prediction in predict_oriented_tile(
            frame_rgb[top:bottom, left:right],
            classifier,
            limit=max(limit, 10),
            quarter_turns=quarter_turns,
        ):
            previous = by_code.get(prediction.code)
            if previous is None or prediction.score < previous.score:
                by_code[prediction.code] = prediction
    predictions = sorted(by_code.values(), key=lambda value: value.score)[:limit]
    return ClassifiedRiverTile(
        change=candidate,
        patch_boxes=patch_boxes,
        predictions=tuple(predictions),
    )


def scan_river_change_sequence(
    frames: list[RiverFrame],
    layout: RiverLayout,
    *,
    minimum_changed_pixels: int = 80,
    maximum_frame_gap: int = 4,
    minimum_iou: float = 0.30,
) -> list[RiverSequenceObservation]:
    """Choose before/after/confirmation frames inside one stable camera shot.

    Adjacent triples generate raw changes. Repeated observations of the same
    placed tile are clustered, then the last available frame after the cluster
    is used as the stable confirmation/classification image. Callers must not
    combine frames from different camera shots in one invocation.
    """
    if len(frames) < 3:
        return []
    if any(
        frames[index].frame_index >= frames[index + 1].frame_index
        for index in range(len(frames) - 1)
    ):
        raise ValueError("river frames must have strictly increasing indexes")
    position_by_index = {
        value.frame_index: position for position, value in enumerate(frames)
    }
    changes: list[TimedRiverChange] = []
    for position in range(1, len(frames) - 1):
        before = frames[position - 1]
        after = frames[position]
        confirmation = frames[position + 1]
        for candidate in detect_river_changes_for_layout(
            before.rgb,
            after.rgb,
            layout,
            confirmation_rgb=confirmation.rgb,
            minimum_changed_pixels=minimum_changed_pixels,
        ):
            changes.append(
                TimedRiverChange(
                    frame_index=after.frame_index,
                    timestamp_seconds=after.timestamp_seconds,
                    candidate=candidate,
                )
            )
    observations = []
    for cluster in deduplicate_river_changes(
        changes,
        maximum_frame_gap=maximum_frame_gap,
        minimum_iou=minimum_iou,
    ):
        start_position = position_by_index[cluster.start_frame_index]
        end_position = position_by_index[cluster.end_frame_index]
        if start_position == 0 or end_position + 1 >= len(frames):
            continue
        observations.append(
            RiverSequenceObservation(
                before=frames[start_position - 1],
                after=frames[start_position],
                confirmation=frames[end_position + 1],
                cluster=cluster,
            )
        )
    return observations


def _river_motion_scores(
    frames: list[RiverFrame],
    layout: RiverLayout,
) -> list[float]:
    roi = normalized_box_to_pixels(layout.change_roi, frames[0].rgb.shape)
    left, top, right, bottom = roi
    scores = [0.0]
    previous = cv2.cvtColor(
        frames[0].rgb[top:bottom, left:right], cv2.COLOR_RGB2GRAY
    )
    for frame in frames[1:]:
        current = cv2.cvtColor(
            frame.rgb[top:bottom, left:right], cv2.COLOR_RGB2GRAY
        )
        scores.append(float(np.mean(cv2.absdiff(previous, current))) / 255.0)
        previous = current
    return scores


def _motion_windows(
    scores: list[float],
    *,
    threshold: float,
    maximum_quiet_gap: int,
) -> list[tuple[int, int]]:
    active = [index for index, value in enumerate(scores) if value >= threshold]
    if not active:
        return []
    groups = [[active[0]]]
    for index in active[1:]:
        if index - groups[-1][-1] - 1 <= maximum_quiet_gap:
            groups[-1].append(index)
        else:
            groups.append([index])
    return [(group[0], group[-1]) for group in groups]


def scan_river_placement_sequence(
    frames: list[RiverFrame],
    layout: RiverLayout,
    *,
    motion_threshold: float = 0.025,
    maximum_quiet_gap: int = 1,
    minimum_changed_pixels: int = 80,
) -> list[RiverSequenceObservation]:
    """Detect one placement candidate after each river-area motion episode.

    At high sampling rates, adjacent-frame tile differencing repeatedly sees a
    player's moving hand, shadows and partially placed tile.  This detector
    first collapses the entire motion episode, then compares only the last
    stable frame before it with two stable frames after it.  Each motion
    episode can therefore emit at most one discard candidate.
    """

    if len(frames) < 5:
        return []
    if not 0.0 < motion_threshold <= 1.0:
        raise ValueError("motion_threshold must be between zero and one")
    if maximum_quiet_gap < 0:
        raise ValueError("maximum_quiet_gap must be non-negative")
    if any(
        frames[index].frame_index >= frames[index + 1].frame_index
        for index in range(len(frames) - 1)
    ):
        raise ValueError("river frames must have strictly increasing indexes")

    scores = _river_motion_scores(frames, layout)
    observations = []
    for start, end in _motion_windows(
        scores,
        threshold=motion_threshold,
        maximum_quiet_gap=maximum_quiet_gap,
    ):
        before_position = start - 1
        after_position = end + 1
        confirmation_position = end + 2
        if before_position < 0 or confirmation_position >= len(frames):
            continue
        before = frames[before_position]
        after = frames[after_position]
        confirmation = frames[confirmation_position]
        candidates = detect_river_changes_for_layout(
            before.rgb,
            after.rgb,
            layout,
            confirmation_rgb=confirmation.rgb,
            minimum_changed_pixels=minimum_changed_pixels,
        )
        if not candidates:
            continue
        representative = TimedRiverChange(
            frame_index=after.frame_index,
            timestamp_seconds=after.timestamp_seconds,
            candidate=candidates[0],
        )
        observations.append(
            RiverSequenceObservation(
                before=before,
                after=after,
                confirmation=confirmation,
                cluster=RiverChangeCluster(
                    start_frame_index=after.frame_index,
                    end_frame_index=after.frame_index,
                    observation_count=1,
                    representative=representative,
                    observations=(representative,),
                ),
            )
        )
    return observations


def scan_river_action_sequence(
    frames: list[RiverFrame],
    layout: RiverLayout,
    *,
    motion_threshold: float = 0.025,
    maximum_quiet_gap: int = 1,
    minimum_changed_pixels: int = 80,
    retain_motion_only: bool = True,
    retain_boundary_motion: bool = True,
) -> list[RiverActionObservation]:
    """Return complete river-motion episodes with honest evidence roles.

    Unlike :func:`scan_river_placement_sequence`, this function keeps the
    peak-motion frame explicitly and may retain an episode without a
    persistent tile.  The latter is necessary for a discard that is removed
    immediately by chi, pon or daiminkan.  Callers must still intersect
    ``motion_only`` observations with turn/call evidence before promotion to
    a confirmed discard.
    """

    if len(frames) < 5:
        return []
    if not 0.0 < motion_threshold <= 1.0:
        raise ValueError("motion_threshold must be between zero and one")
    if maximum_quiet_gap < 0:
        raise ValueError("maximum_quiet_gap must be non-negative")
    if any(
        frames[index].frame_index >= frames[index + 1].frame_index
        for index in range(len(frames) - 1)
    ):
        raise ValueError("river frames must have strictly increasing indexes")

    scores = _river_motion_scores(frames, layout)
    observations: list[RiverActionObservation] = []
    for start, end in _motion_windows(
        scores,
        threshold=motion_threshold,
        maximum_quiet_gap=maximum_quiet_gap,
    ):
        before_position = start - 1
        if before_position < 0:
            continue

        peak_position = max(range(start, end + 1), key=lambda value: scores[value])
        before = frames[before_position]
        action = frames[peak_position]
        after_position = end + 1
        confirmation_position = end + 2
        after = frames[after_position] if after_position < len(frames) else None
        confirmation = (
            frames[confirmation_position]
            if confirmation_position < len(frames)
            else after
        )
        if after is None and not retain_boundary_motion:
            continue
        candidates = (
            detect_river_changes_for_layout(
                before.rgb,
                after.rgb,
                layout,
                confirmation_rgb=(
                    confirmation.rgb
                    if confirmation is not None
                    and confirmation.frame_index != after.frame_index
                    else None
                ),
                minimum_changed_pixels=minimum_changed_pixels,
            )
            if after is not None
            else []
        )
        candidate = candidates[0] if candidates else None
        if candidate is None and not retain_motion_only:
            continue
        observations.append(
            RiverActionObservation(
                before=before,
                action=action,
                after=after,
                confirmation=confirmation,
                motion_start_frame_index=frames[start].frame_index,
                motion_end_frame_index=frames[end].frame_index,
                peak_motion_score=scores[peak_position],
                change_candidate=candidate,
            )
        )
    return observations
