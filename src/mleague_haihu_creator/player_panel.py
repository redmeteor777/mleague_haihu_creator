from dataclasses import dataclass
from typing import Iterable, Sequence

import cv2
import numpy as np


NormalizedBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class SeatColourMatch:
    seat: int
    distance: float


def extract_normalized_patch(rgb: np.ndarray, box: NormalizedBox) -> np.ndarray:
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("RGB image must have shape HxWx3")
    left, top, right, bottom = box
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError("normalized box must be inside 0..1")
    height, width = rgb.shape[:2]
    return np.ascontiguousarray(
        rgb[
            round(top * height) : round(bottom * height),
            round(left * width) : round(right * width),
        ]
    )


def team_colour_descriptor(rgb: np.ndarray) -> np.ndarray:
    """Describe a team-colour patch without relying on readable Japanese text."""

    if rgb.size == 0:
        raise ValueError("team colour patch must not be empty")
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = ((hsv[:, :, 1] >= 70) & (hsv[:, :, 2] >= 45)).astype(np.uint8)
    histogram = cv2.calcHist([hsv], [0], mask, [36], [0, 180]).reshape(-1)
    total = float(histogram.sum())
    if total <= 0:
        return np.zeros(36, dtype=np.float32)
    return (histogram / total).astype(np.float32)


def player_panel_presence_score(
    rgb: np.ndarray,
    *,
    score_rois: Sequence[NormalizedBox],
    accent_rois: Sequence[NormalizedBox] | None = None,
    minimum_accent_fraction: float = 0.20,
) -> float:
    """Return agreement that all four lower score panels are visible."""

    if len(score_rois) != 4:
        raise ValueError("exactly four player score ROIs are required")
    if accent_rois is not None and len(accent_rois) != 4:
        raise ValueError("exactly four player accent ROIs are required")
    if not 0 < minimum_accent_fraction <= 1:
        raise ValueError("minimum_accent_fraction must be inside (0, 1]")
    values: list[float] = []
    for box in score_rois:
        patch = extract_normalized_patch(rgb, box)
        gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
        bright = float(np.mean(gray >= 175))
        dark = float(np.mean(gray <= 75))
        edge = float(np.mean(cv2.Canny(gray, 50, 140) > 0))
        values.append(min(bright / 0.08, dark / 0.35, edge / 0.08, 1.0))
    if accent_rois is not None:
        for box in accent_rois:
            patch = extract_normalized_patch(rgb, box)
            hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
            saturated = float(
                np.mean((hsv[:, :, 1] >= 70) & (hsv[:, :, 2] >= 45))
            )
            values.append(min(saturated / minimum_accent_fraction, 1.0))
    return min(values)


def seat_colour_prototypes(
    frames: Iterable[np.ndarray],
    *,
    accent_rois: Sequence[NormalizedBox],
) -> tuple[np.ndarray, ...]:
    """Build ordered east/south/west/north colour anchors from lower panels."""

    if len(accent_rois) != 4:
        raise ValueError("exactly four player accent ROIs are required")
    per_seat: list[list[np.ndarray]] = [[], [], [], []]
    for rgb in frames:
        for seat, box in enumerate(accent_rois):
            per_seat[seat].append(
                team_colour_descriptor(extract_normalized_patch(rgb, box))
            )
    if any(not values for values in per_seat):
        raise ValueError("at least one lower-panel frame is required")
    prototypes = []
    for values in per_seat:
        prototype = np.median(np.stack(values), axis=0).astype(np.float32)
        total = float(prototype.sum())
        prototypes.append(prototype / total if total > 0 else prototype)
    return tuple(prototypes)


def rank_rail_seats(
    rail_descriptor: np.ndarray,
    prototypes: Sequence[np.ndarray],
) -> list[SeatColourMatch]:
    if len(prototypes) != 4:
        raise ValueError("exactly four seat prototypes are required")
    ranked = [
        SeatColourMatch(
            seat=seat,
            distance=float(np.linalg.norm(rail_descriptor - prototype)),
        )
        for seat, prototype in enumerate(prototypes)
    ]
    return sorted(ranked, key=lambda value: (value.distance, value.seat))
