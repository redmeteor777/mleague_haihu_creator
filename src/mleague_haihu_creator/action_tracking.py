from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from .tile_classifier import TilePrediction


class TileClassifier(Protocol):
    def predict(self, rgb: np.ndarray, *, limit: int = 3) -> list[TilePrediction]: ...


@dataclass(frozen=True)
class RemovedSlotCandidate:
    position: int
    exposed_table_fraction: float


@dataclass(frozen=True)
class OrientedTilePrediction:
    code: int
    score: float
    quarter_turns: int


def _light_face_mask(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return (hsv[:, :, 2] >= 130) & (hsv[:, :, 1] <= 125)


def _table_felt_mask(rgb: np.ndarray) -> np.ndarray:
    """Return a deliberately broad green-felt mask.

    Hue is evaluated in OpenCV's 0..179 scale. The mask is only compared with
    pixels that were a light tile face in the earlier frame, so it need not
    distinguish felt from every green broadcast graphic.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return (
        (hsv[:, :, 0] >= 35)
        & (hsv[:, :, 0] <= 100)
        & (hsv[:, :, 1] >= 60)
        & (hsv[:, :, 2] >= 40)
    )


def rank_removed_slots(
    before_rectified: np.ndarray,
    after_rectified: np.ndarray,
    *,
    count: int,
) -> list[RemovedSlotCandidate]:
    """Rank slots whose former tile face exposes green felt after a discard.

    The two rows must use the same rectification transform. This makes the
    method independent of tile ordering and robust to a hand that obscures an
    outer anchor in intervening frames: only stable frames before and after the
    action are compared.
    """
    if count <= 0:
        raise ValueError("count must be positive")
    if before_rectified.shape != after_rectified.shape:
        raise ValueError("before and after rows must have the same shape")
    if before_rectified.shape[1] < count:
        raise ValueError("rectified row is narrower than its tile count")

    exposed = _light_face_mask(before_rectified) & _table_felt_mask(after_rectified)
    boundaries = np.linspace(0, before_rectified.shape[1], count + 1).round().astype(int)
    candidates = [
        RemovedSlotCandidate(
            position=index + 1,
            exposed_table_fraction=float(
                np.mean(exposed[:, boundaries[index] : boundaries[index + 1]])
            ),
        )
        for index in range(count)
    ]
    return sorted(candidates, key=lambda value: value.exposed_table_fraction, reverse=True)


def predict_oriented_tile(
    rgb: np.ndarray,
    classifier: TileClassifier,
    *,
    limit: int = 3,
    quarter_turns: tuple[int, ...] = (0, 1, 2, 3),
) -> list[OrientedTilePrediction]:
    """Classify a tile while retaining the best score for each tile code."""
    if limit <= 0:
        raise ValueError("limit must be positive")
    by_code: dict[int, OrientedTilePrediction] = {}
    for turns in quarter_turns:
        image = np.ascontiguousarray(np.rot90(rgb, turns))
        for prediction in classifier.predict(image, limit=max(limit, 10)):
            candidate = OrientedTilePrediction(
                code=prediction.code,
                score=prediction.score,
                quarter_turns=turns,
            )
            previous = by_code.get(candidate.code)
            if previous is None or candidate.score < previous.score:
                by_code[candidate.code] = candidate
    return sorted(by_code.values(), key=lambda value: value.score)[:limit]
