from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class NameplateColorCandidate:
    color: str
    box: tuple[int, int, int, int]
    score: float
    confidence: float

    def to_dict(self) -> dict[str, object]:
        return {
            "color": self.color,
            "box": list(self.box),
            "score": round(self.score, 4),
            "confidence": round(self.confidence, 4),
        }


_HUE_RANGES = {
    "yellow": (18, 38),
    "green": (40, 75),
    "blue": (95, 130),
    "magenta": (140, 179),
}


def detect_nameplate_color_candidates(rgb: np.ndarray) -> list[NameplateColorCandidate]:
    """Find broad team-color plates without assigning a player identity.

    The 2025-26 close-up places the physical plate in the lower-middle part of
    the table view.  The fixed lower-third and the later red-bordered inset are
    excluded geometrically.  A season/player mapper may consume these color
    observations, but color alone is deliberately not a confirmed identity.
    """
    height, width = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    candidates: list[NameplateColorCandidate] = []
    kernel = np.ones((7, 15), dtype=np.uint8)
    for color, (low_hue, high_hue) in _HUE_RANGES.items():
        mask = (
            (hsv[:, :, 0] >= low_hue)
            & (hsv[:, :, 0] <= high_hue)
            & (hsv[:, :, 1] >= 100)
            & (hsv[:, :, 2] >= 80)
        ).astype(np.uint8) * 255
        mask[: round(height * 0.40), :] = 0
        mask[round(height * 0.72) :, :] = 0
        mask[:, : round(width * 0.45)] = 0
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, box_width, box_height = cv2.boundingRect(contour)
            aspect = box_width / box_height
            if box_width < width * 0.14 or box_height < height * 0.035:
                continue
            if not 1.8 <= aspect <= 8.0:
                continue
            # 2025-26 strategy inset occupies this corner and has a saturated
            # red/magenta border.  It is auxiliary graphics, not a nameplate.
            if x >= width * 0.79 and y >= height * 0.55:
                continue
            area = float(cv2.contourArea(contour))
            density = float(np.mean(mask[y : y + box_height, x : x + box_width] > 0))
            score = area * (0.5 + density)
            candidates.append(
                NameplateColorCandidate(
                    color=color,
                    box=(x, y, x + box_width, y + box_height),
                    score=score,
                    confidence=min(0.95, score / max(1.0, width * height * 0.012)),
                )
            )
    return sorted(candidates, key=lambda value: value.score, reverse=True)
