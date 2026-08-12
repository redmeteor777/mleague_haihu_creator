from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import cv2
import numpy as np


@dataclass(frozen=True)
class NameplateMatch:
    label: str
    distance: float
    confidence: float


@dataclass(frozen=True)
class NameplateVoteResult:
    label: str | None
    status: str
    agreement: float
    confidence: float
    votes: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "status": self.status,
            "agreement": round(self.agreement, 4),
            "confidence": round(self.confidence, 4),
            "votes": list(self.votes),
        }


def extract_nameplate_patch(
    rgb: np.ndarray,
    *,
    normalized_box: tuple[float, float, float, float] = (0.58, 0.42, 0.91, 0.66),
) -> np.ndarray:
    """Extract the physical nameplate/rail region from a hand close-up.

    The box is deliberately configurable because it is a broadcast-layout
    parameter.  Classification uses per-game prototypes, so the crop need not
    isolate readable text as long as it contains the same plate consistently.
    """
    height, width = rgb.shape[:2]
    x0, y0, x1, y1 = normalized_box
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError("normalized_box must be inside 0..1")
    left, right = round(x0 * width), round(x1 * width)
    top, bottom = round(y0 * height), round(y1 * height)
    return np.ascontiguousarray(rgb[top:bottom, left:right])


def nameplate_descriptor(rgb: np.ndarray) -> np.ndarray:
    """Describe color, printed glyph layout and logo edges of a plate patch."""
    if rgb.size == 0:
        raise ValueError("nameplate patch must not be empty")
    normalized = cv2.resize(rgb, (128, 48), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(normalized, cv2.COLOR_RGB2HSV)
    histogram = cv2.calcHist(
        [hsv], [0, 1], None, [18, 8], [0, 180, 0, 256]
    ).reshape(-1)
    histogram /= max(float(np.linalg.norm(histogram)), 1e-9)

    gray = cv2.cvtColor(normalized, cv2.COLOR_RGB2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 4)).apply(gray)
    edges = cv2.Canny(gray, 60, 160)
    edge_layout = cv2.resize(edges, (32, 12), interpolation=cv2.INTER_AREA).astype(
        np.float32
    )
    edge_layout /= 255.0
    # Histogram handles team/plate color; spatial edges retain the otherwise
    # unread text and logo as an instance fingerprint.
    return np.concatenate((histogram.astype(np.float32), edge_layout.reshape(-1)))


def descriptor_distance(left: np.ndarray, right: np.ndarray) -> float:
    if left.shape != right.shape:
        raise ValueError("nameplate descriptors must have the same shape")
    # The first 144 elements are the normalized HSV histogram.
    color = float(np.linalg.norm(left[:144] - right[:144]))
    edges = float(np.mean(np.abs(left[144:] - right[144:])))
    return 0.45 * color + 0.55 * edges


def classify_nameplate_descriptor(
    descriptor: np.ndarray,
    prototypes: Mapping[str, Iterable[np.ndarray]],
) -> list[NameplateMatch]:
    """Rank four per-game plate classes against one observation."""
    ranked: list[tuple[str, float]] = []
    for label, values in prototypes.items():
        distances = [descriptor_distance(descriptor, value) for value in values]
        if distances:
            # More than one clean reference per player makes hand occlusion and
            # lighting less influential; nearest reference retains view variants.
            ranked.append((label, min(distances)))
    ranked.sort(key=lambda value: value[1])
    if not ranked:
        return []
    best = ranked[0][1]
    second = ranked[1][1] if len(ranked) > 1 else best + 1.0
    margin = max(0.0, second - best)
    return [
        NameplateMatch(
            label=label,
            distance=distance,
            confidence=(
                min(0.99, margin / max(second, 1e-9)) if index == 0 else 0.0
            ),
        )
        for index, (label, distance) in enumerate(ranked)
    ]


def classify_nameplate_patch(
    rgb: np.ndarray,
    prototypes: Mapping[str, Iterable[np.ndarray]],
) -> list[NameplateMatch]:
    return classify_nameplate_descriptor(nameplate_descriptor(rgb), prototypes)


def aggregate_nameplate_matches(
    matches: Iterable[list[NameplateMatch]],
    *,
    minimum_agreement: float = 2 / 3,
    minimum_confidence: float = 0.08,
) -> NameplateVoteResult:
    values = [value for value in matches if value]
    if not values:
        return NameplateVoteResult(None, "needs_review", 0.0, 0.0, ())
    votes = tuple(value[0].label for value in values)
    counts: dict[str, int] = {}
    for label in votes:
        counts[label] = counts.get(label, 0) + 1
    label = max(counts, key=lambda value: (counts[value], value))
    agreement = counts[label] / len(votes)
    winning_confidences = [
        value[0].confidence for value in values if value[0].label == label
    ]
    confidence = float(np.mean(winning_confidences))
    status = (
        "inferred"
        if agreement >= minimum_agreement and confidence >= minimum_confidence
        else "needs_review"
    )
    return NameplateVoteResult(label, status, agreement, confidence, votes)
