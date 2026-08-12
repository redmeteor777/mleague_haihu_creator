from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal


ScoreReadStatus = Literal["stable", "transitioning", "unreadable"]


@dataclass(frozen=True)
class PointDisplayObservation:
    displayed_units: int | None
    unit_points: int = 100
    status: ScoreReadStatus = "stable"
    confidence: float = 0.0

    @property
    def points(self) -> int | None:
        if self.displayed_units is None:
            return None
        return self.displayed_units * self.unit_points


def score_player_candidates(
    observation: PointDisplayObservation,
    player_scores: Iterable[int],
    *,
    tolerance_points: int = 0,
) -> tuple[int, ...]:
    """Return player slots compatible with a stable local point display.

    The automatic table display in the sample shows points in 100-point units
    (for example 0250 for 25,000).  Duplicate scores intentionally remain
    ambiguous.  Transitioning result/riichi displays are not identity evidence.
    """
    scores = tuple(player_scores)
    if len(scores) != 4:
        raise ValueError("player_scores must contain four values")
    if tolerance_points < 0:
        raise ValueError("tolerance_points must be non-negative")
    points = observation.points
    if observation.status != "stable" or points is None:
        return (0, 1, 2, 3)
    return tuple(
        player
        for player, score in enumerate(scores)
        if abs(score - points) <= tolerance_points
    )

