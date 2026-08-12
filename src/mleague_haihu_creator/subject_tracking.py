from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal, Mapping


SubjectStatus = Literal["confirmed", "inferred", "needs_review"]


@dataclass(frozen=True)
class SubjectResolution:
    candidates: tuple[int, ...]
    status: SubjectStatus
    confidence: float
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "playerCandidates": list(self.candidates),
            "status": self.status,
            "confidence": round(self.confidence, 4),
            "reasons": list(self.reasons),
        }


def resolve_subject(
    *,
    nameplate_color: str | None,
    color_status: str,
    color_confidence: float,
    color_to_players: Mapping[str, Iterable[int]],
    legal_turn_players: Iterable[int] = range(4),
    hand_continuity_players: Iterable[int] | None = None,
    score_players: Iterable[int] | None = None,
) -> SubjectResolution:
    """Intersect visual subject evidence with legal turn candidates.

    A color observation never confirms a player by itself.  Even when a color
    maps to one player in the current game, the resulting identity is inferred
    so a changed broadcast palette cannot silently create confirmed events.
    """
    legal = tuple(sorted(set(legal_turn_players)))
    if any(player not in range(4) for player in legal):
        raise ValueError("legal turn players must be slots from 0 to 3")
    if not legal:
        return SubjectResolution(
            candidates=(),
            status="needs_review",
            confidence=0.0,
            reasons=("no legal player remains under turn constraints",),
        )

    reasons = [f"legal turn candidates: {list(legal)}"]
    if hand_continuity_players is not None:
        continuity = tuple(sorted(set(hand_continuity_players)))
        if any(player not in range(4) for player in continuity):
            raise ValueError("hand continuity players must be slots from 0 to 3")
        reasons.append(f"legal hand transitions: {list(continuity)}")
        constrained = tuple(player for player in legal if player in continuity)
        if not constrained:
            return SubjectResolution(
                candidates=tuple(sorted(set(legal) | set(continuity))),
                status="needs_review",
                confidence=0.0,
                reasons=tuple(reasons + ["hand continuity and turn constraints conflict"]),
            )
        legal = constrained
    if score_players is not None:
        score_candidates = tuple(sorted(set(score_players)))
        if any(player not in range(4) for player in score_candidates):
            raise ValueError("score players must be slots from 0 to 3")
        reasons.append(f"stable point-display candidates: {list(score_candidates)}")
        constrained = tuple(player for player in legal if player in score_candidates)
        if not constrained:
            return SubjectResolution(
                candidates=tuple(sorted(set(legal) | set(score_candidates))),
                status="needs_review",
                confidence=0.0,
                reasons=tuple(reasons + ["point display conflicts with other constraints"]),
            )
        legal = constrained
    visual: tuple[int, ...] | None = None
    if nameplate_color is not None and color_status == "confirmed":
        mapped = tuple(sorted(set(color_to_players.get(nameplate_color, ()))))
        if any(player not in range(4) for player in mapped):
            raise ValueError("color mapping players must be slots from 0 to 3")
        if mapped:
            visual = mapped
            reasons.append(
                f"confirmed nameplate color {nameplate_color!r} maps to {list(mapped)}"
            )

    if visual is None:
        candidates = legal
        reasons.append("no reliable nameplate-to-player constraint")
    else:
        candidates = tuple(player for player in legal if player in visual)
        if not candidates:
            return SubjectResolution(
                candidates=tuple(sorted(set(legal) | set(visual))),
                status="needs_review",
                confidence=0.0,
                reasons=tuple(reasons + ["visual and turn constraints conflict"]),
            )

    if len(candidates) == 1:
        confidence = color_confidence if visual is not None else 0.85
        return SubjectResolution(
            candidates=candidates,
            status="inferred",
            confidence=confidence,
            reasons=tuple(reasons + ["constraints leave one player"]),
        )
    return SubjectResolution(
        candidates=candidates,
        status="needs_review",
        confidence=color_confidence if visual is not None else 0.0,
        reasons=tuple(reasons + ["multiple players remain"]),
    )
