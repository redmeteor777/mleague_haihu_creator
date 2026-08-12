from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, Sequence

import numpy as np

from .hand_continuity import normalize_tile
from .kan_evidence import KanSignal
from .tile_classifier import TilePrediction


PatchRole = Literal["face", "sideways_face", "stacked_face", "concealed_back"]


class TileClassifier(Protocol):
    def predict(self, rgb: np.ndarray, *, limit: int = 3) -> list[TilePrediction]: ...


@dataclass(frozen=True)
class MeldTilePatch:
    role: PatchRole
    rgb: np.ndarray
    evidence_ref: str


@dataclass(frozen=True)
class MeldTileCandidate:
    tile: int
    score: float
    supporting_face_count: int


@dataclass(frozen=True)
class MeldTileLayout:
    physical_tile_count: int
    concealed_back_count: int
    visible_face_count: int
    candidates: tuple[MeldTileCandidate, ...]
    status: Literal["inferred", "needs_review"]
    evidence_refs: tuple[str, ...]


def classify_four_tile_meld(
    patches: Sequence[MeldTilePatch],
    classifier: TileClassifier,
    *,
    candidate_limit: int = 3,
    inferred_margin: float = 0.10,
) -> MeldTileLayout:
    """Classify a kan layout without assuming four unobscured front faces.

    Kakan commonly shows three base positions plus one stacked tile, while an
    ankan can show two backs.  Geometry supplies four physical roles; only the
    visible faces vote on the common tile type.
    """
    if len(patches) != 4:
        raise ValueError("a kan layout must contain four physical tile patches")
    visible = [value for value in patches if value.role != "concealed_back"]
    if not visible:
        return MeldTileLayout(
            4,
            4,
            0,
            (),
            "needs_review",
            tuple(value.evidence_ref for value in patches),
        )
    predictions = [classifier.predict(value.rgb, limit=candidate_limit) for value in visible]
    codes = {
        normalize_tile(value.code)
        for values in predictions
        for value in values
    }
    candidates: list[MeldTileCandidate] = []
    missing_penalty = 1.25
    for code in codes:
        score = 0.0
        support = 0
        for values in predictions:
            matching = [
                value.score for value in values if normalize_tile(value.code) == code
            ]
            if matching:
                score += min(matching)
                support += 1
            else:
                score += missing_penalty
        candidates.append(MeldTileCandidate(code, score / len(visible), support))
    ordered = tuple(sorted(candidates, key=lambda value: value.score))
    margin = ordered[1].score - ordered[0].score if len(ordered) > 1 else float("inf")
    unanimous = bool(ordered and ordered[0].supporting_face_count == len(visible))
    status: Literal["inferred", "needs_review"] = (
        "inferred" if unanimous and margin >= inferred_margin else "needs_review"
    )
    return MeldTileLayout(
        physical_tile_count=4,
        concealed_back_count=len(patches) - len(visible),
        visible_face_count=len(visible),
        candidates=ordered,
        status=status,
        evidence_refs=tuple(value.evidence_ref for value in patches),
    )


def kan_signal_from_meld_layout(
    layout: MeldTileLayout,
    *,
    actor: int,
    evidence_ref: str,
    image: str | None = None,
    timestamp_seconds: float | None = None,
) -> KanSignal | None:
    if layout.status == "needs_review" or not layout.candidates:
        return None
    best = layout.candidates[0]
    kind = (
        "concealed_four_tile_meld"
        if layout.concealed_back_count >= 2
        else "open_four_tile_meld"
    )
    score = max(0.0, min(1.0, 1.0 - best.score))
    return KanSignal(
        kind,
        score,
        evidence_ref,
        actor=actor,
        tile=best.tile,
        direct=True,
        image=image,
        timestamp_seconds=timestamp_seconds,
    )
