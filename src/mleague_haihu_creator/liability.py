from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from .hand_continuity import normalize_tile


MeldKind = Literal["pon", "daiminkan", "ankan", "kakan"]
LiabilityKind = Literal["daisangen", "daisushi", "suukantsu"]

DRAGON_TILES = frozenset({45, 46, 47})
WIND_TILES = frozenset({41, 42, 43, 44})


@dataclass(frozen=True)
class MeldEvent:
    event_ref: str
    kind: MeldKind
    actor: int
    tile: int
    target: int | None = None

    def __post_init__(self) -> None:
        if not self.event_ref:
            raise ValueError("event_ref must not be empty")
        if self.actor not in range(4):
            raise ValueError("actor must be a player slot from 0 to 3")
        if self.target is not None and self.target not in range(4):
            raise ValueError("target must be a player slot from 0 to 3")
        if self.target == self.actor:
            raise ValueError("a player cannot call their own discard")
        if self.kind in {"pon", "daiminkan"} and self.target is None:
            raise ValueError("an open call must identify the discarder")
        if self.kind in {"ankan", "kakan"} and self.target is not None:
            raise ValueError("ankan and kakan do not take a new discard")


@dataclass(frozen=True)
class LiabilityCandidate:
    kind: LiabilityKind
    winner: int
    liable_player: int
    trigger_event_ref: str
    trigger_tile: int


@dataclass
class LiabilityTracker:
    """Track feed events that can establish M-League pao liability.

    A candidate is not proof of the final yakuman. It must later be joined
    with the winner and result-hand observation before being confirmed.
    """

    _honor_sets: list[set[int]] = field(
        default_factory=lambda: [set() for _ in range(4)], init=False
    )
    _kan_counts: list[int] = field(default_factory=lambda: [0] * 4, init=False)
    _open_pon_sets: list[set[int]] = field(
        default_factory=lambda: [set() for _ in range(4)], init=False
    )
    _event_refs: set[str] = field(default_factory=set, init=False)
    candidates: list[LiabilityCandidate] = field(default_factory=list, init=False)

    def record(self, event: MeldEvent) -> tuple[LiabilityCandidate, ...]:
        if event.event_ref in self._event_refs:
            raise ValueError(f"duplicate meld event_ref: {event.event_ref}")
        tile = normalize_tile(event.tile)
        if (
            event.kind == "kakan"
            and tile not in self._open_pon_sets[event.actor]
        ):
            raise ValueError("kakan must upgrade an existing pon")
        if (
            event.kind in {"pon", "daiminkan", "ankan"}
            and tile in self._honor_sets[event.actor]
        ):
            raise ValueError("the same honor set cannot be established twice")

        self._event_refs.add(event.event_ref)
        if event.kind == "pon":
            self._open_pon_sets[event.actor].add(tile)
        elif event.kind == "kakan":
            self._open_pon_sets[event.actor].remove(tile)

        honors = DRAGON_TILES | WIND_TILES
        if event.kind in {"pon", "daiminkan", "ankan"} and tile in honors:
            self._honor_sets[event.actor].add(tile)

        if event.kind in {"daiminkan", "ankan", "kakan"}:
            self._kan_counts[event.actor] += 1

        created: list[LiabilityCandidate] = []
        if event.target is not None:
            honor_sets = self._honor_sets[event.actor]
            if tile in DRAGON_TILES and DRAGON_TILES <= honor_sets:
                created.append(self._candidate("daisangen", event))
            if tile in WIND_TILES and WIND_TILES <= honor_sets:
                created.append(self._candidate("daisushi", event))
            if event.kind == "daiminkan" and self._kan_counts[event.actor] == 4:
                created.append(self._candidate("suukantsu", event))

        self.candidates.extend(created)
        return tuple(created)

    @staticmethod
    def _candidate(kind: LiabilityKind, event: MeldEvent) -> LiabilityCandidate:
        assert event.target is not None
        return LiabilityCandidate(
            kind=kind,
            winner=event.actor,
            liable_player=event.target,
            trigger_event_ref=event.event_ref,
            trigger_tile=event.tile,
        )
