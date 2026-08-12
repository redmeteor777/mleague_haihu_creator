from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


ActionKind = Literal[
    "draw",
    "discard",
    "chi",
    "pon",
    "daiminkan",
    "ankan",
    "kakan",
    "reach",
    "tsumo_agari",
    "ron_agari",
]
Phase = Literal["wait_draw", "wait_discard", "wait_call", "wait_rinshan", "finished"]


class IllegalTurnTransition(ValueError):
    pass


@dataclass(frozen=True)
class TurnAction:
    kind: ActionKind
    actor: int
    tile: int | None = None
    target: int | None = None
    timestamp_seconds: float | None = None
    is_last_live_wall_tile: bool = False

    def __post_init__(self) -> None:
        if self.actor not in range(4):
            raise ValueError("actor must be a player slot from 0 to 3")
        if self.target is not None and self.target not in range(4):
            raise ValueError("target must be a player slot from 0 to 3")
        if self.is_last_live_wall_tile and self.kind != "draw":
            raise ValueError("only a draw can be marked as the last live-wall tile")


@dataclass
class TurnTracker:
    dealer: int
    maximum_kans: int = 4
    current_actor: int = field(init=False)
    phase: Phase = field(default="wait_draw", init=False)
    last_discard_actor: int | None = field(default=None, init=False)
    last_discard_tile: int | None = field(default=None, init=False)
    last_draw_was_haitei: bool = field(default=False, init=False)
    last_discard_was_houtei: bool = field(default=False, init=False)
    kan_count: int = field(default=0, init=False)
    agari_forfeit: set[int] = field(default_factory=set, init=False)
    reach_declared: set[int] = field(default_factory=set, init=False)
    actions: list[TurnAction] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        if self.dealer not in range(4):
            raise ValueError("dealer must be a player slot from 0 to 3")
        if self.maximum_kans < 0:
            raise ValueError("maximum_kans must be non-negative")
        self.current_actor = self.dealer

    def mark_agari_forfeit(self, player: int) -> None:
        if player not in range(4):
            raise ValueError("player must be a player slot from 0 to 3")
        self.agari_forfeit.add(player)

    def _fail(self, action: TurnAction, reason: str) -> None:
        raise IllegalTurnTransition(
            f"cannot apply {action.kind} by P{action.actor} while {self.phase}: {reason}"
        )

    def _validate_called_discard(self, action: TurnAction) -> None:
        if self.phase != "wait_call" or self.last_discard_actor is None:
            self._fail(action, "there is no callable discard")
        if action.target != self.last_discard_actor:
            self._fail(action, "target is not the last discarder")
        if action.actor == action.target:
            self._fail(action, "a player cannot call their own discard")
        if (
            action.tile is not None
            and self.last_discard_tile is not None
            and action.tile != self.last_discard_tile
        ):
            self._fail(action, "called tile does not match the last discard")

    def apply(self, action: TurnAction) -> None:
        if self.phase == "finished":
            self._fail(action, "the round has already finished")
        if action.actor in self.agari_forfeit and action.kind in {
            "chi",
            "pon",
            "daiminkan",
            "ankan",
            "kakan",
            "reach",
            "tsumo_agari",
            "ron_agari",
        }:
            self._fail(action, "the player has forfeited calls, reach and agari")

        if action.kind == "draw":
            if self.phase == "wait_rinshan" and action.is_last_live_wall_tile:
                self._fail(action, "a rinshan draw is not a live-wall haitei draw")
            if self.phase == "wait_call":
                assert self.last_discard_actor is not None
                expected = (self.last_discard_actor + 1) % 4
                if action.actor != expected:
                    self._fail(action, f"next draw belongs to P{expected}")
            elif self.phase in ("wait_draw", "wait_rinshan"):
                if action.actor != self.current_actor:
                    self._fail(action, f"draw belongs to P{self.current_actor}")
            else:
                self._fail(action, "a discard is required before another draw")
            self.current_actor = action.actor
            self.phase = "wait_discard"
            self.last_discard_actor = None
            self.last_discard_tile = None
            self.last_draw_was_haitei = action.is_last_live_wall_tile
            self.last_discard_was_houtei = False

        elif action.kind == "discard":
            if self.phase != "wait_discard" or action.actor != self.current_actor:
                self._fail(action, f"discard belongs to P{self.current_actor}")
            self.phase = "wait_call"
            self.last_discard_actor = action.actor
            self.last_discard_tile = action.tile
            self.last_discard_was_houtei = self.last_draw_was_haitei
            self.last_draw_was_haitei = False

        elif action.kind in ("chi", "pon", "daiminkan"):
            self._validate_called_discard(action)
            if self.last_discard_was_houtei:
                self._fail(action, "chi, pon and kan are forbidden on the houtei discard")
            assert action.target is not None
            if action.kind == "chi" and action.actor != (action.target + 1) % 4:
                self._fail(action, "chi is only legal from the preceding player")
            if action.kind == "daiminkan":
                if self.kan_count >= self.maximum_kans:
                    self._fail(action, "the round already has the maximum number of kans")
                self.kan_count += 1
            self.current_actor = action.actor
            self.phase = "wait_rinshan" if action.kind == "daiminkan" else "wait_discard"
            self.last_discard_actor = None
            self.last_discard_tile = None
            self.last_discard_was_houtei = False

        elif action.kind in ("ankan", "kakan"):
            if self.phase != "wait_discard" or action.actor != self.current_actor:
                self._fail(action, f"kan belongs to P{self.current_actor}")
            if self.last_draw_was_haitei:
                self._fail(action, "kan is forbidden after the haitei draw")
            if self.kan_count >= self.maximum_kans:
                self._fail(action, "the round already has the maximum number of kans")
            self.kan_count += 1
            self.phase = "wait_rinshan"
            self.last_discard_actor = None
            self.last_discard_tile = None

        elif action.kind == "reach":
            if self.phase != "wait_discard" or action.actor != self.current_actor:
                self._fail(action, f"reach belongs to P{self.current_actor}")
            if action.actor in self.reach_declared:
                self._fail(action, "the player has already declared reach")
            if self.last_draw_was_haitei:
                self._fail(action, "reach is forbidden after the haitei draw")
            self.reach_declared.add(action.actor)

        elif action.kind == "tsumo_agari":
            if self.phase != "wait_discard" or action.actor != self.current_actor:
                self._fail(action, f"tsumo agari belongs to P{self.current_actor}")
            self.phase = "finished"

        elif action.kind == "ron_agari":
            self._validate_called_discard(action)
            self.phase = "finished"

        self.actions.append(action)
