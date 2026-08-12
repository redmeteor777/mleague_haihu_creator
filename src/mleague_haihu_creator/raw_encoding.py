from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal
from urllib.parse import quote

from .result_observation import ResolvedRoundResult
from .turn_tracking import IllegalTurnTransition, TurnAction, TurnTracker


RawActionKind = Literal[
    "draw",
    "discard",
    "chi",
    "pon",
    "daiminkan",
    "ankan",
    "kakan",
    "reach",
]
_ROUND_ID = re.compile(r"^([1-4])z([1-4])-(\d+)$")
_TILES = frozenset(
    [*(range(11, 20)), *(range(21, 30)), *(range(31, 40)), *(range(41, 48)), 51, 52, 53]
)


def normalize_tile(tile: int) -> int:
    return {51: 15, 52: 25, 53: 35}.get(tile, tile)


def _tile_text(tile: int) -> str:
    if tile not in _TILES:
        raise ValueError(f"unsupported tile code: {tile}")
    return str(tile)


@dataclass(frozen=True)
class RawAction:
    kind: RawActionKind
    actor: int
    tile: int | None = None
    target: int | None = None
    consumed: tuple[int, ...] = ()
    tsumogiri: bool = False

    def __post_init__(self) -> None:
        if self.actor not in range(4):
            raise ValueError("actor must be a player slot from 0 to 3")
        if self.target is not None and self.target not in range(4):
            raise ValueError("target must be a player slot from 0 to 3")
        if self.tile is not None:
            _tile_text(self.tile)
        for tile in self.consumed:
            _tile_text(tile)
        if self.tsumogiri and self.kind != "discard":
            raise ValueError("tsumogiri is valid only for discard")


@dataclass(frozen=True)
class RawRoundInput:
    round_id: str
    kyotaku: int
    scores: tuple[int, int, int, int]
    dora_indicators: tuple[int, ...]
    ura_indicators: tuple[int, ...]
    initial_hands: tuple[
        tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]
    ]
    actions: tuple[RawAction, ...]
    result: ResolvedRoundResult

    def __post_init__(self) -> None:
        if not _ROUND_ID.fullmatch(self.round_id):
            raise ValueError("round_id must match the raw roundId format")
        if self.kyotaku < 0:
            raise ValueError("kyotaku must be non-negative")
        if len(self.scores) != 4 or len(self.initial_hands) != 4:
            raise ValueError("scores and initial_hands must contain four players")
        if any(len(hand) != 13 for hand in self.initial_hands):
            raise ValueError("each initial hand must contain exactly 13 tiles")
        if not self.dora_indicators:
            raise ValueError("at least one dora indicator is required")
        for tiles in (*self.initial_hands, self.dora_indicators, self.ura_indicators):
            for tile in tiles:
                _tile_text(tile)
        if self.result.status == "needs_review":
            raise ValueError("needs_review result cannot be written to compatible raw")
        if self.result.result_type not in {"agari", "exhaustive_draw"}:
            raise ValueError("only a valid agari or exhaustive draw attempt is raw eligible")
        if self.result.score_delta is None:
            raise ValueError("raw-eligible result requires score_delta")


def _relative_seat(actor: int, target: int) -> int:
    if actor == target:
        raise ValueError("called meld target must differ from actor")
    return (actor - target) % 4


def _encode_open_meld(
    *,
    actor: int,
    target: int,
    marker: str,
    called_tile: int,
    consumed: tuple[int, ...],
) -> str:
    relative = _relative_seat(actor, target)
    called = _tile_text(called_tile)
    hand = [_tile_text(tile) for tile in consumed]
    if relative == 1:  # target is actor's preceding player
        return marker + called + "".join(hand)
    if relative == 2:
        return hand[0] + marker + called + "".join(hand[1:])
    if relative == 3:
        # For pon this is index 4.  Daiminkan permits index 4 or 6 in the
        # measured corpus; use index 4 as the canonical extension.
        return "".join(hand[:2]) + marker + called + "".join(hand[2:])
    raise ValueError("invalid relative seat")


def encode_call(action: RawAction) -> str:
    if action.kind not in {"chi", "pon", "daiminkan"}:
        raise ValueError("action is not an open call")
    if action.tile is None or action.target is None:
        raise ValueError("open call requires called tile and target")
    if action.kind == "chi":
        if action.actor != (action.target + 1) % 4:
            raise ValueError("chi target must be the preceding player")
        if len(action.consumed) != 2:
            raise ValueError("chi consumes two hand tiles")
        normalized = sorted(
            normalize_tile(tile) for tile in (action.tile, *action.consumed)
        )
        if not (
            normalized[0] < 40
            and normalized[0] // 10 == normalized[2] // 10
            and normalized == list(range(normalized[0], normalized[0] + 3))
        ):
            raise ValueError("chi tiles must form one suited sequence")
        return "c" + _tile_text(action.tile) + "".join(
            _tile_text(tile) for tile in action.consumed
        )
    expected = 2 if action.kind == "pon" else 3
    if len(action.consumed) != expected:
        raise ValueError(f"{action.kind} consumes {expected} hand tiles")
    normalized = normalize_tile(action.tile)
    if any(normalize_tile(tile) != normalized for tile in action.consumed):
        raise ValueError(f"{action.kind} tiles must be the same tile type")
    marker = "p" if action.kind == "pon" else "m"
    return _encode_open_meld(
        actor=action.actor,
        target=action.target,
        marker=marker,
        called_tile=action.tile,
        consumed=action.consumed,
    )


def encode_closed_kan(action: RawAction) -> str:
    if action.kind != "ankan" or action.tile is None:
        raise ValueError("action is not an ankan")
    codes = (action.tile, *action.consumed)
    if len(codes) != 4:
        raise ValueError("ankan requires four tile codes")
    if len({normalize_tile(tile) for tile in codes}) != 1:
        raise ValueError("ankan tiles must be the same tile type")
    text = [_tile_text(tile) for tile in codes]
    return "".join(text[:3]) + "a" + text[3]


def encode_added_kan(action: RawAction) -> str:
    if action.kind != "kakan" or action.tile is None or action.target is None:
        raise ValueError("kakan requires the added tile and original pon target")
    codes = (action.tile, *action.consumed)
    if len(codes) != 4:
        raise ValueError("kakan requires the added tile and three pon tile codes")
    if len({normalize_tile(tile) for tile in codes}) != 1:
        raise ValueError("kakan tiles must be the same tile type")
    relative = _relative_seat(action.actor, action.target)
    added = _tile_text(action.tile)
    pon = [_tile_text(tile) for tile in action.consumed]
    if relative == 1:
        return "k" + added + "".join(pon)
    if relative == 2:
        return pon[0] + "k" + added + "".join(pon[1:])
    if relative == 3:
        return "".join(pon[:2]) + "k" + added + "".join(pon[2:])
    raise ValueError("invalid relative seat")


def _absolute_round(round_id: str) -> tuple[int, int]:
    match = _ROUND_ID.fullmatch(round_id)
    assert match is not None
    wind, number, honba = (int(value) for value in match.groups())
    return (wind - 1) * 4 + (number - 1), honba


def encode_round_log(value: RawRoundInput) -> list[object]:
    absolute_round, honba = _absolute_round(value.round_id)
    tracker = TurnTracker(dealer=absolute_round % 4)
    draws: list[list[int | str]] = [[], [], [], []]
    discards: list[list[int | str]] = [[], [], [], []]
    pending_reach: set[int] = set()
    kan_count = 0
    for action in value.actions:
        try:
            tracker.apply(
                TurnAction(
                    kind=action.kind,
                    actor=action.actor,
                    tile=action.tile,
                    target=action.target,
                )
            )
        except IllegalTurnTransition as exc:
            raise ValueError(f"illegal raw action sequence: {exc}") from exc
        if action.kind == "draw":
            if action.tile is None:
                raise ValueError("draw requires tile")
            draws[action.actor].append(action.tile)
        elif action.kind == "discard":
            if action.tile is None:
                raise ValueError("discard requires tile")
            code: int | str = 60 if action.tsumogiri else action.tile
            if action.actor in pending_reach:
                code = f"r{code}"
                pending_reach.remove(action.actor)
            discards[action.actor].append(code)
        elif action.kind == "reach":
            if action.actor in pending_reach:
                raise ValueError("reach must be followed by exactly one discard")
            pending_reach.add(action.actor)
        elif action.kind in {"chi", "pon", "daiminkan"}:
            draws[action.actor].append(encode_call(action))
            kan_count += action.kind == "daiminkan"
        elif action.kind == "ankan":
            discards[action.actor].append(encode_closed_kan(action))
            kan_count += 1
        elif action.kind == "kakan":
            discards[action.actor].append(encode_added_kan(action))
            kan_count += 1
    if pending_reach:
        raise ValueError("reach declaration is missing its discard")
    if len(value.dora_indicators) != 1 + kan_count:
        raise ValueError("dora indicator count must equal one plus kan count")

    result = value.result
    assert result.score_delta is not None
    if result.result_type == "agari":
        if result.winner is None or result.target is None:
            raise ValueError("agari result requires winner and target")
        detail = result.detail_text or "詳細未確定"
        try:
            tracker.apply(
                TurnAction(
                    kind=(
                        "tsumo_agari"
                        if result.winner == result.target
                        else "ron_agari"
                    ),
                    actor=result.winner,
                    target=result.target,
                )
            )
        except IllegalTurnTransition as exc:
            raise ValueError(f"agari contradicts the final turn state: {exc}") from exc
        result_raw: list[object] = [
            "和了",
            list(result.score_delta),
            [result.winner, result.target, result.winner, detail],
        ]
    else:
        result_raw = ["流局", list(result.score_delta)]

    log: list[object] = [
        [absolute_round, honba, value.kyotaku],
        list(value.scores),
        list(value.dora_indicators),
        list(value.ura_indicators),
    ]
    for player in range(4):
        log.extend((list(value.initial_hands[player]), draws[player], discards[player]))
    log.append(result_raw)
    assert len(log) == 17
    return log


def encode_round_payload(
    value: RawRoundInput,
    *,
    title: str,
    round_name: str,
    player_names: tuple[str, str, str, str],
) -> str:
    payload = {
        "title": [title, round_name],
        "name": list(player_names),
        "rule": {"aka": 1},
        "log": [encode_round_log(value)],
    }
    return quote(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        safe="",
    )
