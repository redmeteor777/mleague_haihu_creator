from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Literal, Mapping

from .turn_tracking import IllegalTurnTransition, TurnAction, TurnTracker


Severity = Literal["error", "warning"]
_VALID_TILES = frozenset(
    [*range(11, 20), *range(21, 30), *range(31, 40), *range(41, 48), 51, 52, 53]
)
_VALID_ACTIONS = frozenset(
    {"draw", "discard", "chi", "pon", "daiminkan", "ankan", "kakan", "reach"}
)


def _normalize(tile: int) -> int:
    return {51: 15, 52: 25, 53: 35}.get(tile, tile)


@dataclass(frozen=True)
class ValidationIssue:
    severity: Severity
    code: str
    target_ref: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {
            "severity": self.severity,
            "code": self.code,
            "targetRef": self.target_ref,
            "message": self.message,
        }


def _round_key(round_id: str) -> tuple[int, int, int]:
    try:
        base, honba = round_id.rsplit("-", 1)
        wind, number = base.split("z", 1)
        value = int(wind), int(number), int(honba)
    except (ValueError, AttributeError) as exc:
        raise ValueError(f"invalid roundId: {round_id}") from exc
    if value[0] not in range(1, 5) or value[1] not in range(1, 5) or value[2] < 0:
        raise ValueError(f"invalid roundId: {round_id}")
    return value


def _issue(code: str, target: str, message: str, *, warning: bool = False) -> ValidationIssue:
    return ValidationIssue("warning" if warning else "error", code, target, message)


def validate_round(round_value: Mapping[str, Any]) -> tuple[ValidationIssue, ...]:
    round_id = str(round_value["roundId"])
    issues: list[ValidationIssue] = []
    if round_value.get("status") == "needs_review":
        issues.append(
            _issue(
                "round_needs_review",
                round_id,
                "round reconstruction still contains unresolved review items",
            )
        )
    hands_raw = round_value.get("initialHands")
    if not isinstance(hands_raw, list) or len(hands_raw) != 4:
        return tuple(
            issues
            + [_issue("missing_initial_hands", round_id, "four initial hands are required")]
        )
    hands: list[Counter[int]] = []
    physical = Counter()
    for player, hand_raw in enumerate(hands_raw):
        if not isinstance(hand_raw, list) or len(hand_raw) != 13:
            issues.append(
                _issue(
                    "invalid_initial_hand_size",
                    f"{round_id}.P{player}.initialHand",
                    "initial hand must contain exactly 13 tiles",
                )
            )
            hand_raw = hand_raw if isinstance(hand_raw, list) else []
        hand = Counter(int(tile) for tile in hand_raw)
        hands.append(hand)
        for tile in hand.elements():
            if tile not in _VALID_TILES:
                issues.append(
                    _issue(
                        "invalid_tile_code",
                        f"{round_id}.P{player}.initialHand",
                        f"unsupported tile code: {tile}",
                    )
                )
            physical[_normalize(tile)] += 1
    for tile, count in physical.items():
        if count > 4:
            issues.append(
                _issue(
                    "physical_tile_count_exceeded",
                    round_id,
                    f"tile type {tile} appears {count} times in initial hands",
                )
            )

    wind, number, _ = _round_key(round_id)
    dealer = ((wind - 1) * 4 + number - 1) % 4
    tracker = TurnTracker(dealer=dealer)
    open_pons: list[list[tuple[int, int, tuple[int, ...]]]] = [[], [], [], []]
    pending_reach_actor: int | None = None
    events = round_value.get("events", [])
    expected_sequence = 0
    for event in events:
        target = f"{round_id}.events[{expected_sequence}]"
        if int(event.get("sequence", -1)) != expected_sequence:
            issues.append(
                _issue(
                    "non_contiguous_event_sequence",
                    target,
                    f"expected sequence {expected_sequence}",
                )
            )
        expected_sequence += 1
        kind = str(event.get("type"))
        if event.get("status") == "needs_review":
            issues.append(
                _issue(
                    "event_needs_review",
                    target,
                    "event still requires review",
                )
            )
        actor = int(event.get("actor", -1))
        tile = event.get("tile")
        tile = int(tile) if tile is not None else None
        call_target = event.get("target")
        call_target = int(call_target) if call_target is not None else None
        if kind not in _VALID_ACTIONS:
            issues.append(_issue("unsupported_event_type", target, f"unsupported event type: {kind}"))
            continue
        if pending_reach_actor is not None:
            if kind != "discard" or actor != pending_reach_actor:
                issues.append(
                    _issue(
                        "reach_not_followed_by_discard",
                        target,
                        f"reach by P{pending_reach_actor} must be followed by that player's discard",
                    )
                )
                pending_reach_actor = None
        try:
            tracker.apply(
                TurnAction(
                    kind=kind,  # type: ignore[arg-type]
                    actor=actor,
                    tile=tile,
                    target=call_target,
                )
            )
        except (IllegalTurnTransition, ValueError) as exc:
            issues.append(_issue("illegal_turn_transition", target, str(exc)))
            continue
        if tile is not None and tile not in _VALID_TILES:
            issues.append(_issue("invalid_tile_code", target, f"unsupported tile code: {tile}"))
            continue
        if kind == "draw" and tile is not None:
            hands[actor][tile] += 1
            physical[_normalize(tile)] += 1
            if physical[_normalize(tile)] > 4:
                issues.append(
                    _issue(
                        "physical_tile_count_exceeded",
                        target,
                        f"tile type {_normalize(tile)} exceeds four physical copies",
                    )
                )
        elif kind == "discard" and tile is not None:
            if hands[actor][tile] <= 0:
                issues.append(
                    _issue(
                        "discard_not_in_hand",
                        target,
                        f"P{actor} does not hold tile {tile}",
                    )
                )
            else:
                hands[actor][tile] -= 1
        elif kind in {"chi", "pon", "daiminkan"}:
            consumed = tuple(int(value) for value in event.get("consumed", []))
            expected = {"chi": 2, "pon": 2, "daiminkan": 3}[kind]
            if len(consumed) != expected:
                issues.append(
                    _issue(
                        "invalid_meld_consumed_count",
                        target,
                        f"{kind} must consume {expected} hand tiles",
                    )
                )
            for consumed_tile in consumed:
                if hands[actor][consumed_tile] <= 0:
                    issues.append(
                        _issue(
                            "meld_tile_not_in_hand",
                            target,
                            f"P{actor} does not hold consumed tile {consumed_tile}",
                        )
                    )
                else:
                    hands[actor][consumed_tile] -= 1
            if tile is not None and len(consumed) == expected:
                normalized = [_normalize(value) for value in (tile, *consumed)]
                if kind == "chi":
                    ordered = sorted(normalized)
                    legal = (
                        ordered[0] < 40
                        and ordered[0] // 10 == ordered[2] // 10
                        and ordered == list(range(ordered[0], ordered[0] + 3))
                    )
                    if not legal:
                        issues.append(
                            _issue(
                                "invalid_chi_tiles",
                                target,
                                "chi tiles must form one suited sequence",
                            )
                        )
                elif len(set(normalized)) != 1:
                    issues.append(
                        _issue(
                            "invalid_meld_tiles",
                            target,
                            f"{kind} tiles must be the same tile type",
                        )
                    )
                elif kind == "pon" and call_target is not None:
                    open_pons[actor].append(
                        (_normalize(tile), call_target, (tile, *consumed))
                    )
        elif kind == "ankan":
            consumed = tuple(int(value) for value in event.get("consumed", []))
            codes = (tile, *consumed) if tile is not None else consumed
            if len(codes) != 4:
                issues.append(
                    _issue(
                        "invalid_ankan_consumed_count",
                        target,
                        "ankan must identify all four tile codes",
                    )
                )
            elif len({_normalize(value) for value in codes}) != 1:
                issues.append(
                    _issue(
                        "invalid_ankan_tiles",
                        target,
                        "ankan tiles must be the same tile type",
                    )
                )
            for consumed_tile in codes:
                if hands[actor][consumed_tile] <= 0:
                    issues.append(
                        _issue(
                            "ankan_tile_not_in_hand",
                            target,
                            f"P{actor} does not hold ankan tile {consumed_tile}",
                        )
                    )
                else:
                    hands[actor][consumed_tile] -= 1
        elif kind == "kakan":
            consumed = tuple(int(value) for value in event.get("consumed", []))
            codes = (tile, *consumed) if tile is not None else consumed
            if tile is None or len(codes) != 4:
                issues.append(
                    _issue(
                        "invalid_kakan_consumed_count",
                        target,
                        "kakan must identify the added tile and original pon",
                    )
                )
            elif len({_normalize(value) for value in codes}) != 1:
                issues.append(
                    _issue(
                        "invalid_kakan_tiles",
                        target,
                        "kakan tiles must be the same tile type",
                    )
                )
            else:
                matching = next(
                    (
                        index
                        for index, (pon_tile, pon_target, pon_codes) in enumerate(open_pons[actor])
                        if pon_tile == _normalize(tile)
                        and pon_target == call_target
                        and Counter(_normalize(value) for value in pon_codes)
                        == Counter(_normalize(value) for value in consumed)
                    ),
                    None,
                )
                if matching is None:
                    issues.append(
                        _issue(
                            "kakan_without_matching_pon",
                            target,
                            "kakan requires a matching earlier pon by the same player",
                        )
                    )
                else:
                    open_pons[actor].pop(matching)
                if hands[actor][tile] <= 0:
                    issues.append(
                        _issue(
                            "kakan_tile_not_in_hand",
                            target,
                            f"P{actor} does not hold added kan tile {tile}",
                        )
                    )
                else:
                    hands[actor][tile] -= 1
        elif kind == "reach":
            pending_reach_actor = actor

        if kind == "discard" and pending_reach_actor == actor:
            pending_reach_actor = None

    if pending_reach_actor is not None:
        issues.append(
            _issue(
                "reach_missing_discard",
                round_id,
                f"reach by P{pending_reach_actor} has no following discard",
            )
        )

    result = round_value.get("result")
    if not isinstance(result, Mapping) or result.get("resultType") not in {
        "agari",
        "exhaustive_draw",
    }:
        issues.append(_issue("missing_valid_round_result", round_id, "agari or exhaustive draw is required"))
    else:
        delta = result.get("scoreDelta")
        if not isinstance(delta, list) or len(delta) != 4:
            issues.append(_issue("invalid_score_delta", round_id, "scoreDelta must contain four values"))
        if result["resultType"] == "agari":
            winner = result.get("winner")
            target_player = result.get("target")
            if winner not in range(4) or target_player not in range(4):
                issues.append(_issue("invalid_agari_players", round_id, "winner and target must be player slots"))
            elif winner != target_player and tracker.last_discard_actor != target_player:
                issues.append(
                    _issue(
                        "ron_target_not_last_discarder",
                        round_id,
                        "ron target does not match the final discarder",
                    )
                )
    return tuple(issues)


def validate_reconstructed(value: Mapping[str, Any]) -> dict[str, Any]:
    issues: list[ValidationIssue] = []
    rounds = value.get("rounds", [])
    round_ids = [str(round_value["roundId"]) for round_value in rounds]
    try:
        keys = [_round_key(round_id) for round_id in round_ids]
        if keys != sorted(keys):
            issues.append(_issue("round_order_invalid", "rounds", "rounds are not in numeric order"))
    except ValueError as exc:
        issues.append(_issue("invalid_round_id", "rounds", str(exc)))
    if len(round_ids) != len(set(round_ids)):
        issues.append(_issue("duplicate_round_id", "rounds", "roundId values must be unique"))
    for round_value in rounds:
        issues.extend(validate_round(round_value))
    errors = [issue for issue in issues if issue.severity == "error"]
    warnings = [issue for issue in issues if issue.severity == "warning"]
    return {
        "schemaVersion": 1,
        "artifactType": "reconstruction_validation",
        "gameId": value.get("gameId"),
        "valid": not errors,
        "rawEligible": not errors,
        "summary": {
            "roundCount": len(rounds),
            "errorCount": len(errors),
            "warningCount": len(warnings),
        },
        "issues": [issue.to_dict() for issue in issues],
    }
