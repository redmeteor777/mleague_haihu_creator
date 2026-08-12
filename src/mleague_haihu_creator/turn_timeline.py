from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

from .reference_round_evaluation import decode_reference_round, reference_turns


PLAYER_BASES = (4, 7, 10, 13)


def _representative_time(group: Sequence[float]) -> float:
    if not group:
        raise ValueError("river state group must not be empty")
    return max(float(value) for value in group)


def _player_index(
    value: int | str, *, names: Sequence[str], field: str
) -> int:
    if isinstance(value, int):
        if value not in range(4):
            raise ValueError(f"{field} must be a player slot from 0 to 3")
        return value
    try:
        return list(names).index(value)
    except ValueError as exc:
        raise ValueError(f"unknown {field} player: {value}") from exc


def _call_events(
    artifacts: Sequence[Mapping[str, Any]], *, names: Sequence[str]
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for artifact in artifacts:
        for event in artifact.get("events", []):
            kind = str(event["kind"])
            if kind not in {"chi", "pon", "daiminkan"}:
                raise ValueError(f"unsupported open call kind: {kind}")
            target_discard = event["targetDiscard"]
            caller_discard = event["callerDiscard"]
            calls.append(
                {
                    "eventRef": str(event["eventRef"]),
                    "kind": kind,
                    "actor": _player_index(
                        event["actor"], names=names, field="call actor"
                    ),
                    "target": _player_index(
                        event["target"], names=names, field="call target"
                    ),
                    "targetDiscardAt": float(target_discard["actionObservedAt"]),
                    "callObservedAt": float(event["callExposure"]["observedAt"]),
                    "callerDiscardAt": float(caller_discard["actionObservedAt"]),
                    "calledTile": None,
                    "calledTileStatus": str(
                        event.get("calledTileStatus", "unclassified")
                    ),
                }
            )
    return sorted(calls, key=lambda value: value["callObservedAt"])


def _match_discard(
    discards: Sequence[Mapping[str, Any]],
    *,
    actor: int,
    timestamp: float,
    role: str,
    tolerance_seconds: float,
) -> int:
    candidates = [
        (abs(float(event["observedAt"]) - timestamp), index)
        for index, event in enumerate(discards)
        if int(event["actor"]) == actor
        and abs(float(event["observedAt"]) - timestamp) <= tolerance_seconds
    ]
    if not candidates:
        raise ValueError(
            f"{role} has no P{actor} discard within {tolerance_seconds}s"
        )
    candidates.sort()
    if len(candidates) > 1 and candidates[0][0] == candidates[1][0]:
        raise ValueError(f"{role} matched multiple discards equally")
    return candidates[0][1]


def build_turn_timeline(
    river_states: Mapping[str, Any],
    call_artifacts: Sequence[Mapping[str, Any]] = (),
    *,
    dealer: int,
    match_tolerance_seconds: float = 2.0,
) -> dict[str, Any]:
    """Build a tile-unknown turn sequence from frozen video-only artifacts.

    The output deliberately mirrors raw's per-player draws/calls and discards
    arrays, but stores structured unknown-tile tokens.  It is therefore an
    upstream reconstruction artifact, not yet a compatible raw payload.
    """
    if dealer not in range(4):
        raise ValueError("dealer must be a player slot from 0 to 3")
    source = river_states.get("source", {})
    if source.get("rawUsedForGeneration") is not False:
        raise ValueError("river artifact must explicitly forbid raw generation use")

    player_rows = sorted(
        river_states.get("players", []), key=lambda value: int(value["seatIndex"])
    )
    if [int(value["seatIndex"]) for value in player_rows] != [0, 1, 2, 3]:
        raise ValueError("river artifact must contain player slots 0 through 3")
    names = [str(value["player"]) for value in player_rows]

    call_input_metadata = []
    for artifact in call_artifacts:
        call_source = artifact.get("source")
        if not isinstance(call_source, Mapping):
            raise ValueError("call artifact must contain source metadata")
        if call_source.get("rawUsedForGeneration") is not False:
            raise ValueError(
                "call artifact must explicitly forbid raw generation use"
            )
        call_input_metadata.append(
            {
                "artifactType": artifact.get("artifactType"),
                "eventRefs": [
                    event.get("eventRef") for event in artifact.get("events", [])
                ],
                "rawUsedForGeneration": False,
                "evaluationFeedbackUsedToSelectReviewWindow": bool(
                    call_source.get(
                        "evaluationFeedbackUsedToSelectReviewWindow", False
                    )
                ),
                "productionAccuracyEligible": bool(
                    call_source.get("productionAccuracyEligible", True)
                ),
            }
        )

    discards: list[dict[str, Any]] = []
    terminal_groups: list[dict[str, Any]] = []
    for player in player_rows:
        actor = int(player["seatIndex"])
        terminal_keys = {
            tuple(float(item) for item in group)
            for group in player.get("terminalWithoutDiscardGroups", [])
        }
        for group in player.get("stateGroups", []):
            normalized_group = tuple(float(item) for item in group)
            item = {
                "actor": actor,
                "player": names[actor],
                "observedAt": _representative_time(normalized_group),
                "stateGroup": list(normalized_group),
                "evidence": player.get("evidence"),
            }
            if normalized_group in terminal_keys:
                terminal_groups.append(item)
            else:
                discards.append(item)
    discards.sort(key=lambda value: value["observedAt"])
    terminal_groups.sort(key=lambda value: value["observedAt"])
    if len(terminal_groups) != 1:
        raise ValueError("exactly one terminal-without-discard group is required")

    calls = _call_events(call_artifacts, names=names)
    call_by_caller_discard: dict[int, dict[str, Any]] = {}
    call_by_target_discard: dict[int, dict[str, Any]] = {}
    for call in calls:
        target_index = _match_discard(
            discards,
            actor=call["target"],
            timestamp=call["targetDiscardAt"],
            role=f'{call["eventRef"]} target',
            tolerance_seconds=match_tolerance_seconds,
        )
        caller_index = _match_discard(
            discards,
            actor=call["actor"],
            timestamp=call["callerDiscardAt"],
            role=f'{call["eventRef"]} caller',
            tolerance_seconds=match_tolerance_seconds,
        )
        if caller_index <= target_index:
            raise ValueError(f'{call["eventRef"]} caller discard is not later')
        if caller_index in call_by_caller_discard:
            raise ValueError("multiple calls matched one caller discard")
        if target_index in call_by_target_discard:
            raise ValueError("multiple calls matched one target discard")
        call_by_caller_discard[caller_index] = call
        call_by_target_discard[target_index] = call

    turns: list[dict[str, Any]] = []
    expected_actor = dealer
    rotation_verified = True
    per_player_actor_mismatch_count = [0, 0, 0, 0]
    for discard_index, discard in enumerate(discards):
        observed_actor = int(discard["actor"])
        actor = observed_actor
        call = call_by_caller_discard.get(discard_index)
        start_kind = call["kind"] if call else "draw"
        if observed_actor != expected_actor:
            rotation_verified = False
            per_player_actor_mismatch_count[observed_actor] += 1
        per_player_index = sum(
            int(turn["actor"]) == actor for turn in turns
        )
        start: dict[str, Any] = {
            "kind": start_kind,
            "tile": None,
            "tileStatus": "unclassified",
        }
        evidence_refs = [discard.get("evidence")]
        if call:
            start.update(
                {
                    "target": call["target"],
                    "observedAt": call["callObservedAt"],
                    "eventRef": call["eventRef"],
                }
            )
            evidence_refs.append(call["eventRef"])
        actor_signals: list[dict[str, Any]] = [
            {
                "kind": "reviewed_river_state_owner",
                "actor": observed_actor,
                "evidence": discard.get("evidence"),
                "automated": False,
            },
            {
                "kind": "turn_sequence_constraint",
                "expectedActor": expected_actor,
                "matched": actor == expected_actor,
                "automated": True,
            },
        ]
        if call:
            actor_signals.append(
                {
                    "kind": "reviewed_call_actor",
                    "actor": call["actor"],
                    "target": call["target"],
                    "eventRef": call["eventRef"],
                    "automated": False,
                }
            )
        turns.append(
            {
                "turnIndex": len(turns),
                "actor": actor,
                "player": names[actor],
                "playerTurnIndex": per_player_index,
                "verifiedAgainstOriginalRotation": rotation_verified,
                "actorResolution": {
                    "selected": actor,
                    "candidates": [actor],
                    "status": "inferred",
                    "completion": "補完あり",
                    "automated": True,
                    "inputReviewDependency": True,
                    "signals": actor_signals,
                },
                "start": start,
                "end": {
                    "kind": "discard",
                    "tile": None,
                    "tileStatus": "unclassified",
                    "observedAt": discard["observedAt"],
                    "stateGroup": discard["stateGroup"],
                },
                "evidenceRefs": [
                    value for value in evidence_refs if value is not None
                ],
                "status": "structure_confirmed_tiles_unclassified",
            }
        )
        called = call_by_target_discard.get(discard_index)
        expected_actor = (
            int(called["actor"]) if called else (actor + 1) % 4
        )

    terminal = terminal_groups[0]
    terminal_actor = int(terminal["actor"])
    if terminal_actor != expected_actor:
        rotation_verified = False
        per_player_actor_mismatch_count[terminal_actor] += 1
    terminal_player_index = sum(
        int(turn["actor"]) == terminal_actor for turn in turns
    )
    turns.append(
        {
            "turnIndex": len(turns),
            "actor": terminal_actor,
            "player": names[terminal_actor],
            "playerTurnIndex": terminal_player_index,
            "verifiedAgainstOriginalRotation": rotation_verified,
            "actorResolution": {
                "selected": terminal_actor,
                "candidates": [terminal_actor],
                "status": "inferred",
                "completion": "補完あり",
                "automated": True,
                "inputReviewDependency": True,
                "signals": [
                    {
                        "kind": "reviewed_terminal_result_owner",
                        "actor": terminal_actor,
                        "evidence": terminal.get("evidence"),
                        "automated": False,
                    },
                    {
                        "kind": "turn_sequence_constraint",
                        "expectedActor": expected_actor,
                        "matched": terminal_actor == expected_actor,
                        "automated": True,
                    },
                ],
            },
            "start": {
                "kind": "draw",
                "tile": None,
                "tileStatus": "unclassified",
            },
            "end": {
                "kind": "tsumo",
                "tile": None,
                "tileStatus": "unclassified",
                "observedAt": terminal["observedAt"],
                "stateGroup": terminal["stateGroup"],
            },
            "evidenceRefs": [terminal["evidence"]]
            if terminal.get("evidence")
            else [],
            "status": "structure_confirmed_tiles_unclassified",
        }
    )

    players = []
    for actor, name in enumerate(names):
        owned = [turn for turn in turns if int(turn["actor"]) == actor]
        players.append(
            {
                "seatIndex": actor,
                "player": name,
                "drawsAndCalls": [
                    {
                        "kind": turn["start"]["kind"],
                        "tile": None,
                        **(
                            {"target": turn["start"]["target"]}
                            if "target" in turn["start"]
                            else {}
                        ),
                    }
                    for turn in owned
                ],
                "discardsAndDeclarations": [
                    {"kind": "discard", "tile": None}
                    for turn in owned
                    if turn["end"]["kind"] == "discard"
                ],
            }
        )

    return {
        "schemaVersion": "1.0",
        "artifactType": "tile_unknown_turn_timeline",
        "roundId": river_states["roundId"],
        "source": {
            **source,
            "rawUsedForGeneration": False,
            "inputArtifactType": river_states.get("artifactType"),
            "evaluationFeedbackUsedToSelectReviewWindow": any(
                value["evaluationFeedbackUsedToSelectReviewWindow"]
                for value in call_input_metadata
            ),
            "productionAccuracyEligible": all(
                value["productionAccuracyEligible"]
                for value in call_input_metadata
            ),
        },
        "inputArtifacts": {
            "riverStates": river_states.get("artifactType"),
            "callEvidence": call_input_metadata,
        },
        "outputContract": {
            "rawCompatible": False,
            "reason": "tile values are intentionally unknown",
            "projection": (
                "players[*].drawsAndCalls and discardsAndDeclarations map "
                "one-to-one to raw player-local arrays"
            ),
        },
        "dealer": dealer,
        "players": players,
        "turns": turns,
        "summary": {
            "turnCount": len(turns),
            "discardCount": len(discards),
            "callCount": len(calls),
            "terminalKind": "tsumo",
            "perPlayerTurnCount": [
                len(value["drawsAndCalls"]) for value in players
            ],
            "perPlayerDiscardCount": [
                len(value["discardsAndDeclarations"]) for value in players
            ],
            "perPlayerActorMismatchCount": per_player_actor_mismatch_count,
            "unverifiedRotationTurnCount": sum(
                not bool(turn["verifiedAgainstOriginalRotation"])
                for turn in turns
            ),
            "countInvariantValid": len(turns) == len(discards) + 1,
            "automaticallyResolvedActorCount": sum(
                bool(turn["actorResolution"]["automated"]) for turn in turns
            ),
            "fullyAutomaticActorCount": sum(
                bool(turn["actorResolution"]["automated"])
                and not bool(
                    turn["actorResolution"].get("inputReviewDependency", False)
                )
                for turn in turns
            ),
            "actorResolutionWithReviewedInputCount": sum(
                bool(
                    turn["actorResolution"].get("inputReviewDependency", False)
                )
                for turn in turns
            ),
        },
        "status": "frozen_video_only_structure",
    }


def _reference_call_kind(value: Any) -> str:
    if isinstance(value, int):
        return "draw"
    if not isinstance(value, str):
        raise ValueError(f"unsupported raw start token: {value!r}")
    if value.startswith("c"):
        return "chi"
    if "p" in value:
        return "pon"
    if "m" in value:
        return "daiminkan"
    raise ValueError(f"unsupported raw call token: {value}")


def compare_turn_timeline_with_reference(
    timeline: Mapping[str, Any], reference_game: Mapping[str, Any]
) -> dict[str, Any]:
    """Compare only turn structure after the video-only artifact is frozen."""
    if timeline.get("status") != "frozen_video_only_structure":
        raise ValueError("turn timeline must be frozen before reference comparison")
    round_id = timeline["roundId"]
    try:
        round_value = next(
            value for value in reference_game["rounds"]
            if value["roundId"] == round_id
        )
    except StopIteration as exc:
        raise ValueError(f"reference has no round {round_id}") from exc
    log = decode_reference_round(round_value)
    reference = reference_turns(log, dealer=int(timeline["dealer"]))
    raw_result = log[16]
    is_tsumo = (
        raw_result[0] == "和了"
        and int(raw_result[2][0]) == int(raw_result[2][1])
    )

    expected_rows = []
    for index, turn in enumerate(reference):
        end_kind = (
            "tsumo"
            if index == len(reference) - 1
            and turn["discard"] is None
            and is_tsumo
            else "discard"
        )
        expected_rows.append(
            {
                "turnIndex": index,
                "actor": int(turn["actor"]),
                "startKind": _reference_call_kind(turn["rawAction"]),
                "endKind": end_kind,
            }
        )
    actual_rows = [
        {
            "turnIndex": int(turn["turnIndex"]),
            "actor": int(turn["actor"]),
            "startKind": turn["start"]["kind"],
            "endKind": turn["end"]["kind"],
        }
        for turn in timeline["turns"]
    ]
    row_count = max(len(actual_rows), len(expected_rows))
    rows = []
    exact_count = 0
    for index in range(row_count):
        actual = actual_rows[index] if index < len(actual_rows) else None
        expected = expected_rows[index] if index < len(expected_rows) else None
        exact = actual == expected
        exact_count += exact
        rows.append(
            {
                "turnIndex": index,
                "video": actual,
                "reference": expected,
                "exact": exact,
            }
        )

    reference_turn_counts = [len(log[base + 1]) for base in PLAYER_BASES]
    reference_discard_counts = [len(log[base + 2]) for base in PLAYER_BASES]
    video_turn_counts = timeline["summary"]["perPlayerTurnCount"]
    video_discard_counts = timeline["summary"]["perPlayerDiscardCount"]
    exact = actual_rows == expected_rows
    return {
        "schemaVersion": "1.0",
        "artifactType": "turn_timeline_reference_evaluation",
        "roundId": round_id,
        "referenceGameId": reference_game.get("gameId"),
        "comparisonPolicy": {
            "referenceUsage": "post-freeze evaluation only",
            "generationInputEligible": False,
            "productionAccuracyEligible": bool(
                timeline.get("source", {}).get(
                    "productionAccuracyEligible", False
                )
            ),
            "ignoredFields": [
                "initial hands",
                "tile identities",
                "reach declarations",
                "scores",
                "dora",
                "result points",
            ],
        },
        "videoStructure": {
            "turnCount": len(actual_rows),
            "discardCount": timeline["summary"]["discardCount"],
            "perPlayerTurnCount": video_turn_counts,
            "perPlayerDiscardCount": video_discard_counts,
        },
        "referenceStructure": {
            "turnCount": len(expected_rows),
            "discardCount": sum(reference_discard_counts),
            "perPlayerTurnCount": reference_turn_counts,
            "perPlayerDiscardCount": reference_discard_counts,
        },
        "comparison": {
            "turnCountExact": len(actual_rows) == len(expected_rows),
            "perPlayerTurnCountExact": video_turn_counts == reference_turn_counts,
            "perPlayerDiscardCountExact": (
                video_discard_counts == reference_discard_counts
            ),
            "chronologicalActorStartEndExactCount": exact_count,
            "chronologicalActorStartEndTotal": row_count,
            "chronologicalActorStartEndExact": exact,
            "rows": rows,
        },
        "status": "exact_structure_match" if exact else "structure_mismatch",
    }


def attach_turn_observations(
    timeline: Mapping[str, Any],
    observation_artifacts: Sequence[Mapping[str, Any]],
    bindings: Mapping[str, Any],
) -> dict[str, Any]:
    """Attach tile candidates to explicit turn roles without time guessing."""
    if timeline.get("artifactType") != "tile_unknown_turn_timeline":
        raise ValueError("input must be a tile_unknown_turn_timeline")
    if bindings.get("roundId") != timeline.get("roundId"):
        raise ValueError("binding roundId does not match timeline")
    binding_source = bindings.get("source", {})
    if binding_source.get("rawUsedForGeneration") is not False:
        raise ValueError("bindings must explicitly forbid raw generation use")

    events: dict[str, tuple[Mapping[str, Any], Mapping[str, Any]]] = {}
    input_metadata = []
    for artifact in observation_artifacts:
        if artifact.get("referenceRawUsed") is not False:
            raise ValueError(
                "observation artifact must explicitly set referenceRawUsed=false"
            )
        if artifact.get("productionInputEligible") is not True:
            raise ValueError("observation artifact is not production-input eligible")
        artifact_type = str(artifact.get("artifactType", "unknown"))
        event_ids = []
        for event in artifact.get("events", []):
            event_id = str(event["eventId"])
            if event_id in events:
                raise ValueError(f"duplicate observation eventId: {event_id}")
            events[event_id] = (artifact, event)
            event_ids.append(event_id)
        input_metadata.append(
            {"artifactType": artifact_type, "eventIds": event_ids}
        )

    result = deepcopy(dict(timeline))
    result["artifactType"] = "turn_timeline_with_tile_candidates"
    result.setdefault("inputArtifacts", {})["tileObservations"] = input_metadata
    bound_ids: set[str] = set()
    for binding in bindings.get("bindings", []):
        event_id = str(binding["eventId"])
        if event_id in bound_ids:
            raise ValueError(f"event is bound more than once: {event_id}")
        bound_ids.add(event_id)
        if event_id not in events:
            raise ValueError(f"binding references unknown event: {event_id}")
        turn_index = int(binding["turnIndex"])
        if turn_index not in range(len(result["turns"])):
            raise ValueError(f"turnIndex is out of range: {turn_index}")
        role = str(binding["role"])
        if role not in {"start", "end"}:
            raise ValueError("binding role must be start or end")
        _artifact, event = events[event_id]
        event_type = str(event["type"])
        turn_role = result["turns"][turn_index][role]
        expected = str(turn_role["kind"])
        compatible = (
            event_type == expected
            or (role == "start" and event_type == "draw" and expected == "draw")
        )
        if not compatible:
            raise ValueError(
                f"{event_id} type {event_type} contradicts "
                f"turn {turn_index} {role} kind {expected}"
            )
        candidates = [
            {
                "tile": int(candidate["tileCode"]),
                "score": float(candidate["score"]),
                **(
                    {"quarterTurns": int(candidate["quarterTurns"])}
                    if "quarterTurns" in candidate
                    else {}
                ),
            }
            for candidate in event.get("tileCandidates", [])
        ]
        verification = deepcopy(event.get("verification", {}))
        status = str(verification.get("status", "needs_review"))
        turn_role["tileCandidates"] = candidates
        turn_role["tileObservation"] = {
            "eventId": event_id,
            "timestampRange": list(event.get("timestampRange", [])),
            "verification": verification,
        }
        if status == "confirmed" and candidates:
            turn_role["tile"] = candidates[0]["tile"]
            turn_role["tileStatus"] = "confirmed"
        else:
            turn_role["tile"] = None
            turn_role["tileStatus"] = status

    unbound = sorted(set(events) - bound_ids)
    if unbound:
        raise ValueError(f"observation events have no explicit binding: {unbound}")
    roles = [
        turn[role]
        for turn in result["turns"]
        for role in ("start", "end")
    ]
    candidate_roles = sum(bool(role.get("tileCandidates")) for role in roles)
    confirmed_roles = sum(role.get("tileStatus") == "confirmed" for role in roles)
    result["summary"]["tileCandidateRoleCount"] = candidate_roles
    result["summary"]["confirmedTileRoleCount"] = confirmed_roles
    result["summary"]["unclassifiedTileRoleCount"] = (
        len(roles) - confirmed_roles
    )
    result["outputContract"]["rawCompatible"] = False
    result["outputContract"]["reason"] = (
        "not all initial hands, draw/call tiles, and discard tiles are confirmed"
    )
    result["status"] = "tile_candidates_attached"
    return result


def load_json(path: str | Path) -> dict[str, Any]:
    import json

    with Path(path).open(encoding="utf-8-sig") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value
