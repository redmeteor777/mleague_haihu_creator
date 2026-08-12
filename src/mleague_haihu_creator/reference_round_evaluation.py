from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Any
from urllib.parse import unquote
import json
import re


PLAYER_BASES = (4, 7, 10, 13)


def decode_reference_round(round_value: Mapping[str, Any]) -> list[Any]:
    """Decode one mleague_analyzer compatible round payload."""
    payload = round_value.get("payload")
    if not isinstance(payload, str):
        raise ValueError("reference round has no encoded payload")
    decoded = json.loads(unquote(payload))
    logs = decoded.get("log")
    if not isinstance(logs, list) or len(logs) != 1 or len(logs[0]) != 17:
        raise ValueError("reference payload must contain one 17-field log")
    return logs[0]


def normalize_tile(tile: int) -> int:
    return {51: 15, 52: 25, 53: 35}.get(tile, tile)


def _observed_face_count(event: Mapping[str, Any]) -> int | None:
    """Return only the schema-v2 image observation count.

    ``visibleTileCount`` in schema v1 was selected by a monotone logical-count
    path and is intentionally not accepted here.  Reusing it would make the
    removed count-to-call inference look like an image measurement.
    """
    value = event.get("observedFaceCount")
    return None if value is None else int(value)


def call_count_by_player(log: Sequence[Any]) -> list[int]:
    return [
        sum(isinstance(value, str) for value in log[base + 1])
        for base in PLAYER_BASES
    ]


def _remove_tile(hand: list[int], tile: int) -> None:
    if tile in hand:
        hand.remove(tile)
        return
    normalized = normalize_tile(tile)
    for index, value in enumerate(hand):
        if normalize_tile(value) == normalized:
            hand.pop(index)
            return
    raise ValueError(f"tile {tile} is not present in concealed hand {hand}")


def _call_consumed_tiles(value: str) -> list[int]:
    if "p" in value:
        own, _called = value.split("p", 1)
        return [int(code) for code in re.findall(r"\d{2}", own)]
    if value.startswith("c"):
        codes = [int(code) for code in re.findall(r"\d{2}", value)]
        return codes[1:]
    raise ValueError(f"unsupported call encoding: {value}")


def _called_tile(value: str) -> int:
    if "p" in value:
        _own, called = value.split("p", 1)
        codes = re.findall(r"\d{2}", called)
        if codes:
            return int(codes[0])
    if value.startswith("c"):
        codes = re.findall(r"\d{2}", value)
        if codes:
            return int(codes[0])
    raise ValueError(f"unsupported call encoding: {value}")


def reference_turns(log: Sequence[Any], *, dealer: int = 0) -> list[dict[str, Any]]:
    """Interleave player-local raw arrays into chronological draw/call turns."""
    hands = [list(log[base]) for base in PLAYER_BASES]
    draws = [list(log[base + 1]) for base in PLAYER_BASES]
    discards = [list(log[base + 2]) for base in PLAYER_BASES]
    indexes = [0, 0, 0, 0]
    actor = dealer
    turns: list[dict[str, Any]] = []
    maximum = sum(len(value) for value in draws)
    while len(turns) < maximum:
        index = indexes[actor]
        if index >= len(draws[actor]):
            raise ValueError(f"P{actor} has no remaining raw action")
        action = draws[actor][index]
        before = tuple(sorted(map(normalize_tile, hands[actor])))
        last_draw: int | None = None
        if isinstance(action, int):
            hands[actor].append(action)
            last_draw = action
            kind = "draw"
            called_tile = None
        elif isinstance(action, str):
            for tile in _call_consumed_tiles(action):
                _remove_tile(hands[actor], tile)
            kind = "call"
            called_tile = _called_tile(action)
        else:
            raise ValueError(f"unsupported raw action: {action!r}")
        active = tuple(sorted(map(normalize_tile, hands[actor])))
        discard: int | None = None
        if index < len(discards[actor]):
            value = discards[actor][index]
            if isinstance(value, int):
                discard = last_draw if value == 60 else value
                if discard is None:
                    raise ValueError("tsumogiri marker appeared after a call")
                _remove_tile(hands[actor], discard)
        after = tuple(sorted(map(normalize_tile, hands[actor])))
        turns.append(
            {
                "turnIndex": len(turns),
                "actor": actor,
                "kind": kind,
                "rawAction": action,
                "calledTile": normalize_tile(called_tile) if called_tile else None,
                "discard": normalize_tile(discard) if discard else None,
                "before": before,
                "active": active,
                "after": after,
            }
        )
        indexes[actor] += 1
        if discard is None:
            break
        callers = []
        for player in range(4):
            if player == actor or indexes[player] >= len(draws[player]):
                continue
            pending = draws[player][indexes[player]]
            if isinstance(pending, str) and normalize_tile(_called_tile(pending)) == normalize_tile(discard):
                callers.append(player)
        if len(callers) > 1:
            raise ValueError("multiple raw calls matched one discard")
        actor = callers[0] if callers else (actor + 1) % 4
    if len(turns) != maximum:
        raise ValueError(f"reconstructed {len(turns)} of {maximum} raw turns")
    return turns


def reference_actor_sequences(
    log: Sequence[Any], *, dealer: int = 0, maximum_solutions: int = 8
) -> list[list[int]]:
    """Search chronological actor sequences without greedily placing calls.

    A pending pon/chii tile may match an earlier discard of the same tile.
    Greedily taking the first match moves the call too early.  This actor-only
    diagnostic explores both normal succession and every matching pending
    call, retaining only paths that consume all four player-local action
    arrays.
    """

    draws = tuple(tuple(log[base + 1]) for base in PLAYER_BASES)
    discards = tuple(tuple(log[base + 2]) for base in PLAYER_BASES)
    total_actions = sum(len(value) for value in draws)

    @lru_cache(maxsize=None)
    def search(
        indexes: tuple[int, int, int, int], actor: int, entered_by_call: bool
    ) -> tuple[tuple[int, ...], ...]:
        consumed = sum(indexes)
        if consumed == total_actions:
            return ((),)
        index = indexes[actor]
        if index >= len(draws[actor]):
            return ()
        action = draws[actor][index]
        if isinstance(action, str) != entered_by_call:
            return ()
        next_indexes = list(indexes)
        next_indexes[actor] += 1
        next_state = tuple(next_indexes)
        if index >= len(discards[actor]):
            return ((actor,),) if sum(next_state) == total_actions else ()

        discard_value = discards[actor][index]
        if not isinstance(discard_value, int):
            # Riichi markers are strings in the discard array but still carry
            # the discarded tile code after the prefix.
            codes = re.findall(r"\d{2}", str(discard_value))
            if not codes:
                return ()
            discarded_tile = int(codes[-1])
        elif discard_value == 60:
            if not isinstance(action, int):
                return ()
            discarded_tile = action
        else:
            discarded_tile = discard_value

        next_actors = [((actor + 1) % 4, False)]
        for player in range(4):
            if player == actor or next_indexes[player] >= len(draws[player]):
                continue
            pending = draws[player][next_indexes[player]]
            if (
                isinstance(pending, str)
                and normalize_tile(_called_tile(pending))
                == normalize_tile(discarded_tile)
            ):
                next_actors.append((player, True))

        solutions: list[tuple[int, ...]] = []
        for next_actor, next_entered_by_call in dict.fromkeys(next_actors):
            for suffix in search(
                next_state, next_actor, next_entered_by_call
            ):
                solutions.append((actor, *suffix))
                if len(solutions) >= maximum_solutions:
                    return tuple(solutions)
        return tuple(solutions)

    return [list(value) for value in search((0, 0, 0, 0), dealer, False)]


def align_actor_sequences(
    video_actors: Sequence[int], reference_actors: Sequence[int]
) -> list[tuple[int | None, int | None]]:
    """Needleman-Wunsch alignment of observed and reference turn owners."""
    left, right = len(video_actors), len(reference_actors)
    costs = [[0] * (right + 1) for _ in range(left + 1)]
    parents: list[list[str | None]] = [[None] * (right + 1) for _ in range(left + 1)]
    for i in range(1, left + 1):
        costs[i][0], parents[i][0] = i, "video"
    for j in range(1, right + 1):
        costs[0][j], parents[0][j] = j, "reference"
    for i in range(1, left + 1):
        for j in range(1, right + 1):
            options = (
                # Two explicit gaps are preferable to claiming that a close-up
                # of one player is a turn by another player.
                (costs[i - 1][j - 1] + (0 if video_actors[i - 1] == reference_actors[j - 1] else 3), "pair"),
                (costs[i - 1][j] + 1, "video"),
                (costs[i][j - 1] + 1, "reference"),
            )
            costs[i][j], parents[i][j] = min(options, key=lambda value: value[0])
    aligned: list[tuple[int | None, int | None]] = []
    i, j = left, right
    while i or j:
        parent = parents[i][j]
        if parent == "pair":
            aligned.append((i - 1, j - 1)); i -= 1; j -= 1
        elif parent == "video":
            aligned.append((i - 1, None)); i -= 1
        else:
            aligned.append((None, j - 1)); j -= 1
    return list(reversed(aligned))


def concealed_hand_states(log: Sequence[Any], player: int) -> list[tuple[int, ...]]:
    """Return legal concealed multisets visible before/after this player's actions.

    This evaluator currently supports the chi/pon encodings used by the East-1
    reference fixture. Kan encodings are intentionally rejected instead of being
    guessed; kan evaluation has its own visual evidence path.
    """
    base = PLAYER_BASES[player]
    hand = list(log[base])
    draws = list(log[base + 1])
    discards = list(log[base + 2])
    states: list[tuple[int, ...]] = [tuple(sorted(map(normalize_tile, hand)))]
    last_draw: int | None = None
    for index, draw in enumerate(draws):
        if isinstance(draw, int):
            hand.append(draw)
            last_draw = draw
        elif isinstance(draw, str):
            for tile in _call_consumed_tiles(draw):
                _remove_tile(hand, tile)
            last_draw = None
        else:
            raise ValueError(f"unsupported draw/call value: {draw!r}")
        states.append(tuple(sorted(map(normalize_tile, hand))))

        if index >= len(discards):
            continue
        discard = discards[index]
        if not isinstance(discard, int):
            # Reach declarations and other strings do not themselves remove a tile.
            continue
        if discard == 60:
            if last_draw is None:
                raise ValueError("tsumogiri marker appeared without a preceding draw")
            _remove_tile(hand, last_draw)
        else:
            _remove_tile(hand, discard)
        states.append(tuple(sorted(map(normalize_tile, hand))))
        last_draw = None
    return states


def _result_summary(log: Sequence[Any]) -> dict[str, Any]:
    result = log[16]
    value: dict[str, Any] = {"kind": result[0] if result else None, "raw": result}
    if result and result[0] == "和了" and len(result) >= 3:
        value["scoreDelta"] = result[1]
        detail = result[2]
        if isinstance(detail, list) and len(detail) >= 3:
            value["winner"] = detail[0]
            value["from"] = detail[1]
    return value


def evaluate_east1_artifacts(
    *,
    reference: Mapping[str, Any],
    observations: Mapping[str, Any],
    grouped_events: Mapping[str, Any],
    visible_paths: Mapping[str, Any],
    river: Mapping[str, Any],
    class_to_player: Mapping[str, int],
    nameplate_classes: Mapping[str, Any],
) -> dict[str, Any]:
    reference_round = next(
        value for value in reference["rounds"] if value.get("roundId") == "1z1-0"
    )
    log = decode_reference_round(reference_round)
    raw_calls = call_count_by_player(log)
    raw_turns = reference_turns(log)
    class_by_event = {
        str(value["eventRef"]): str(value["plateClass"])
        for value in nameplate_classes.get("events", [])
    }
    player_by_event = {
        event_ref: int(class_to_player[label])
        for event_ref, label in class_by_event.items()
    }
    identity_conflicts = [
        str(event["eventRef"])
        for path in visible_paths.get("players", [])
        for event in path.get("events", [])
        if str(event["eventRef"]) not in player_by_event
        or player_by_event[str(event["eventRef"])] != int(path["player"])
    ]
    if identity_conflicts:
        raise ValueError(
            "nameplate classes conflict with visible-count path identities: "
            + ", ".join(identity_conflicts[:8])
        )
    confirmed_call_values = visible_paths.get("confirmedCalls")
    call_metrics_available = isinstance(confirmed_call_values, list)
    confirmed_calls = [0, 0, 0, 0]
    for value in confirmed_call_values or []:
        event_ref = str(value["eventRef"])
        if event_ref in player_by_event:
            confirmed_calls[player_by_event[event_ref]] += int(value.get("callCount", 1))

    observation_by_ref = {
        value["observationRef"]: value for value in observations.get("observations", [])
    }
    video_events = sorted(
        (
            {**event, "player": player_by_event[str(event["eventRef"])]}
            for path in visible_paths.get("players", [])
            for event in path.get("events", [])
            if str(event["eventRef"]) in player_by_event
        ),
        key=lambda value: (float(value["startSeconds"]), str(value["eventRef"])),
    )
    actor_alignment = align_actor_sequences(
        [value["player"] for value in video_events],
        [int(value["actor"]) for value in raw_turns],
    )
    rank_limits = (1, 3, 10, 64)
    aligned_hits = {rank: 0 for rank in rank_limits}
    aligned_overlap = {rank: 0.0 for rank in rank_limits}
    aligned_count_match = 0
    aligned_actor_pairs = 0
    aligned_actor_mismatches = 0
    matched_rows: list[dict[str, Any]] = []
    predicted_call_refs = {
        str(value["eventRef"]) for value in confirmed_call_values or []
    }
    call_tp = call_fp = call_fn = 0
    for video_index, raw_index in actor_alignment:
        if video_index is None or raw_index is None:
            continue
        video_event = video_events[video_index]
        raw_turn = raw_turns[raw_index]
        actor_match = int(video_event["player"]) == int(raw_turn["actor"])
        if not actor_match:
            aligned_actor_mismatches += 1
            continue
        aligned_actor_pairs += 1
        observation = observation_by_ref.get(video_event.get("observationRef"))
        candidates = [] if observation is None else [
            tuple(sorted(normalize_tile(int(tile)) for tile in value["tiles"]))
            for value in observation.get("handCandidates", [])
        ]
        target_states_by_phase = {
            "before": tuple(raw_turn["before"]),
            "active": tuple(raw_turn["active"]),
            "after": tuple(raw_turn["after"]),
        }
        target_states = set(target_states_by_phase.values())
        selected_count = _observed_face_count(video_event)
        count_match = (
            None
            if selected_count is None
            else selected_count in {len(value) for value in target_states}
        )
        aligned_count_match += int(count_match is True)
        best_rank: int | None = None
        for index, candidate in enumerate(candidates, start=1):
            if candidate in target_states:
                best_rank = index
                break
        for rank in rank_limits:
            aligned_hits[rank] += int(best_rank is not None and best_rank <= rank)
            best = 0
            for candidate in candidates[:rank]:
                for state in target_states:
                    if len(candidate) != len(state):
                        continue
                    best = max(best, sum((Counter(candidate) & Counter(state)).values()))
            denominator = max((len(value) for value in target_states), default=1)
            aligned_overlap[rank] += best / denominator
        closest_candidate: tuple[int, ...] | None = None
        closest_state: tuple[int, ...] | None = None
        closest_phase: str | None = None
        closest_overlap = -1
        for candidate in candidates[:64]:
            for phase, state in target_states_by_phase.items():
                if len(candidate) != len(state):
                    continue
                overlap = sum((Counter(candidate) & Counter(state)).values())
                if overlap > closest_overlap:
                    closest_candidate = candidate
                    closest_state = state
                    closest_phase = phase
                    closest_overlap = overlap
        predicted_call = (
            str(video_event["eventRef"]) in predicted_call_refs
            if call_metrics_available
            else None
        )
        reference_call = raw_turn["kind"] == "call"
        if predicted_call is not None:
            call_tp += int(predicted_call and reference_call)
            call_fp += int(predicted_call and not reference_call)
            call_fn += int(not predicted_call and reference_call)
        matched_rows.append(
            {
                "eventRef": video_event["eventRef"],
                "observationRef": video_event.get("observationRef"),
                "startSeconds": video_event["startSeconds"],
                "player": video_event["player"],
                "referenceTurnIndex": raw_turn["turnIndex"],
                "referenceKind": raw_turn["kind"],
                "referenceAction": raw_turn["rawAction"],
                "referenceDiscard": raw_turn["discard"],
                "selectedVisibleTileCount": selected_count,
                "referenceVisibleCounts": sorted({len(value) for value in target_states}),
                "countMatch": count_match,
                "exactCandidateRank": best_rank,
                "closestCandidate": list(closest_candidate) if closest_candidate else None,
                "closestReferencePhase": closest_phase,
                "closestReferenceHand": list(closest_state) if closest_state else None,
                "closestOverlapCount": max(0, closest_overlap),
                "closestOverlapRate": round(closest_overlap / len(closest_state), 6)
                if closest_state
                else None,
                "predictedCall": predicted_call,
            }
        )
    raw_by_video_index = {
        video_index: raw_turns[raw_index]
        for video_index, raw_index in actor_alignment
        if video_index is not None
        and raw_index is not None
        and video_events[video_index]["player"] == raw_turns[raw_index]["actor"]
    }
    river_rows: list[dict[str, Any]] = []
    river_hits = {rank: 0 for rank in (1, 3, 10)}
    previous_change_seconds = 191.533333
    used_video_events: set[int] = set()
    for value in river.get("observations", []):
        position = int(value["sourceSequencePositions"]["after"])
        change_seconds = 191.533333 + position / 2.0
        eligible = [
            (index, event, raw_by_video_index[index])
            for index, event in enumerate(video_events)
            if index in raw_by_video_index
            and index not in used_video_events
            and previous_change_seconds <= float(event["startSeconds"]) <= change_seconds
            and raw_by_video_index[index]["discard"] is not None
        ]
        selected = max(eligible, key=lambda item: float(item[1]["startSeconds"]), default=None)
        if selected is not None:
            used_video_events.add(selected[0])
        expected = None if selected is None else int(selected[2]["discard"])
        candidates = [normalize_tile(int(item["tile"])) for item in value.get("discardCandidates", [])]
        rank = candidates.index(expected) + 1 if expected in candidates else None
        if rank is not None:
            for limit in river_hits:
                river_hits[limit] += int(rank <= limit)
        river_rows.append(
            {
                "observationRef": value["observationRef"],
                "changeSeconds": round(change_seconds, 6),
                "eventRef": None if selected is None else selected[1]["eventRef"],
                "referenceTurnIndex": None if selected is None else selected[2]["turnIndex"],
                "expectedDiscard": expected,
                "candidateRank": rank,
                "candidates": candidates,
            }
        )
        previous_change_seconds = change_seconds
    aligned_rivers = sum(value["expectedDiscard"] is not None for value in river_rows)
    raw_states = [set(concealed_hand_states(log, player)) for player in range(4)]
    ranks = (1, 3, 64)
    hits = {rank: 0 for rank in ranks}
    overlap_sums = {rank: 0.0 for rank in ranks}
    evaluated = 0
    selected_events = 0
    per_player = [
        {"player": player, "evaluated": 0, **{f"top{rank}Hits": 0 for rank in ranks}}
        for player in range(4)
    ]
    for path in visible_paths.get("players", []):
        for event in path.get("events", []):
            event_ref = str(event["eventRef"])
            if event_ref not in player_by_event:
                continue
            player = player_by_event[event_ref]
            selected_events += 1
            observation = observation_by_ref.get(event.get("observationRef"))
            if observation is None:
                continue
            count = _observed_face_count(event)
            candidates = [
                tuple(sorted(normalize_tile(int(tile)) for tile in candidate["tiles"]))
                for candidate in observation.get("handCandidates", [])
                if count is None
                or int(candidate.get("visibleTileCount", -1)) == count
            ]
            if not candidates:
                continue
            evaluated += 1
            per_player[player]["evaluated"] += 1
            for rank in ranks:
                matched = any(value in raw_states[player] for value in candidates[:rank])
                if matched:
                    hits[rank] += 1
                    per_player[player][f"top{rank}Hits"] += 1
                best_overlap = 0
                for candidate in candidates[:rank]:
                    for state in raw_states[player]:
                        if len(state) != len(candidate):
                            continue
                        overlap = sum((Counter(candidate) & Counter(state)).values())
                        best_overlap = max(best_overlap, overlap)
                denominator = count or max((len(value) for value in candidates), default=1)
                overlap_sums[rank] += best_overlap / denominator

    class_counts: dict[str, int] = {}
    for value in nameplate_classes.get("events", []):
        label = str(value["plateClass"])
        class_counts[label] = class_counts.get(label, 0) + 1

    total_raw_discards = sum(len(log[base + 2]) for base in PLAYER_BASES)
    review_count = int(observations.get("summary", {}).get("reviewCount", 0))
    observation_count = len(observations.get("observations", []))
    return {
        "schemaVersion": 1,
        "artifactType": "east1_video_artifact_vs_reference_raw",
        "referenceGameId": reference.get("gameId"),
        "roundId": "1z1-0",
        "comparisonPolicy": {
            "referenceUsage": "post-freeze evaluation only",
            "generationInputEligible": False,
            "primaryHandMetric": (
                "exact multiset match against before/active/after hand states of the "
                "chronologically actor-aligned reference turn"
            ),
            "calibrationCaveat": (
                "tile templates for this sample include raw-assisted calibration; these "
                "hit rates are diagnostic and are not an unbiased production accuracy"
            ),
        },
        "referenceFacts": {
            "players": [value.get("name") for value in reference.get("players", [])],
            "initialScores": log[1],
            "doraIndicators": log[2],
            "callCountByPlayer": raw_calls,
            "totalDiscardsAndDeclarations": total_raw_discards,
            "result": _result_summary(log),
        },
        "videoArtifactFacts": {
            "observationCount": observation_count,
            "observationReviewCount": review_count,
            "groupedEventCount": len(grouped_events.get("events", [])),
            "nameplateClassCount": nameplate_classes.get("classCount"),
            "nameplateClassEventCounts": class_counts,
            "classToPlayer": dict(class_to_player),
            "confirmedCallCountByPlayer": confirmed_calls if call_metrics_available else None,
            "callMetricStatus": (
                "evaluated_from_ordered_call_evidence"
                if call_metrics_available
                else "not_evaluated_no_confirmed_call_artifact"
            ),
            "riverChangeCount": len(river.get("observations", [])),
            "riverStatus": river.get("summary", {}).get("status"),
        },
        "comparisons": {
            "chronologicalTurnAlignment": {
                "videoEventCount": len(video_events),
                "referenceTurnCount": len(raw_turns),
                "actorMatchedPairs": aligned_actor_pairs,
                "actorMismatchedPairs": aligned_actor_mismatches,
                "videoOnlyGaps": sum(left is not None and right is None for left, right in actor_alignment),
                "referenceOnlyGaps": sum(left is None and right is not None for left, right in actor_alignment),
                "observedFaceCountHits": aligned_count_match,
                "observedFaceCountRate": round(aligned_count_match / aligned_actor_pairs, 6) if aligned_actor_pairs else None,
                "exactHandCandidates": {
                    f"top{rank}": {
                        "hits": aligned_hits[rank],
                        "rate": round(aligned_hits[rank] / aligned_actor_pairs, 6) if aligned_actor_pairs else None,
                        "meanTileInstanceOverlap": round(aligned_overlap[rank] / aligned_actor_pairs, 6) if aligned_actor_pairs else None,
                    }
                    for rank in rank_limits
                },
                "genericCallDetection": {
                    "status": "evaluated" if call_metrics_available else "not_evaluated",
                    "truePositive": call_tp,
                    "falsePositive": call_fp,
                    "falseNegative": call_fn,
                    "precision": round(call_tp / (call_tp + call_fp), 6) if call_metrics_available and call_tp + call_fp else None,
                    "recall": round(call_tp / (call_tp + call_fn), 6) if call_metrics_available and call_tp + call_fn else None,
                },
                "events": matched_rows,
            },
            "callCounts": {
                "status": "evaluated" if call_metrics_available else "not_evaluated",
                "video": confirmed_calls if call_metrics_available else None,
                "reference": raw_calls,
                "exactPlayerCount": sum(a == b for a, b in zip(confirmed_calls, raw_calls)) if call_metrics_available else None,
                "exact": confirmed_calls == raw_calls if call_metrics_available else None,
                "falsePositiveCount": sum(max(0, a - b) for a, b in zip(confirmed_calls, raw_calls)) if call_metrics_available else None,
                "missedCount": sum(max(0, b - a) for a, b in zip(confirmed_calls, raw_calls)) if call_metrics_available else None,
            },
            "legacyUnorderedHandDiagnostic": {
                "notAnAccuracyMetric": True,
                "selectedEventCount": selected_events,
                "evaluatedEventCount": evaluated,
                "eventsWithoutSelectedCountCandidates": selected_events - evaluated,
                **{
                    f"top{rank}": {
                        "hits": hits[rank],
                        "rate": round(hits[rank] / evaluated, 6) if evaluated else None,
                        "meanBestMultisetOverlap": round(
                            overlap_sums[rank] / evaluated, 6
                        ) if evaluated else None,
                    }
                    for rank in ranks
                },
                "perPlayer": per_player,
            },
            "riverCoverage": {
                "observedChanges": len(river.get("observations", [])),
                "referenceDiscardsAndDeclarations": total_raw_discards,
                "maximumObservableFraction": round(
                    len(river.get("observations", [])) / total_raw_discards, 6
                ) if total_raw_discards else None,
                "tileAccuracyStatus": "partially_aligned",
                "reason": "only changes with a preceding actor-aligned hand event are scored",
            },
            "chronologicalRiverAlignment": {
                "alignedChanges": aligned_rivers,
                "unassignedChanges": len(river_rows) - aligned_rivers,
                **{
                    f"top{rank}": {
                        "hits": river_hits[rank],
                        "rate": round(river_hits[rank] / aligned_rivers, 6) if aligned_rivers else None,
                    }
                    for rank in (1, 3, 10)
                },
                "events": river_rows,
                "alignmentRule": "latest actor-aligned hand event since the preceding detected river change",
            },
            "fullRawExactness": {
                "status": "not_comparable",
                "reason": "a complete video-only East-1 action sequence has not been selected",
            },
        },
    }
