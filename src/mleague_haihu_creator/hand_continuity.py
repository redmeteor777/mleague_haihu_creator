from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Literal, Mapping


CallKind = Literal["chi", "pon", "daiminkan"]


def normalize_tile(tile: int) -> int:
    return {51: 15, 52: 25, 53: 35}.get(tile, tile)


def _counter(tiles: Iterable[int]) -> Counter[int]:
    return Counter(normalize_tile(tile) for tile in tiles)


def _expanded(values: Counter[int]) -> tuple[int, ...]:
    return tuple(sorted(values.elements()))


@dataclass(frozen=True)
class HandTransitionAssessment:
    legal: bool
    removed: tuple[int, ...]
    added: tuple[int, ...]
    consumed: tuple[int, ...] = ()
    discard_candidates: tuple[int, ...] = ()
    phase: str | None = None
    cost: int = 0
    reason: str = ""


@dataclass(frozen=True)
class HandOwnerCandidate:
    player: int
    assessment: HandTransitionAssessment


def assess_normal_transition(
    before: Iterable[int], after: Iterable[int]
) -> HandTransitionAssessment:
    """Assess adjacent observations of the same concealed hand.

    Between adjacent stable observations, a normal turn can add at most one
    drawn tile and remove at most one discarded tile.  This also covers an
    unchanged hand after tsumogiri and the intermediate 13->14 / 14->13 views.
    """
    before_count = _counter(before)
    after_count = _counter(after)
    removed = before_count - after_count
    added = after_count - before_count
    removed_count = sum(removed.values())
    added_count = sum(added.values())
    legal = removed_count <= 1 and added_count <= 1
    return HandTransitionAssessment(
        legal=legal,
        removed=_expanded(removed),
        added=_expanded(added),
        discard_candidates=_expanded(removed),
        phase="normal_or_draw_discard" if legal else None,
        cost=removed_count + added_count,
        reason=(
            "normal transition changes at most one drawn and one discarded tile"
            if legal
            else "more than one tile was added or removed"
        ),
    )


def chi_consumed_options(called_tile: int) -> tuple[tuple[int, int], ...]:
    tile = normalize_tile(called_tile)
    suit = tile // 10
    rank = tile % 10
    if suit not in (1, 2, 3) or not 1 <= rank <= 9:
        return ()
    options = []
    for start in range(max(1, rank - 2), min(rank, 7) + 1):
        sequence = [suit * 10 + value for value in range(start, start + 3)]
        sequence.remove(tile)
        options.append(tuple(sequence))
    return tuple(options)


def call_consumed_options(
    kind: CallKind, called_tile: int
) -> tuple[tuple[int, ...], ...]:
    tile = normalize_tile(called_tile)
    if kind == "chi":
        return chi_consumed_options(tile)
    if kind == "pon":
        return ((tile, tile),)
    if kind == "daiminkan":
        return ((tile, tile, tile),)
    raise ValueError(f"unsupported call kind: {kind}")


def assess_call_transition(
    before: Iterable[int],
    after: Iterable[int],
    *,
    kind: CallKind,
    called_tile: int,
) -> list[HandTransitionAssessment]:
    """Return legal concealed-hand transitions around an open call.

    Chi/pon removes the two consumed tiles, followed by zero or one additional
    tile depending on whether the snapshot is before or after the mandatory
    discard.  Daiminkan removes three and may additionally include the
    rinshan draw/discard exchange.
    """
    before_count = _counter(before)
    after_count = _counter(after)
    results: list[HandTransitionAssessment] = []
    for consumed_values in call_consumed_options(kind, called_tile):
        consumed = Counter(consumed_values)
        if consumed - before_count:
            continue
        residual = before_count - consumed
        removed = residual - after_count
        added = after_count - residual
        removed_count = sum(removed.values())
        added_count = sum(added.values())
        if kind in ("chi", "pon"):
            legal = added_count == 0 and removed_count in (0, 1)
            phase = "after_call_before_discard" if removed_count == 0 else "after_call_discard"
        else:
            legal = removed_count <= 1 and added_count <= 1
            phase = "after_daiminkan_rinshan_sequence"
        if not legal:
            continue
        results.append(
            HandTransitionAssessment(
                legal=True,
                removed=_expanded(removed),
                added=_expanded(added),
                consumed=tuple(sorted(consumed_values)),
                discard_candidates=_expanded(removed),
                phase=phase,
                cost=removed_count + added_count,
                reason=f"concealed hand matches legal {kind} consumption",
            )
        )
    return results


def rank_hand_owner_candidates(
    observed_hand: Iterable[int],
    previous_hands: Mapping[int, Iterable[int]],
    *,
    call: tuple[CallKind, int] | None = None,
) -> list[HandOwnerCandidate]:
    """Rank players whose previous hand can legally become the observation."""
    candidates: list[HandOwnerCandidate] = []
    for player, before in previous_hands.items():
        if player not in range(4):
            raise ValueError("player slots must be from 0 to 3")
        if call is None:
            assessments = [assess_normal_transition(before, observed_hand)]
        else:
            assessments = assess_call_transition(
                before, observed_hand, kind=call[0], called_tile=call[1]
            )
        legal = [value for value in assessments if value.legal]
        if legal:
            candidates.append(
                HandOwnerCandidate(player, min(legal, key=lambda value: value.cost))
            )
    return sorted(candidates, key=lambda value: (value.assessment.cost, value.player))

