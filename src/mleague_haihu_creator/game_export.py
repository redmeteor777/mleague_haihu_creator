from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping

from .artifacts import write_json_atomic
from .raw_encoding import RawRoundInput, encode_round_payload
from .review import ReviewItem
from .round_state import PointPenalty, RoundAttempts


ExportStatus = Literal["confirmed", "inferred"]


@dataclass(frozen=True)
class ExportPlayer:
    name: str
    team: str
    point: float
    rank: int

    def __post_init__(self) -> None:
        if not self.name or not self.team:
            raise ValueError("player name and team must not be empty")
        if self.rank not in range(1, 5):
            raise ValueError("player rank must be from 1 to 4")

    def to_raw(self) -> dict[str, object]:
        return {
            "name": self.name,
            "team": self.team,
            "point": self.point,
            "rank": self.rank,
        }


@dataclass(frozen=True)
class ExportRound:
    raw: RawRoundInput
    attempt_id: str
    status: ExportStatus

    def __post_init__(self) -> None:
        if self.status not in {"confirmed", "inferred"}:
            raise ValueError("export status must be confirmed or inferred")
        if self.attempt_id.rsplit("@", 1)[0] != self.raw.round_id:
            raise ValueError("attempt_id must belong to the exported round_id")


@dataclass(frozen=True)
class ExportGame:
    game_id: str
    game_date: date
    title: str
    players: tuple[ExportPlayer, ExportPlayer, ExportPlayer, ExportPlayer]
    rounds: tuple[ExportRound, ...]

    def __post_init__(self) -> None:
        if not self.game_id or not self.title:
            raise ValueError("game_id and title must not be empty")
        if len(self.players) != 4:
            raise ValueError("a game must contain four players")
        if len({player.name for player in self.players}) != 4:
            raise ValueError("player names must be unique")
        if abs(sum(player.point for player in self.players)) > 1e-9:
            raise ValueError("player points must sum to zero")


def _round_sort_key(round_id: str) -> tuple[int, int, int]:
    base, honba_text = round_id.rsplit("-", 1)
    wind_text, number_text = base.split("z", 1)
    return int(wind_text), int(number_text), int(honba_text)


def round_display_name(round_id: str) -> str:
    wind, number, honba = _round_sort_key(round_id)
    winds = {1: "東", 2: "南", 3: "西", 4: "北"}
    try:
        wind_text = winds[wind]
    except KeyError as exc:
        raise ValueError(f"unsupported round wind: {wind}") from exc
    if number not in range(1, 5) or honba < 0:
        raise ValueError(f"invalid round_id: {round_id}")
    return f"{wind_text}{number}局{honba}本場"


def build_compatible_game(
    game: ExportGame,
    *,
    review_items: Iterable[ReviewItem] = (),
) -> dict[str, object]:
    open_reviews = [item.review_id for item in review_items if item.status == "open"]
    if open_reviews:
        raise ValueError(
            "compatible raw output is blocked by open reviews: "
            + ", ".join(open_reviews)
        )
    by_round: dict[str, ExportRound] = {}
    for round_value in game.rounds:
        round_id = round_value.raw.round_id
        if round_id in by_round:
            raise ValueError(f"duplicate exported round_id: {round_id}")
        by_round[round_id] = round_value
    names = tuple(player.name for player in game.players)
    rounds: list[dict[str, object]] = []
    for round_id in sorted(by_round, key=_round_sort_key):
        value = by_round[round_id]
        display = round_display_name(round_id)
        rounds.append(
            {
                "roundId": round_id,
                "round": display,
                "payload": encode_round_payload(
                    value.raw,
                    title=game.title,
                    round_name=display,
                    player_names=names,  # type: ignore[arg-type]
                ),
            }
        )
    return {
        "gameId": game.game_id,
        "date": game.game_date.isoformat(),
        "players": [player.to_raw() for player in game.players],
        "rounds": rounds,
    }


def _jsonable(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if is_dataclass(value):
        return {key: _jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, set)):
        return [_jsonable(item) for item in value]
    return value


def _penalty_dict(penalty: PointPenalty, *, attempt_id: str) -> dict[str, object]:
    return {
        "roundAttemptId": attempt_id,
        "player": penalty.player,
        "basePoints": penalty.base_points,
        "multiplier": penalty.multiplier,
        "totalPoints": penalty.total_points,
        "reason": penalty.reason,
        "source": penalty.source,
    }


def build_evidence_sidecar(
    *,
    game_id: str,
    round_attempts: Iterable[RoundAttempts],
    review_items: Iterable[ReviewItem] = (),
) -> dict[str, object]:
    attempts_output: list[dict[str, object]] = []
    penalties_output: list[dict[str, object]] = []
    for group in round_attempts:
        eligible = group.raw_eligible_attempt
        for attempt in group.attempts:
            result = attempt.result
            attempts_output.append(
                {
                    "roundAttemptId": attempt.attempt_id,
                    "roundId": attempt.round_id,
                    "attemptIndex": attempt.attempt_index,
                    "dealer": attempt.dealer,
                    "honba": attempt.honba,
                    "kyotakuAtStart": attempt.kyotaku_at_start,
                    "scoresAtStart": list(attempt.scores_at_start),
                    "status": attempt.status,
                    "resultType": result.type if result is not None else None,
                    "statisticsEligible": attempt is eligible,
                    "events": _jsonable(attempt.events),
                    "evidenceRefs": (
                        list(result.evidence_refs) if result is not None else []
                    ),
                }
            )
            penalties_output.extend(
                _penalty_dict(penalty, attempt_id=attempt.attempt_id)
                for penalty in attempt.penalties
            )
    return {
        "schemaVersion": 1,
        "gameId": game_id,
        "roundAttempts": attempts_output,
        "penalties": penalties_output,
        "reviewItems": [item.to_dict() for item in review_items],
    }


def write_game_exports(
    game: ExportGame,
    *,
    output_dir: str | Path,
    round_attempts: Iterable[RoundAttempts],
    review_items: Iterable[ReviewItem] = (),
    candidate: bool = False,
) -> tuple[Path, Path]:
    reviews = tuple(review_items)
    attempt_groups = tuple(round_attempts)
    groups_by_round: dict[str, RoundAttempts] = {}
    for group in attempt_groups:
        if group.round_id in groups_by_round:
            raise ValueError(f"duplicate round attempt group: {group.round_id}")
        groups_by_round[group.round_id] = group
    exports_by_round = {value.raw.round_id: value for value in game.rounds}
    if set(exports_by_round) != set(groups_by_round):
        raise ValueError("exported rounds and round attempt groups must match")
    for round_id, exported in exports_by_round.items():
        eligible = groups_by_round[round_id].raw_eligible_attempt
        if eligible is None:
            raise ValueError(f"round {round_id} has no raw-eligible final attempt")
        if exported.attempt_id != eligible.attempt_id:
            raise ValueError(
                f"round {round_id} exports {exported.attempt_id}, "
                f"but final eligible attempt is {eligible.attempt_id}"
            )
    raw = build_compatible_game(game, review_items=reviews)
    evidence = build_evidence_sidecar(
        game_id=game.game_id,
        round_attempts=attempt_groups,
        review_items=reviews,
    )
    root = Path(output_dir)
    raw_name = "candidate.json" if candidate else f"{game.game_id}.json"
    evidence_name = (
        "candidate.evidence.json"
        if candidate
        else f"{game.game_id}.evidence.json"
    )
    raw_path = write_json_atomic(root / raw_name, raw)
    evidence_path = write_json_atomic(
        root / evidence_name, evidence
    )
    return raw_path, evidence_path
