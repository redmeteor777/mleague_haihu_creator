from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal


ResultType = Literal["agari", "exhaustive_draw", "chombo"]
AttemptStatus = Literal["active", "finished"]
_ROUND_ID_PATTERN = re.compile(r"^[1-4]z[1-4]-[0-9]+$")
_RESULT_TYPES = frozenset({"agari", "exhaustive_draw", "chombo"})


@dataclass(frozen=True)
class PointPenalty:
    player: int
    base_points: float
    reason: str
    multiplier: int = 1
    source: str = "chombo"

    def __post_init__(self) -> None:
        if self.player not in range(4):
            raise ValueError("player must be a player slot from 0 to 3")
        if self.base_points > 0:
            raise ValueError("a penalty must not add points")
        if self.multiplier < 1:
            raise ValueError("penalty multiplier must be positive")

    @property
    def total_points(self) -> float:
        return self.base_points * self.multiplier


@dataclass(frozen=True)
class RoundResult:
    type: ResultType
    evidence_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.type not in _RESULT_TYPES:
            raise ValueError(f"unsupported round result type: {self.type}")


@dataclass
class RoundAttempt:
    round_id: str
    attempt_index: int
    dealer: int
    honba: int
    kyotaku_at_start: int
    scores_at_start: tuple[int, int, int, int]
    status: AttemptStatus = field(default="active", init=False)
    result: RoundResult | None = field(default=None, init=False)
    events: list[Any] = field(default_factory=list, init=False)
    penalties: list[PointPenalty] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        if not _ROUND_ID_PATTERN.fullmatch(self.round_id):
            raise ValueError("round_id must match the raw roundId format")
        if self.attempt_index < 0:
            raise ValueError("attempt_index must be non-negative")
        if self.dealer not in range(4):
            raise ValueError("dealer must be a player slot from 0 to 3")
        if self.honba < 0 or self.kyotaku_at_start < 0:
            raise ValueError("honba and kyotaku must be non-negative")
        round_honba = int(self.round_id.rsplit("-", 1)[1])
        if round_honba != self.honba:
            raise ValueError("round_id honba must match honba")
        if len(self.scores_at_start) != 4:
            raise ValueError("scores_at_start must contain four values")

    @property
    def attempt_id(self) -> str:
        return f"{self.round_id}@{self.attempt_index}"

    def append_event(self, event: Any) -> None:
        if self.status != "active":
            raise ValueError("cannot append an event to a finished round attempt")
        self.events.append(event)

    def finish(
        self,
        result: RoundResult,
        *,
        penalties: tuple[PointPenalty, ...] = (),
    ) -> None:
        if self.status != "active":
            raise ValueError("round attempt has already finished")
        self.result = result
        self.penalties.extend(penalties)
        self.status = "finished"


@dataclass
class RoundAttempts:
    """Own all attempts for one displayed roundId, including chombo replays."""

    round_id: str
    dealer: int
    honba: int
    attempts: list[RoundAttempt] = field(default_factory=list, init=False)

    def start(
        self,
        *,
        scores_at_start: tuple[int, int, int, int],
        kyotaku_at_start: int,
    ) -> RoundAttempt:
        if self.attempts:
            previous = self.attempts[-1]
            if previous.status != "finished" or previous.result is None:
                raise ValueError("the previous round attempt is still active")
            if previous.result.type != "chombo":
                raise ValueError("only a chombo result can start a replay attempt")
        attempt = RoundAttempt(
            round_id=self.round_id,
            attempt_index=len(self.attempts),
            dealer=self.dealer,
            honba=self.honba,
            kyotaku_at_start=kyotaku_at_start,
            scores_at_start=scores_at_start,
        )
        self.attempts.append(attempt)
        return attempt

    @property
    def current(self) -> RoundAttempt:
        if not self.attempts:
            raise ValueError("no round attempt has started")
        return self.attempts[-1]

    @property
    def raw_eligible_attempt(self) -> RoundAttempt | None:
        if not self.attempts:
            return None
        final = self.attempts[-1]
        if (
            final.status == "finished"
            and final.result is not None
            and final.result.type in {"agari", "exhaustive_draw"}
        ):
            return final
        return None

    @property
    def penalties(self) -> tuple[PointPenalty, ...]:
        return tuple(
            penalty
            for attempt in self.attempts
            for penalty in attempt.penalties
        )
