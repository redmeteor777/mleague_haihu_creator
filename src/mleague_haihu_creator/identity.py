from __future__ import annotations

from datetime import date
from typing import Iterable

from .domain import GameIdentity, ScheduleCard
from .errors import IdentityResolutionError
from .season_profile import SeasonProfile
from .teams import require_team


def build_game_id(
    *, series_id: str, game_date: date, schedule_ordinal: int, match_number: int
) -> str:
    if schedule_ordinal <= 0:
        raise ValueError("schedule_ordinal must be positive")
    if match_number not in (1, 2):
        raise ValueError("match_number must be 1 or 2")
    return (
        f"ML_{series_id}_{game_date:%Y%m%d}_"
        f"{schedule_ordinal:02d}_{match_number:02d}"
    )


def resolve_identity(
    *,
    profile: SeasonProfile,
    series: str,
    game_date: date,
    match_number: int,
    observed_teams: Iterable[str],
    cards: Iterable[ScheduleCard],
) -> GameIdentity:
    if match_number not in (1, 2):
        raise IdentityResolutionError("match number must be 1 or 2")
    try:
        observed = frozenset(require_team(team) for team in observed_teams)
    except ValueError as exc:
        raise IdentityResolutionError(str(exc)) from exc

    dated = [card for card in cards if card.game_date == game_date]
    if not dated:
        raise IdentityResolutionError(f"no official schedule card for {game_date}")

    candidates = [
        card for card in dated if not observed or observed.issubset(frozenset(card.teams))
    ]
    if len(candidates) != 1:
        details = "; ".join(
            f"{card.source_key}={','.join(card.teams)}" for card in candidates or dated
        )
        raise IdentityResolutionError(
            f"identity is not unique for {game_date} match #{match_number}; "
            f"observed={sorted(observed)} candidates={details}"
        )

    card = candidates[0]
    series_id = profile.series_id(series)
    return GameIdentity(
        game_id=build_game_id(
            series_id=series_id,
            game_date=game_date,
            schedule_ordinal=card.ordinal,
            match_number=match_number,
        ),
        season=profile.season,
        series=series,
        series_id=series_id,
        game_date=game_date,
        schedule_ordinal=card.ordinal,
        match_number=match_number,
        teams=card.teams,
        schedule_source_key=card.source_key,
        schedule_source_url=card.source_url,
        schedule_fetched_at=card.fetched_at,
    )
