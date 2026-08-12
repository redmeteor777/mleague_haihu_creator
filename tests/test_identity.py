from datetime import date
from pathlib import Path

import pytest

from mleague_haihu_creator.errors import IdentityResolutionError
from mleague_haihu_creator.identity import build_game_id, resolve_identity
from mleague_haihu_creator.schedule import parse_schedule_html
from mleague_haihu_creator.season_profile import get_season_profile


FIXTURE = Path(__file__).parent / "fixtures" / "schedule_2025_09.html"
PROFILE = get_season_profile("2025-26")


def _cards():
    return parse_schedule_html(
        FIXTURE.read_text(encoding="utf-8"),
        profile=PROFILE,
        source_url="https://example.test/schedule",
        fetched_at="2025-09-24T12:00:00+09:00",
    )


def test_build_game_id() -> None:
    assert (
        build_game_id(
            series_id="S022",
            game_date=date(2025, 9, 25),
            schedule_ordinal=7,
            match_number=1,
        )
        == "ML_S022_20250925_07_01"
    )


def test_resolve_with_one_team_when_cards_are_disjoint() -> None:
    identity = resolve_identity(
        profile=PROFILE,
        series="regular",
        game_date=date(2025, 9, 25),
        match_number=1,
        observed_teams=["KONAMI"],
        cards=_cards(),
    )
    assert identity.game_id == "ML_S022_20250925_07_01"
    assert identity.schedule_source_key == "key20250925-7"


def test_resolve_requires_unique_card() -> None:
    with pytest.raises(IdentityResolutionError, match="not unique"):
        resolve_identity(
            profile=PROFILE,
            series="regular",
            game_date=date(2025, 9, 25),
            match_number=1,
            observed_teams=[],
            cards=_cards(),
        )
