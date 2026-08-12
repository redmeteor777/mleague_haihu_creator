from datetime import date
from pathlib import Path

import pytest

from mleague_haihu_creator.errors import ScheduleParseError
from mleague_haihu_creator.schedule import parse_schedule_html
from mleague_haihu_creator.season_profile import get_season_profile


FIXTURE = Path(__file__).parent / "fixtures" / "schedule_2025_09.html"


def test_parse_schedule_cards() -> None:
    cards = parse_schedule_html(
        FIXTURE.read_text(encoding="utf-8"),
        profile=get_season_profile("2025-26"),
        source_url="https://example.test/schedule",
        fetched_at="2025-09-24T12:00:00+09:00",
    )

    assert len(cards) == 3
    assert cards[0].source_key == "key20250925-7"
    assert cards[0].game_date == date(2025, 9, 25)
    assert cards[0].ordinal == 7
    assert cards[0].teams == (
        "EARTH JETS",
        "赤坂ドリブンズ",
        "KONAMI麻雀格闘倶楽部",
        "TEAM RAIDEN / 雷電",
    )


def test_html_change_fails_closed() -> None:
    with pytest.raises(ScheduleParseError, match="HTML structure may have changed"):
        parse_schedule_html(
            "<html><body>no schedule</body></html>",
            profile=get_season_profile("2025-26"),
            source_url="https://example.test/schedule",
            fetched_at="2025-09-24T12:00:00+09:00",
        )


def test_target_and_visible_date_must_match() -> None:
    html = FIXTURE.read_text(encoding="utf-8").replace(
        "<span>9/30（火）</span>", "<span>9/29（月）</span>"
    )
    with pytest.raises(ScheduleParseError, match="date mismatch"):
        parse_schedule_html(
            html,
            profile=get_season_profile("2025-26"),
            source_url="https://example.test/schedule",
            fetched_at="2025-09-24T12:00:00+09:00",
        )
