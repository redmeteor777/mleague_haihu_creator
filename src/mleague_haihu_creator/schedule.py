from __future__ import annotations

import re
import urllib.error
import urllib.request
from datetime import datetime
from html.parser import HTMLParser
from typing import Iterable
from zoneinfo import ZoneInfo

from .domain import ScheduleCard
from .errors import ScheduleFetchError, ScheduleParseError
from .season_profile import SeasonProfile
from .teams import normalize_team


JST = ZoneInfo("Asia/Tokyo")


class _ScheduleHTMLParser(HTMLParser):
    _VOID_ELEMENTS = {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }

    def __init__(self, target_pattern: str) -> None:
        super().__init__(convert_charrefs=True)
        self.target_re = re.compile(target_pattern)
        self.cards: list[dict[str, object]] = []
        self._current: dict[str, object] | None = None
        self._li_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if self._current is not None:
            if tag not in self._VOID_ELEMENTS:
                self._li_depth += 1
            if tag == "img":
                alt = (attributes.get("alt") or "").strip()
                if alt:
                    self._current["images"].append(alt)  # type: ignore[union-attr]
            return

        if tag != "li":
            return
        classes = set((attributes.get("class") or "").split())
        target = attributes.get("data-target") or ""
        if "p-gamesSchedule2__list" not in classes or not self.target_re.fullmatch(target):
            return
        self._current = {"target": target, "images": [], "text": []}
        self._li_depth = 1

    def handle_endtag(self, tag: str) -> None:
        if self._current is None:
            return
        if tag in self._VOID_ELEMENTS:
            return
        self._li_depth -= 1
        if self._li_depth == 0:
            self.cards.append(self._current)
            self._current = None

    def handle_data(self, data: str) -> None:
        if self._current is not None and data.strip():
            self._current["text"].append(data.strip())  # type: ignore[union-attr]


def _extract_teams(values: Iterable[str]) -> tuple[str, str, str, str]:
    teams: list[str] = []
    for value in values:
        team = normalize_team(value)
        if team is not None and team not in teams:
            teams.append(team)
    if len(teams) != 4:
        raise ScheduleParseError(
            f"schedule card must contain four distinct teams, got {len(teams)}: {teams}"
        )
    return tuple(teams)  # type: ignore[return-value]


def parse_schedule_html(
    html: str,
    *,
    profile: SeasonProfile,
    source_url: str,
    fetched_at: str,
) -> list[ScheduleCard]:
    parser = _ScheduleHTMLParser(profile.schedule_target_pattern)
    parser.feed(html)
    if not parser.cards:
        raise ScheduleParseError(
            "no schedule cards found; the official HTML structure may have changed"
        )

    target_re = re.compile(profile.schedule_target_pattern)
    result: list[ScheduleCard] = []
    seen_keys: set[str] = set()
    seen_matchups: set[tuple[object, frozenset[str]]] = set()
    for raw in parser.cards:
        source_key = str(raw["target"])
        match = target_re.fullmatch(source_key)
        if match is None:
            raise ScheduleParseError(f"invalid schedule target: {source_key}")
        if source_key in seen_keys:
            raise ScheduleParseError(f"duplicate schedule target: {source_key}")

        date_text = match.group("date")
        try:
            game_date = datetime.strptime(date_text, "%Y%m%d").date()
        except ValueError as exc:
            raise ScheduleParseError(f"invalid date in schedule target: {source_key}") from exc
        ordinal = int(match.group("ordinal"))
        if ordinal <= 0:
            raise ScheduleParseError(f"schedule ordinal must be positive: {source_key}")

        visible_text = " ".join(raw["text"])  # type: ignore[arg-type]
        visible_date = re.search(
            r"(?<![0-9])([0-9]{1,2})\s*/\s*([0-9]{1,2})(?![0-9])",
            visible_text,
        )
        if visible_date is None:
            raise ScheduleParseError(f"visible date not found in schedule card: {source_key}")
        visible_month, visible_day = map(int, visible_date.groups())
        if (visible_month, visible_day) != (game_date.month, game_date.day):
            raise ScheduleParseError(
                f"date mismatch in schedule card {source_key}: "
                f"visible={visible_month}/{visible_day}"
            )

        teams = _extract_teams([*raw["images"], *raw["text"]])  # type: ignore[arg-type]
        matchup_key = (game_date, frozenset(teams))
        if matchup_key in seen_matchups:
            raise ScheduleParseError(
                f"duplicate date/team matchup in schedule: {game_date} {teams}"
            )

        seen_keys.add(source_key)
        seen_matchups.add(matchup_key)
        result.append(
            ScheduleCard(
                source_key=source_key,
                game_date=game_date,
                ordinal=ordinal,
                teams=teams,
                source_url=source_url,
                fetched_at=fetched_at,
            )
        )
    return result


def fetch_schedule_html(url: str, timeout_seconds: float = 20.0) -> tuple[str, str]:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "mleague-haihu-creator/0.1 (+local research tool)"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            body = response.read()
            charset = response.headers.get_content_charset() or "utf-8"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ScheduleFetchError(f"failed to fetch official schedule: {url}: {exc}") from exc
    try:
        html = body.decode(charset)
    except (LookupError, UnicodeDecodeError) as exc:
        raise ScheduleFetchError(
            f"failed to decode official schedule as {charset}: {url}"
        ) from exc
    return html, datetime.now(JST).isoformat(timespec="seconds")


def schedule_url(profile: SeasonProfile, year: int, month: int) -> str:
    if not 1 <= month <= 12:
        raise ValueError(f"month must be 1..12, got {month}")
    return profile.schedule_url_template.format(year=year, month=month)
